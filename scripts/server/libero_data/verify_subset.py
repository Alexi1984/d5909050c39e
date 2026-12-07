"""CPU evidence for an L3 subset: every retained field, stats and anomaly."""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.model.action_flow.sources import CommandRangeHistorySource
from scripts.server.libero_data.audit import mm
from scripts.server.libero_data.finalize import inventory
from scripts.server.libero_data.format import CAMERAS, sha256, write_json
from scripts.server.libero_data.window_scene import WindowSceneIndex


def plain(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    return x


def differences(old, new, path=""):
    """Every differing leaf, including counts, quantiles and provenance."""
    if isinstance(old, dict) and isinstance(new, dict):
        result = []
        for key in sorted(old.keys() | new.keys()):
            result.extend(differences(old.get(key), new.get(key), f"{path}.{key}".lstrip(".")))
        return result
    if np.array_equal(old, new):
        return []
    item = {"field": path, "old": plain(old), "new": plain(new)}
    a, b = np.asarray(old), np.asarray(new)
    if a.shape == b.shape and a.dtype.kind in "iuf" and b.dtype.kind in "iuf":
        item["new_minus_old"] = (b - a).tolist()
        item["changed_indices"] = np.argwhere(a != b).tolist()
    return [item]


def normalization_metrics(stats):
    delta = stats["measured_delta"]
    lo, hi = [np.asarray(delta[k], np.float32) for k in ("min", "max")]
    zero = mm(np.zeros((1, 6), np.float32), delta)[0]
    rlo, rhi = [np.asarray(stats["command_rotvec"][k], np.float32) for k in ("min", "max")]
    rv = rlo + (zero[3:] + 1) * (rhi - rlo) / 2
    # Use the real training source. Physical displacement here means the
    # inverse measured-history affine map (unclipped), not OSC execution.
    history = torch.zeros((32768, 8, 10), dtype=torch.float32)
    history[..., 3] = history[..., 7] = 1
    source = CommandRangeHistorySource(noise_var=.25, noise_dims=[9])
    source.configure(stats["command_rotvec"])
    torch.manual_seed(0)
    noisy = source.sample(history, history)
    pos_mm = (noisy[..., :3] - history[..., :3]).numpy().reshape(-1, 3) * ((hi[:3] - lo[:3]) * .05 * 1000 / 2)
    return {"measured_delta_min": lo.tolist(), "measured_delta_max": hi.tolist(),
            "position_noise_std_mm_from_measured_range": (.25 * (hi[:3] - lo[:3]) * .05 * 1000).tolist(),
            "position_noise_sample_std_mm": pos_mm.std(axis=0, dtype=np.float64).tolist(),
            "position_noise_samples": len(pos_mm), "noise_seed": 0,
            "rotation_noise_std_rad": (.25 * (rhi - rlo)).tolist(),
            "zero_motion_normalized_xyz": zero[:3].tolist(),
            "zero_motion_command_rotvec_rad": rv.tolist(),
            "zero_motion_command_angle_rad": float(np.linalg.norm(rv)),
            "position_noise_units": "inverse measured_delta affine map, unclipped; not measured robot response"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--finalize-run", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--previous-audit", type=Path, required=True)
    args = p.parse_args()
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    torch.set_num_threads(1)
    old, new = [json.loads((root / "meta/scene_index.json").read_text()) for root in (args.source, args.dataset)]
    old_eps, new_eps = old["episodes"], new["episodes"]
    assert len(old_eps) == 2000 and len(new_eps) == 1999
    assert new["derivation"]["excluded_source_episode_indices"] == [1627]
    assert new["derivation"]["source_scene_index_sha256"] == sha256(args.source / "meta/scene_index.json")
    assert inventory(args.source) == json.loads((args.finalize_run / "outputs/source_inventory.json").read_text())
    for name in ("images", "scene"):
        assert (args.dataset / name).is_symlink()
        assert (args.dataset / name).resolve() == (args.source / name).resolve()
    assert (args.dataset / "meta/source.json").read_bytes() == (args.source / "meta/source.json").read_bytes()
    old_meta, new_meta = [pd.read_parquet(root / "meta/episodes") for root in (args.source, args.dataset)]
    pd.testing.assert_frame_equal(pd.read_parquet(args.source / "meta/tasks.parquet"),
                                  pd.read_parquet(args.dataset / "meta/tasks.parquet"))
    old_tables, new_tables = {}, {}
    offset = 0
    for i, e in enumerate(new_eps):
        original = e["original_episode_index"]
        assert e == dict(old_eps[original], episode_index=i, original_episode_index=original)
        for cache, root in ((old_tables, args.source), (new_tables, args.dataset)):
            task = e["task_index"]
            if task not in cache:
                cache[task] = pd.read_parquet(root / f"data/chunk-{e['data/chunk_index']:03d}/file-{e['data/file_index']:03d}.parquet")
        a = old_tables[task].query("episode_index == @original")
        b = new_tables[task].query("episode_index == @i")
        assert len(a) == len(b) == e["length"]
        np.testing.assert_array_equal(b["index"], np.arange(offset, offset + e["length"]))
        np.testing.assert_array_equal(b["original_episode_index"], np.full(e["length"], original))
        assert set(b.columns) == set(a.columns) | {"original_episode_index"}
        for key in a.columns.difference(["episode_index", "index"]):
            assert a[key].dtype == b[key].dtype
            np.testing.assert_array_equal(np.stack(a[key]), np.stack(b[key]))
        ma = old_meta[old_meta.episode_index == original].iloc[0]
        mb = new_meta[new_meta.episode_index == i].iloc[0]
        for key in old_meta.columns.difference(["episode_index", "dataset_from_index", "dataset_to_index"]):
            np.testing.assert_array_equal(ma[key], mb[key])
        assert mb.original_episode_index == original
        assert (mb.dataset_from_index, mb.dataset_to_index) == (offset, offset + e["length"])
        offset += e["length"]
    assert offset == 336203
    for path in sorted((args.dataset / "meta").glob("task-*.json")):
        task = int(path.stem.split("-")[-1])
        assert json.loads(path.read_text()) == [e for e in new_eps if e["task_index"] == task]
    ds = LiberoHistoryDataset(str(args.dataset), history_rotation_scale="command_range")
    ix, old_ix = WindowSceneIndex(args.dataset), WindowSceneIndex(args.source)
    shift = sum(e["length"] - 1 for e in old_eps[:1627])
    # Real CPU image/field reads at every episode boundary, plus the val.
    loaded = 0
    for i, e in enumerate(ix.episodes):
        for w in (int(ix.cumulative[i]), int(ix.cumulative[i + 1]) - 1):
            sample, scene = ds._getitem_impl(w), ix.load(w)
            assert sample["obs_images"].shape == (8, 3, 128, 128)
            assert all(torch.isfinite(v).all() for v in sample.values() if isinstance(v, torch.Tensor))
            expected = old_ix.load(w if w < shift else w + 371)
            assert scene["original_episode_index"] == expected["episode_index"]
            for key in ("sim_state", "future_eef_position", "future_eef_rotation", "history_eef_position", "held_mask"):
                np.testing.assert_array_equal(scene[key], expected[key])
            loaded += 1
    val = LiberoHistoryDataset(str(args.dataset), split="val", history_rotation_scale="command_range")
    assert len(ds) == len(ix) == 334022 and len(val) == 182
    for w in (0, len(val) - 1):
        assert val._getitem_impl(w)["obs_images"].shape == (8, 3, 128, 128)
        loaded += 1
    assert len(WindowSceneIndex(args.dataset, val_ratio=0)) == 334204
    diffs = {}
    for name in ("libero_normalization_stats.npy", "libero_history_normalization_stats.npy"):
        a, b = [np.load(root / "meta" / name, allow_pickle=True).item() for root in (args.source, args.dataset)]
        diffs[name] = {"old_sha256": sha256(args.source / "meta" / name),
                       "new_sha256": sha256(args.dataset / "meta" / name), "differences": differences(a, b)}
    write_json(out / "statistics_diff_all_fields.json", diffs)
    metrics = {label: normalization_metrics(np.load(root / "meta/libero_history_normalization_stats.npy", allow_pickle=True).item())
               for label, root in (("previous", args.source), ("filtered", args.dataset))}
    for label, path in (("previous", args.previous_audit), ("filtered", args.audit)):
        audit = json.loads(path.read_text())
        metrics[label].update({k: audit[k] for k in ("angle_history_target_rad", "angle_noisy_source_target_rad")})
        metrics[label]["audit_run_id"] = audit["run_id"]
        metrics[label]["audit_sha256"] = sha256(path)
    a, b = [json.loads(path.read_text())["episodes"] for path in (args.previous_audit, args.audit)]
    assert [(e["suite"], e["task"], e["windows"]) for e in a] == [(e["suite"], e["task"], e["windows"]) for e in b]
    # Independently inspect the removed demo; no simulator / GPU required.
    excluded = old_eps[1627]
    assert (excluded["suite"], excluded["task"], excluded["demo"], excluded["length"]) == (
        "libero_10", "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it", "demo_27", 372)
    with h5py.File(excluded["official_hdf5"], "r") as h:
        demo = h["data"][excluded["demo"]]
        position = demo["obs/ee_pos"][()]
        jump = position[201] - position[200]
        steps = [{"from_observation_frame": j, "to_observation_frame": j + 1,
                  "delta_mm": ((position[j + 1] - position[j]) * 1000).tolist(),
                  "distance_mm": float(np.linalg.norm(position[j + 1] - position[j]) * 1000)} for j in range(194, 201)]
        joints = demo["obs/joint_states"][()]
        with np.load(args.source / excluded["sidecar"]) as s:
            err = np.linalg.norm(s["eef_position"] - position[:-1], axis=1)
            rot = Rotation.from_rotvec(demo["obs/ee_ori"][:-1]).as_matrix()
            rerr = Rotation.from_matrix(s["eef_rotation"] @ rot.transpose(0, 2, 1)).magnitude()
            residual = {"frame": int(err.argmax()), "position_mm": float(err.max() * 1000),
                        "rotation_mrad": float(rerr.max() * 1000)}
    anomaly = {"episode": 1627, "demo": excluded["demo"], "task": excluded["task"], "steps": steps,
               "jump_norm_mm": float(np.linalg.norm(jump) * 1000), "jump_speed_m_s": float(np.linalg.norm(jump) * 20),
               "joint_delta_rad": (joints[201] - joints[200]).tolist(),
               "joint_max_abs_delta_rad": float(np.max(np.abs(joints[201] - joints[200]))), "eef_residual": residual,
               "remaining_eef_position_max_mm": max(e["eef_position_max_m"] for e in new_eps) * 1000,
               "source_episodes_over_2mm": [e["episode_index"] for e in old_eps if e["eef_position_max_m"] > .002]}
    np.testing.assert_allclose(np.array(metrics["filtered"]["measured_delta_max"])[[0, 2]], [.261, .290], atol=.001)
    np.testing.assert_allclose(metrics["filtered"]["measured_delta_min"][1], -.2485, atol=.0001)
    write_json(out / "subset_verification.json", {"run_id": Path(os.environ["AG_RUN_DIR"]).name,
        "dataset": str(args.dataset), "source": str(args.source), "episodes": len(new_eps), "frames": offset,
        "all_retained_fields_equal": True, "source_inventory_unchanged": True,
        "cpu_loaded_windows": loaded, "train_windows": len(ds), "val_windows": len(val), "all_windows": 334204,
        "first_shifted_train_window": shift, "window_shift": -371,
        "rotation_comparison_windows": sum(e["windows"] for e in b), "normalization": metrics, "anomaly": anomaly})


if __name__ == "__main__":
    main()
