"""Field-level C/J acceptance and full-window index validation for L3."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from benchmarks.utils.action_conversion import libero_obs_to_eef10
from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d
from benchmarks.utils.client import encode_numpy_b64
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.dataloader.libero_lossless_images import read_lossless_images
from openwam.dataloader.utils.stats_computation.libero_stats_computation import _load_columns
from openwam.deploy.obs_preprocess import ObsPreprocessor
from openwam.deploy.model_loader import _build_normalizer
from openwam.train.utils.checkpointing import save_normalization_stats
from openwam.model.action_flow.sources import CommandRangeHistorySource
from openwam.model.action_flow import rfmp, so3
from scripts.server.libero_data.format import sample_frames, save_npy, sha256, transform_image, write_json
from scripts.server.libero_data.window_scene import WindowSceneIndex


def matrix6(x):
    x = np.asarray(x, np.float64)
    b1 = x[..., :3] / np.linalg.norm(x[..., :3], axis=-1, keepdims=True)
    a2 = x[..., 3:] - (b1 * x[..., 3:]).sum(axis=-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-1)


def mm(x, s):
    x = np.asarray(x, np.float32)
    lower, upper = np.asarray(s["min"], np.float32), np.asarray(s["max"], np.float32)
    return np.clip(2 * (x - lower) / np.maximum(upper - lower, 1e-8) - 1, -1, 1)


def norm10(x, s):
    y = mm(x, s)
    y[:, 3:9] = x[:, 3:9]
    return y


def maxima(target, key, a, b, tolerance=0):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (key, a.shape, b.shape)
    error = float(np.max(np.abs(a.astype(float) - b.astype(float))))
    target[key] = max(target.get(key, 0.), error)
    if error > tolerance:
        raise AssertionError((key, error, tolerance))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--baseline-openwam", type=Path, required=True)
    p.add_argument("--expected-tasks", type=int, default=40, choices=[10, 40])
    args = p.parse_args()
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    torch.set_num_threads(1)
    started = time.monotonic()
    ds = LiberoHistoryDataset(str(args.dataset), history_rotation_scale="command_range")
    ix = WindowSceneIndex(args.dataset)
    manifest = json.loads((args.dataset / "meta/scene_index.json").read_text())
    conv = json.loads((args.dataset / "meta/conversion.json").read_text())
    stats = np.load(ds.normalization_stats_path, allow_pickle=True).item()
    oldroot = Path(os.environ["AG_DATA"]) / "libero-openwam"
    assert (oldroot / "meta/libero_normalization_stats.npy").is_file()
    old_inventory = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in oldroot.rglob("*") if p.is_file()}
    old = LiberoHistoryDataset(str(oldroot), history_rotation_scale="command_range", history_stats_path=out / "old_stats.npy")
    oldstats = np.load(old.normalization_stats_path, allow_pickle=True).item()
    stats_diff = {key: {kind: {"new": np.asarray(stats[key][kind]).tolist(), "old": np.asarray(oldstats[key][kind]).tolist(),
                             "new_minus_old": (np.asarray(stats[key][kind]) - np.asarray(oldstats[key][kind])).tolist()}
                       for kind in ("min", "max")} for key in ("eef", "eef_state", "measured_delta", "command_rotvec")}
    write_json(out / "statistics_comparison.json", stats_diff)
    empirical = {}
    for label, root, payload in (("new", args.dataset, stats), ("old", oldroot, oldstats)):
        empirical[label] = {}
        for key, values in zip(("eef", "eef_state"), _load_columns(root)):
            empirical[label][key] = {"min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(), "count": len(values)}
            for kind in ("min", "max"):
                np.testing.assert_array_equal(np.asarray(empirical[label][key][kind])[[0, 1, 2, 9]], np.asarray(payload[key][kind])[[0, 1, 2, 9]])
    write_json(out / "empirical_channel_ranges.json", empirical)

    # Actual checkpoint copy/load/normalizer entry points, with a tiny CPU
    # network solely to exercise preprocessing. Text equality here uses the
    # existing deterministic test hook; the training smoke uses real CLIP.
    from tests.test_action_policy_deploy import small_config, make_arch
    cfg = small_config(image_size=128)
    cfg.dataloader.dataset_dir = str(args.dataset)
    cfg.dataloader.history_rotation_scale = "command_range"
    cfg.model.architecture.history_rotation_scale = "command_range"
    arch = make_arch(cfg)
    arch.configure_training_dataset(ds)
    ckpt = out / "test_checkpoint"
    ckpt.mkdir()
    save_normalization_stats(str(ckpt), ds)
    weight = ckpt / "checkpoint_step_0.safetensors"
    arch.save_checkpoint(str(weight))
    arch.load_checkpoint(weight)
    normalizer = _build_normalizer(cfg, str(ckpt))
    arch.attach_normalizer(normalizer)
    assert sha256(ckpt / "normalization_stats.npy") == sha256(ds.normalization_stats_path)
    pre = ObsPreprocessor(multiview=False, camera_layout=["head_camera"], img_height=128, img_width=128, head_resize="stretch")
    checks, records, histories, targets = {}, [], [], []
    assert len(ds) == len(ix)
    checked_indices = 0
    for ep_local, row in ds._eps_df.iterrows():
        first, last = map(int, ds._cum_n_starts[ep_local:ep_local + 2])
        for w in range(first, last):
            e, t = ix.locate(w)
            assert e["episode_index"] == int(row["episode_index"]) and t == w - first
        checked_indices += last - first
    for split, ratio in (("val", .02), ("train", 0)):
        sub = LiberoHistoryDataset(str(args.dataset), split=split, val_ratio=ratio, history_rotation_scale="command_range")
        subix = WindowSceneIndex(args.dataset, split=split, val_ratio=ratio)
        assert len(sub) == len(subix)
        for j, row in sub._eps_df.iterrows():
            for w in (int(sub._cum_n_starts[j]), int(sub._cum_n_starts[j + 1]) - 1):
                e, t = subix.locate(w)
                assert e["episode_index"] == int(row["episode_index"])
                assert t in (0, int(row["length"]) - 2)
    # Independent SciPy/full-corpus ranges, including the held-out episode.
    deltas, rotations = [], []
    for e in manifest["episodes"]:
        with np.load(args.dataset / e["sidecar"], allow_pickle=False) as s:
            assert sha256(args.dataset / e["sidecar"]) == e["scene_sha256"]
            for key in ("sim_state", "eef_position", "eef_rotation", "recorded_eef_position", "recorded_eef_rotation",
                        "object_position_quaternion_wxyz", "gripper_qpos", "action", "observation_state"):
                assert np.isfinite(s[key]).all(), (e["episode_index"], key)
            assert s["sim_state"].shape == (e["length"], 1 + e["nq"] + e["nv"] + e["na"])
            assert s["object_names"].tolist() == e["object_names"]
            for key, offset in (("observation_frame", 0), ("action_frame", 1), ("sim_state_frame", 1)):
                np.testing.assert_array_equal(s[key], np.arange(e["length"]) + offset)
            with h5py.File(e["official_hdf5"], "r") as h:
                maxima(checks, "all_sidecars_vs_official_sim_state", s["sim_state"], h["data"][e["demo"]]["states"][1:])
            x = s["observation_state"]
            d = np.zeros((len(x), 6), np.float32)
            d[1:, :3] = np.diff(x[:, :3], axis=0) / .05
            r = matrix6(x[:, 3:9])
            d[1:, 3:] = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec() / .5
            d[0] = d[1]
            deltas.append(d)
            rotations.append(Rotation.from_matrix(matrix6(s["action"][:, 3:9])).as_rotvec().astype(np.float32))
    for key, values in (("measured_delta", np.concatenate(deltas)), ("command_rotvec", np.concatenate(rotations))):
        maxima(checks, "independent_full_corpus/" + key + "/min", values.min(axis=0), stats[key]["min"], 2e-6)
        maxima(checks, "independent_full_corpus/" + key + "/max", values.max(axis=0), stats[key]["max"], 2e-6)
    chosen = [e for e in manifest["episodes"] if e["demo"] == "demo_0"]
    assert len(chosen) == args.expected_tasks
    for e in chosen:
        local = int(np.flatnonzero(ds._eps_df["episode_index"].to_numpy() == e["episode_index"])[0])
        start = int(ds._cum_n_starts[local])
        with np.load(args.dataset / e["sidecar"], allow_pickle=False) as s, h5py.File(e["official_hdf5"], "r") as h:
            demo = h["data"][e["demo"]]
            state, actions = s["observation_state"], s["action"]
            # J: independent client conversion on the SAME recorded state.
            client_states = np.stack([libero_obs_to_eef10(pp, qq, gg) for pp, qq, gg in zip(
                demo["obs/ee_pos"][:-1], Rotation.from_rotvec(demo["obs/ee_ori"][:-1]).as_quat(), demo["obs/gripper_states"][:-1])])
            maxima(checks, "recorded_state_client_conversion", state, client_states, 8e-7)
            restored_actions = np.stack([native_eef10_to_libero7d(a) for a in actions])
            maxima(checks, "native_command_roundtrip", restored_actions, demo["actions"][1:], 4e-7)
            maxima(checks, "normalized_action_inverse", normalizer.unnormalize(ds._normalize_array(actions)), actions, 4e-7)
            path = args.dataset / "images/observation.images.image" / f"chunk-{e['image_chunk_index']:03d}" / f"file-{e['image_file_index']:03d}.npy"
            disk = np.load(path, mmap_mode="r")
            maxima(checks, "disk_pixels_lossless", disk, demo["obs/agentview_rgb"][:-1])
            for t in sample_frames(len(state) - 1):
                sample = ds._getitem_impl(start + int(t))
                take = np.maximum(np.arange(t - 7, t + 1), 0)
                obs = []
                for j in take:
                    pixels = transform_image(disk[j], conv["stored_to_model_image_transform"])
                    obs.append(pre.preprocess({"images": {"head_camera": encode_numpy_b64(pixels)}, "state": state[j], "prompt": e["prompt"]}))
                past = actions[max(0, t - 8):t]
                for source, key in (("measured_delta", "history_measured_delta"), ("past_action", "history_action")):
                    arch.history_source = source
                    train = arch.prepare_inputs([sample])
                    deploy = arch.build_deploy_inputs(obs, past, e["prompt"])
                    for field in ("obs_images", "obs_state", "history", "text_emb"):
                        maxima(checks, source + "/" + field, train[field].detach().numpy(), deploy[field].detach().numpy())
                    maxima(checks, key, deploy["history"].numpy()[0], sample[key].numpy())
                expected_rows = np.clip(np.arange(t - 7, t + 9), 0, len(actions) - 1)
                maxima(checks, "target_action_rows", sample["action"], norm10(actions[expected_rows], stats["eef"]), 3e-7)
                x = state[take]
                motion = np.zeros((8, 6), np.float32)
                motion[1:, :3] = (x[1:, :3] - x[:-1, :3]) / .05
                r = matrix6(x[:, 3:9])
                motion[1:, 3:] = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec() / .5
                motion[0] = motion[1]
                m = mm(motion, stats["measured_delta"])
                lo, hi = stats["command_rotvec"]["min"], stats["command_rotvec"]["max"]
                rv = lo + (m[:, 3:] + 1) * (hi - lo) / 2
                rh = Rotation.from_rotvec(rv).as_matrix()
                expected = np.c_[m[:, :3], rh[:, :, 0], rh[:, :, 1], norm10(x, stats["eef_state"])[:, 9]].astype(np.float32)
                expected[0] = expected[1]  # reference copies the full first history row
                maxima(checks, "independent_measured_delta", sample["history_measured_delta"], expected, 1e-5)
                scene = ix.load(start + int(t))
                maxima(checks, "scene_sim_state", scene["sim_state"], demo["states"][t + 1])
                assert scene["observation_frame"] == t and scene["action_frame"] == scene["sim_state_frame"] == t + 1
                target_rows = sample["action"].numpy()[7:15]
                histories.append(sample["history_measured_delta"].numpy())
                targets.append(target_rows)
            records.append({"episode": e["episode_index"], "suite": e["suite"], "task": e["task"], "windows": len(sample_frames(len(state) - 1))})
    # Same 128 simulated image through the training reader and PNG deployment.
    render_preprocess_count = 0
    for path in sorted(args.alignment.parent.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            rendered = z["rendered_raw"]
            stage = out / (path.stem + ".npy")
            # Measured raw->stored transform is identity for this source; keep
            # the general manifest mapping explicit for a future source.
            source = json.loads((args.dataset / "meta/source.json").read_text())
            save_npy(stage, transform_image(rendered, source["raw_render_to_stored"]))
            train = read_lossless_images(stage, range(len(rendered)), conv["stored_to_model_image_transform"])
            for a, raw in zip(train, rendered):
                b = pre.preprocess({"images": {"head_camera": encode_numpy_b64(raw[::-1, ::-1])}, "prompt": ""})["image"]
                maxima(checks, "render128_training_vs_deploy_preprocessing", a, np.asarray(b))
                render_preprocess_count += 1
    # Default old corpus outputs vs the exact pre-L3 source module.
    spec = importlib.util.spec_from_file_location("_l3_old_history", args.baseline_openwam / "openwam/dataloader/libero_history.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    baseline = mod.LiberoHistoryDataset(str(oldroot), history_rotation_scale="command_range", history_stats_path=out / "old_stats.npy")
    for w in np.linspace(0, len(old) - 1, 24, dtype=int):
        a, b = old._getitem_impl(int(w)), baseline._getitem_impl(int(w))
        assert a["prompt"] == b["prompt"]
        for key in a.keys() - {"prompt"}:
            maxima(checks, "legacy_bits/" + key, a[key], b[key])
    assert old_inventory == {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in oldroot.rglob("*") if p.is_file()}
    h, y = torch.tensor(np.stack(histories)), torch.tensor(np.stack(targets))
    source = CommandRangeHistorySource(noise_var=.25, noise_dims=[9])
    source.configure(stats["command_rotvec"])
    torch.manual_seed(0)
    euclidean = source.sample(y, h)
    torch.manual_seed(0)
    manifold = rfmp.pack(*source.sample_state(y, h))
    maxima(checks, "euclidean_so3_same_source_bits", euclidean, manifold)
    ry = so3.rot6d_to_matrix(y[..., 3:9].double())
    def angles(x):
        r = so3.rot6d_to_matrix(x[..., 3:9].double())
        a = torch.linalg.vector_norm(so3.log(r.transpose(-1, -2) @ ry), dim=-1).numpy()
        return {"p50": float(np.quantile(a, .5)), "p90": float(np.quantile(a, .9)), "p99": float(np.quantile(a, .99)), "max": float(a.max())}
    zero = mm(np.zeros((1, 6), np.float32), stats["measured_delta"])[0, 3:]
    lo, hi = stats["command_rotvec"]["min"], stats["command_rotvec"]["max"]
    report = {"run_id": Path(os.environ["AG_RUN_DIR"]).name, "max_errors": checks, "episodes": records,
        "all_train_window_indices_checked": checked_indices, "render_preprocessing_samples": render_preprocess_count,
        "angle_history_target_rad": angles(h), "angle_noisy_source_target_rad": angles(euclidean),
        "rotation_noise_std_rad": (.25 * (hi - lo)).tolist(), "zero_motion_history_rotvec": (lo + (zero + 1) * (hi - lo) / 2).tolist(),
        "checkpoint_stats_sha256": sha256(ckpt / "normalization_stats.npy"), "old_corpus_unmodified": True,
        "text_hook": "deterministic existing test hook for field parity; real frozen CLIP exercised by training smoke",
        "seconds": time.monotonic() - started}
    write_json(out / "audit.json", report)


if __name__ == "__main__":
    main()
