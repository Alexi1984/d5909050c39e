"""Pair 40 old replay episodes to official demos by full command sequences."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.dataloader.transforms.rotation import _rotation_6d_to_matrix
from openwam.dataloader.utils.video_io import decode_video_frames
from scripts.server.libero_data.format import encode_action, encode_state, sample_frames, transform_image, write_json


def match_subsequence(needle, haystack, tolerance=2e-6):
    """Monotone command matching, explicit frame indices; -1 means no match."""
    result, cursor = [], 0
    for row in needle:
        matches = np.flatnonzero(np.max(np.abs(haystack[cursor:] - row), axis=1) <= tolerance)
        if not len(matches):
            return None
        cursor += int(matches[0])
        result.append(cursor)
        cursor += 1
    return np.asarray(result)


def matching_frame_bounds(needle, haystack, tolerance=2e-6):
    """Earliest/latest feasible frame per row across all complete matchings.

    Equality proves a row's time index is unique even with repeated commands.
    This is separate from identifying a unique source demonstration.
    """
    first = match_subsequence(needle, haystack, tolerance)
    if first is None:
        return None
    backward = match_subsequence(needle[::-1], haystack[::-1], tolerance)
    last = len(haystack) - 1 - backward[::-1]
    return first, last


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    args = p.parse_args()
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    oldroot = Path(os.environ["AG_DATA"]) / "libero-openwam"
    assert (oldroot / "meta/libero_normalization_stats.npy").is_file()
    old = LiberoHistoryDataset(str(oldroot), val_ratio=0, history_rotation_scale="command_range", history_stats_path=out / "old_history_stats.npy")
    manifest = json.loads((args.dataset / "meta/scene_index.json").read_text())
    conversion = json.loads((args.dataset / "meta/conversion.json").read_text())
    transform = conversion["stored_to_model_image_transform"]
    task_sources = {e["task_index"]: e for e in manifest["episodes"]}
    records = []
    for task_id, source in task_sources.items():
        text = source["prompt"].strip()
        ids = [tid for tid, s in old._task_idx_to_text.items() if s.strip().lower() == text.lower()]
        if len(ids) != 1:
            raise ValueError(f"Ambiguous prompt {text}: {ids}")
        candidates = []
        for e, row in old._eps_df.iterrows():
            if "tasks" in row and text.lower() not in [str(x).strip().lower() for x in row["tasks"]]:
                continue
            table = old._load_data_table(int(row["data/chunk_index"]), int(row["data/file_index"]))
            win = table.slice(int(row["_data_row_offset"]), int(row["length"])).to_pandas()
            if int(win["task_index"].iloc[0]) == ids[0]:
                candidates.append((e, row, win))
                break
        ep_local, row, win = candidates[0]
        commands = old._raw_action_eef10(win)
        candidates = []
        started = time.monotonic()
        with h5py.File(source["official_hdf5"], "r") as h:
            for name in h["data"]:
                raw = encode_action(h["data"][name]["actions"][()])
                # Cheap screening preserves exact full sequence matching.
                if match_subsequence(commands[:min(20, len(commands))], raw) is not None:
                    mapping = match_subsequence(commands, raw)
                    if mapping is not None:
                        candidates.append((name, mapping))
            if len(candidates) != 1:
                write_json(out / f"unmatched-{task_id:03d}.json", {"task": source["task"], "matching_demos": [c[0] for c in candidates]})
                raise ValueError(f"Expected unique full sequence match: {source['task']}, found {len(candidates)}")
            name, mapping = candidates[0]
            demo = h["data"][name]
            valid = np.flatnonzero(mapping > 0)
            take = valid[sample_frames(len(valid))]
            official_obs = mapping[take] - 1
            matched = next(e for e in manifest["episodes"] if e["task_index"] == task_id and e["demo"] == name)
            with np.load(args.dataset / matched["sidecar"], allow_pickle=False) as sidecar:
                new_action = sidecar["action"][mapping[valid] - 1]
                new_state = sidecar["observation_state"][official_obs]
            np.testing.assert_array_equal(new_action, encode_action(demo["actions"][()])[mapping[valid]])
            new_image_path = args.dataset / "images/observation.images.image" / f"chunk-{matched['image_chunk_index']:03d}" / f"file-{matched['image_file_index']:03d}.npy"
            new_images = np.load(new_image_path, mmap_mode="r", allow_pickle=False)
            old_state = old._raw_state_eef10(win)[take]
            camera = old._head_camera
            vp = oldroot / old._video_path_template.format(video_key=camera, chunk_index=int(row[f"videos/{camera}/chunk_index"]), file_index=int(row[f"videos/{camera}/file_index"]))
            video_frames = [int(old._ep_video_frame_offsets[camera][ep_local]) + int(t) for t in take]
            decoded = decode_video_frames(str(vp), video_frames, 256, 256)
            pixel = []
            for t, k, im in zip(take, official_obs, decoded):
                old_model = np.asarray(im.resize((320, 256), Image.Resampling.LANCZOS).resize((128, 128), Image.Resampling.LANCZOS))
                np.testing.assert_array_equal(new_images[k], demo["obs/agentview_rgb"][k])
                new_model = transform_image(new_images[k], transform)
                diff = old_model.astype(float) - new_model
                pixel.append({"old_frame": int(t), "official_observation_frame": int(k), "official_action_frame": int(k + 1),
                              "mae": float(np.abs(diff).mean()), "rmse": float(np.sqrt(np.mean(diff ** 2))), "max_abs": float(np.abs(diff).max())})
            rnew = _rotation_6d_to_matrix(new_state[:, 3:9].astype(float))
            rold = _rotation_6d_to_matrix(old_state[:, 3:9].astype(float))
            record = {"suite": source["suite"], "task": source["task"], "prompt": text,
                "old_episode_index": int(row["episode_index"]), "official_demo": name, "unique_full_command_sequence_match": True,
                "old_length": len(commands), "official_length": len(demo["actions"]),
                "new_episode_index": matched["episode_index"], "paired_action_rows": len(valid),
                "unpaired_old_rows_for_official_action0": np.flatnonzero(mapping == 0).tolist(),
                "official_action_frames_for_all_old_rows": mapping.tolist(),
                "skipped_official_actions": sorted(set(range(len(demo["actions"]))) - set(mapping.tolist())),
                "action_max_abs_all_channels": float(np.abs(commands[valid] - new_action).max()),
                "action_max_abs_per_channel": np.abs(commands[valid] - new_action).max(axis=0).tolist(),
                "sampled_position_error_m": np.linalg.norm(old_state[:, :3] - new_state[:, :3], axis=1).tolist(),
                "sampled_rotation_error_rad": Rotation.from_matrix(rold @ rnew.transpose(0, 2, 1)).magnitude().tolist(),
                "sampled_gripper_abs": np.abs(old_state[:, 9] - new_state[:, 9]).tolist(), "pixel_comparison": pixel,
                "same_index_without_mapping_is_not_assumed": True, "seconds": time.monotonic() - started}
            write_json(out / f"pair-{task_id:03d}.json", record)
            records.append(record)
            print({k: record[k] for k in ("suite", "task", "official_demo", "action_max_abs_all_channels")}, flush=True)
    write_json(out / "old_comparison.json", {"records": records, "run_id": Path(os.environ["AG_RUN_DIR"]).name})


if __name__ == "__main__":
    main()
