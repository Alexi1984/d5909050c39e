"""Compare the rebuilt training loader with official HDF5 at the 144 handover windows."""
import argparse
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np
from openwam.dataloader.libero_history import LiberoHistoryDataset

from scripts.server.libero_data.audit import maxima, norm10
from scripts.server.libero_data.format import write_json


def rotation_columns(vectors):
    matrices = np.stack([cv2.Rodrigues(v.astype(np.float64))[0] for v in vectors])
    return np.concatenate((matrices[:, :, 0], matrices[:, :, 1]), axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    root = parser.parse_args().dataset
    loader = LiberoHistoryDataset(str(root), history_rotation_scale="command_range")
    episodes = json.loads((root / "meta/scene_index.json").read_text())["episodes"]
    stats = np.load(root / "meta/libero_history_normalization_stats.npy", allow_pickle=True).item()
    assert len(episodes) == 1999 and len(loader) == 334022
    starts = np.cumsum([0] + [e["length"] - 1 for e in episodes[:-1]])
    selected = list(np.random.default_rng(7).choice(len(episodes) - 1, 18, replace=False))
    selected.extend([1625, 1626, 1627, 1628, 1997, 0])
    errors = {}
    checked = 0
    for i in selected:
        episode = episodes[i]
        length = episode["length"]
        with h5py.File(episode["official_hdf5"], "r") as source:
            demo = source["data"][episode["demo"]]
            rgb = demo["obs/agentview_rgb"][:-1]
            xyz = demo["obs/ee_pos"][:-1]
            rotation = rotation_columns(demo["obs/ee_ori"][:-1])
            fingers = demo["obs/gripper_states"][:-1]
            grip = np.clip(2 * (fingers[:, 0] - fingers[:, 1]) / .08 - 1, -1, 1)
            state = norm10(np.column_stack((xyz, rotation, grip)), stats["eef_state"])
            cmd = demo["actions"][1:]
            action = norm10(np.column_stack((cmd[:, :3], rotation_columns(cmd[:, 3:6]), -cmd[:, 6])), stats["eef"])
        for t in (0, 1, min(7, length - 2), (length - 2) // 2, length - 2, max(0, length - 9)):
            sample = loader._getitem_impl(int(starts[i] + t))
            history = np.maximum(np.arange(t - 7, t + 1), 0)
            target = np.clip(np.arange(t - 7, t + 9), 0, length - 1)
            pixels = rgb[history, ::-1, ::-1].transpose(0, 3, 1, 2)
            np.testing.assert_array_equal(sample["obs_images"].numpy(), pixels)
            maxima(errors, "obs_state", sample["obs_state"].numpy(), state[history], 1e-6)
            maxima(errors, "action", sample["action"].numpy(), action[target], 1e-6)
            checked += 1
    result = dict(windows=checked, train_windows=len(loader), agentview_rgb_exact=True,
                  max_abs_error=errors)
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/window_audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
