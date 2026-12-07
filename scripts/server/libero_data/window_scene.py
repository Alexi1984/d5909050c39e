"""Map a dataset window to its demonstration, frame and stored simulator state."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class WindowSceneIndex:
    def __init__(self, dataset_dir, *, split="train", val_ratio=0.02):
        self.root = Path(dataset_dir)
        manifest = json.loads((self.root / "meta/scene_index.json").read_text())
        if not manifest.get("complete"):
            raise ValueError("Dataset export is incomplete")
        if (self.root / "meta/excluded_episodes.json").exists():
            raise ValueError("External exclusion filters require a new explicitly matched index")
        info = json.loads((self.root / "meta/info.json").read_text())
        eps = sorted(manifest["episodes"], key=lambda e: e["episode_index"])
        spec = info.get("splits", {}).get(split)
        if spec is not None:
            first, end = map(int, spec.split(":"))
            eps = [e for e in eps if first <= e["episode_index"] < end]
        elif split != "train":
            eps = []
        if split == "train" and val_ratio > 0:
            eps = eps[:-1]
        self.episodes = eps
        self.cumulative = np.r_[0, np.cumsum([max(0, e["length"] - 1) for e in eps])]

    def __len__(self):
        return int(self.cumulative[-1])

    def locate(self, window_index):
        if not isinstance(window_index, (int, np.integer)) or window_index < 0 or window_index >= len(self):
            raise IndexError(window_index)
        e = int(np.searchsorted(self.cumulative, window_index, side="right") - 1)
        return self.episodes[e], int(window_index - self.cumulative[e])

    def load(self, window_index):
        episode, t = self.locate(window_index)
        result = dict(episode, window_index=int(window_index), current_frame=t,
                      model_xml_path=str(self.root / episode["model_xml"]))
        with np.load(self.root / episode["sidecar"], allow_pickle=False) as s:
            for key in ("observation_frame", "action_frame", "sim_state_frame"):
                result[key] = int(s[key][t])
            for key in ("sim_state", "eef_position", "eef_rotation", "gripper_qpos", "object_position_quaternion_wxyz", "held_mask"):
                result[key] = s[key][t].copy()
            result["object_names"] = s["object_names"].tolist()
            result["held_object_names"] = [name for name, held in zip(result["object_names"], result["held_mask"]) if held]
            n = len(s["recorded_eef_position"])
            requested = np.arange(t + 1, t + 9)
            frames = np.minimum(requested, n - 1)
            result["future_observation_frames"] = frames
            result["future_valid"] = requested < n
            result["future_sim_state_available"] = requested < n - 1
            result["future_eef_position"] = s["recorded_eef_position"][frames]
            result["future_eef_rotation"] = s["recorded_eef_rotation"][frames]
            # Expose fresh-forward poses separately. The final official obs
            # has no states[T]; do not invent a restored pose for that row.
            available = result["future_sim_state_available"]
            result["future_restored_eef_position"] = np.full((8, 3), np.nan)
            result["future_restored_eef_rotation"] = np.full((8, 3, 3), np.nan)
            result["future_restored_eef_position"][available] = s["eef_position"][requested[available]]
            result["future_restored_eef_rotation"][available] = s["eef_rotation"][requested[available]]
            result["recorded_current_eef_position"] = s["recorded_eef_position"][t]
            result["recorded_current_eef_rotation"] = s["recorded_eef_rotation"][t]
            result["history_observation_frames"] = np.maximum(np.arange(t - 7, t + 1), 0)
            history = result["history_observation_frames"]
            result["history_eef_position"] = s["recorded_eef_position"][history]
            result["history_eef_rotation"] = s["recorded_eef_rotation"][history]
            result["history_restored_eef_position"] = s["eef_position"][history]
            result["history_restored_eef_rotation"] = s["eef_rotation"][history]
            result["future_pose_source"] = "official obs/ee_pos and obs/ee_ori; edge repetition marked invalid"
        return result


def load_window_scene(dataset_dir, window_index, *, split="train", val_ratio=0.02):
    """For repeated queries construct WindowSceneIndex once and call .load(w)."""
    return WindowSceneIndex(dataset_dir, split=split, val_ratio=val_ratio).load(window_index)
