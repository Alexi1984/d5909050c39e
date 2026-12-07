"""Lossless official LIBERO export conventions (no simulation imports)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CAMERAS = {"observation.images.image": "agentview_rgb",
           "observation.images.image2": "eye_in_hand_rgb"}


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def save_npy(path, value, *, allow_pickle=False):
    with Path(path).open("xb") as f:
        np.save(f, value, allow_pickle=allow_pickle)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rot6d(rotvec):
    r = Rotation.from_rotvec(np.asarray(rotvec)).as_matrix()
    return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)


def encode_action(raw):
    raw = np.asarray(raw)
    return np.c_[raw[:, :3], rot6d(raw[:, 3:6]), -raw[:, 6]].astype(np.float32)


def encode_state(position, rotvec, fingers):
    grip = np.clip(2 * (fingers[:, 0] - fingers[:, 1]) / 0.08 - 1, -1, 1)
    return np.c_[position, rot6d(rotvec), grip].astype(np.float32)


def aligned_rows(demo):
    """One transition row per k=0..T-2; discard only a[0] and obs[T-1]."""
    n = len(demo["actions"])
    if n < 3:
        raise ValueError("Official demo must yield at least one history window")
    state = encode_state(demo["obs/ee_pos"][:-1], demo["obs/ee_ori"][:-1],
                         demo["obs/gripper_states"][:-1])
    return state, encode_action(demo["actions"][1:])


def transform_image(image, name):
    if name == "identity":
        return image
    if name == "flip_ud":
        return image[..., ::-1, :, :]
    if name == "flip_lr":
        return image[..., :, ::-1, :]
    if name == "rotate_180":
        return image[..., ::-1, ::-1, :]
    raise ValueError(name)


def sample_frames(n):
    return np.unique(np.clip([0, 1, 3, 7, 8, n // 4, n // 2, 3 * n // 4, n - 1], 0, n - 1))
