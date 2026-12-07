"""Files of scene-geodesic labels and their use in training.

A label set belongs to one dataset, metric form, coordinate scope, (ell, beta), and number of noise draws M. Window w with draw d (training epoch
modulo M) has the start z0(w,d) of the A2A source with the seed `label_seed(w,d)`, and a path to z1(w) in z coordinates. Files:

  manifest.json   settings, counts, solver statistics
  index.npy       int32 [W,M]: row of points.npy, or -1 when the straight path is already the geodesic (gap >= ell)
  points.npy      float32 [N,K,H,7]: knots (position, rotation vector, gripper) in g-arc-length spacing.
                  For scene_dofs=arm the last coordinate is zero: the arm alone determines arc length,
                  and the displacement reader preserves the production linear gripper path exactly.

Straight rows need nothing: the path of the network is the product geodesic from its own noisy start to the target.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .manifold import Product, pack, so3, unpack
from .paths import DiscretePath, NetworkPath, reparameterize


def label_seed(window, draw):
    """Deterministic 63-bit seed of one noise draw of one training window."""
    return int.from_bytes(hashlib.sha256(f'{int(window)}:{int(draw)}'.encode()).digest()[:8], 'little') % (2 ** 63 - 1)


def statistics_digest(stats):
    """sha256 of the float32 min/max/mean/std arrays of one statistics block (order fixed, extra keys ignored)."""
    digest = hashlib.sha256()
    for key in ('min', 'max', 'mean', 'std'):
        array = np.ascontiguousarray(np.asarray(stats[key], dtype=np.float32))
        digest.update(f'{key}:{array.shape}:'.encode() + array.tobytes())
    return digest.hexdigest()


def encode_points(points):
    """[...,13] double states to [...,7] (position, rotation vector, gripper)."""
    p, r, g = unpack(points)
    return torch.cat((p, so3.log(r), g), -1)


def decode_points(values):
    p, w, g = values[..., :3], values[..., 3:6], values[..., 6:7]
    return pack(p.double(), so3.exp(w.double()), g.double())


class PathLabels:
    """Read-only labels. `get(window, draw)` returns the [K,H,7] knots or None for a straight pair."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        if not self.manifest['complete']:
            raise ValueError('Label set is incomplete')
        self.index = np.load(self.directory / 'index.npy', mmap_mode='r')
        self.points = np.load(self.directory / 'points.npy', mmap_mode='r') if self.manifest['rows'] else None
        self.windows, self.draws = self.index.shape
        self.knots = int(self.manifest['settings']['knots'])

    def __len__(self):
        return self.windows

    def check_statistics(self, command_stats, measured_delta_stats):
        """The path was computed in the coordinates of these normalization statistics; refuse to use it with others."""
        for name, stats in (('command_rotvec', command_stats), ('measured_delta', measured_delta_stats)):
            if self.manifest['statistics'][name] != statistics_digest(stats):
                raise ValueError(f'Label set was computed with other {name} statistics')

    def row(self, window, draw):
        return int(self.index[window, draw % self.draws])

    def get(self, window, draw):
        row = self.row(window, draw)
        if row < 0:
            return None
        return torch.from_numpy(np.array(self.points[row]))
