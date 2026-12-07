"""Training-only endpoint penalty of the same-information control (arm C).

J is SceneMetric.penalty of a predicted future block: the sum over the steps and the obstacle groups of the soft barrier
phi(d) = ((ell - d)_+ / ell)^2 of the swept gripper and held object, with no beta and no weight inside. The predicted future motion
is the recorded one displaced by the prediction error of the network, z_pred = z1 (+) (x_hat (-) x1), in body coordinates; this is
the identification used for the displacement of the label paths. Geometry is constant, gradients flow through x_hat.
"""
import numpy as np
import torch

from .fast import FlatScene, candidates, unique_poses
from .manifold import from_eef10, pack, so3, unpack
from .mapping import HistoryMapping
from .metric import barrier


def block_penalty(rows, mapping, z, ell):
    """J [B] of future blocks z [B,H,13] (double, may require grad) under the geometry of `rows`."""
    position, rotation = unique_poses(mapping, z[:, None])
    with torch.no_grad():
        found = candidates(rows, position.detach(), rotation.detach(), ell)
    distance = FlatScene.build(rows, *found[:4]).distances(position, rotation, ell)
    return barrier(distance, ell).sum((-2, -1))[:, 0]


def displaced_future(z1, target, predicted):
    """z_pred [B,H,13] double: z1 (EEF10) displaced by the difference of two command blocks (EEF10)."""
    pz, rz, gz = unpack(from_eef10(z1))
    px, rx, gx = unpack(from_eef10(target))
    ph, rh, gh = unpack(from_eef10(predicted))
    return pack(pz + ph - px, rz @ (rx.transpose(-1, -2) @ rh), gz + gh - gx)


class EndpointPenalty:
    """J of predicted endpoints at dataset frames. `measured_delta_stats` and `command_stats` are the dataset's own."""

    def __init__(self, geometry, assets, measured_delta_stats, command_stats, ell, device):
        from .store import GeometryStore
        self.store, self.ell = GeometryStore(geometry, assets, device), float(ell)
        self.measured, self.command = measured_delta_stats, command_stats

    def mapping(self, position, rotation):
        return HistoryMapping.from_stats(position, rotation, self.measured, self.command)

    def __call__(self, frames, z1, target, predicted):
        frames = np.asarray(torch.as_tensor(frames).cpu())
        rows, position, rotation = self.store.rows(frames)
        z = displaced_future(z1, target, predicted)
        return block_penalty(rows, self.mapping(position, rotation), z, self.ell)
