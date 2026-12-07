"""Training-path interface; all coordinates are physical per-step displacements.

Stage two supplies times[K], points[N,K,H,2], velocities[N,K,H,2] (dA/ds)
and ordered sample_ids[N]. Cubic Hermite interpolation uses both positions and
tangents and returns the derivative of the interpolated curve, not an unrelated
velocity interpolation. Nonuniform shared time knots are supported.
"""

from pathlib import Path
import hashlib

import numpy as np
import torch


def _queries(indices, s, count):
    indices = torch.as_tensor(indices, dtype=torch.long)
    s = torch.as_tensor(s, dtype=torch.float32)
    if indices.ndim != 1 or s.shape != indices.shape:
        raise ValueError("Expected equally sized one-dimensional indices and times")
    if torch.any(indices < 0) or torch.any(indices >= count):
        raise ValueError("Path index out of bounds")
    if not torch.isfinite(s).all() or torch.any(s < 0) or torch.any(s > 1):
        raise ValueError("Path times must be in [0, 1]")
    return indices, s


class LinearPath:
    def __init__(self, a0, a1):
        self.a0, self.a1 = (torch.as_tensor(x, dtype=torch.float32) for x in (a0, a1))
        if self.a0.shape != self.a1.shape or self.a0.ndim != 3 or self.a0.shape[-1] != 2:
            raise ValueError("Expected matching [N,H,2] endpoints")
        if not torch.isfinite(self.a0).all() or not torch.isfinite(self.a1).all():
            raise ValueError("Nonfinite endpoints")

    def sample(self, indices, s):
        indices, s = _queries(indices, s, len(self.a0))
        velocity = self.a1[indices] - self.a0[indices]
        point = self.a0[indices] + s[:, None, None] * velocity
        point = torch.where((s == 1)[:, None, None], self.a1[indices], point)
        return point, velocity


class DiscretePath:
    def __init__(self, times, points, velocities, sample_ids):
        self.times, self.points, self.velocities = (
            torch.as_tensor(x, dtype=torch.float32) for x in (times, points, velocities)
        )
        self.sample_ids = np.asarray(sample_ids, dtype=str)
        if self.times.ndim != 1 or len(self.times) < 2:
            raise ValueError("At least two shared time knots are required")
        if self.times[0] != 0 or self.times[-1] != 1 or torch.any(torch.diff(self.times) <= 0):
            raise ValueError("Knots must increase strictly from 0 to 1")
        if (self.points.ndim != 4 or self.points.shape[-1] != 2
                or self.points.shape != self.velocities.shape or self.points.shape[1] != len(self.times)):
            raise ValueError("Expected points and velocities of shape [N,K,H,2]")
        if self.sample_ids.shape != (len(self.points),) or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("Expected unique ordered sample IDs")
        if not all(torch.isfinite(x).all() for x in (self.times, self.points, self.velocities)):
            raise ValueError("Nonfinite precomputed path")

    def sample(self, indices, s):
        indices, s = _queries(indices, s, len(self.points))
        left = (torch.searchsorted(self.times, s, right=True) - 1).clamp(0, len(self.times) - 2)
        dt = (self.times[left + 1] - self.times[left])[:, None, None]
        u = (s - self.times[left])[:, None, None] / dt
        p0, p1 = self.points[indices, left], self.points[indices, left + 1]
        v0, v1 = self.velocities[indices, left], self.velocities[indices, left + 1]
        # Difference form avoids cancellation of a common absolute position.
        delta = p1 - p0
        a = dt * (v0 + v1) - 2 * delta
        b = 3 * delta - dt * (2 * v0 + v1)
        point = p0 + u * (dt * v0 + u * (b + u * a))
        velocity = v0 + u * (2 * b + 3 * u * a) / dt
        point = torch.where((s == 0)[:, None, None], self.points[indices, 0], point)
        point = torch.where((s == 1)[:, None, None], self.points[indices, -1], point)
        velocity = torch.where((s == 0)[:, None, None], self.velocities[indices, 0], velocity)
        velocity = torch.where((s == 1)[:, None, None], self.velocities[indices, -1], velocity)
        return point, velocity

    def validate_pairs(self, a0, a1, sample_ids):
        if not np.array_equal(self.sample_ids, np.asarray(sample_ids, dtype=str)):
            raise ValueError("Precomputed path sample IDs/order differ from training pairs")
        for actual, expected in ((self.points[:, 0], a0), (self.points[:, -1], a1)):
            expected = torch.as_tensor(expected, dtype=torch.float32)
            if actual.shape != expected.shape or not torch.allclose(actual, expected, atol=1e-7, rtol=1e-6):
                raise ValueError("Precomputed path endpoints differ from training pairs")

    @classmethod
    def from_linear(cls, a0, a1, sample_ids, knots=9):
        times = torch.linspace(0, 1, knots)
        linear = LinearPath(a0, a1)
        velocity = linear.a1 - linear.a0
        points = linear.a0[:, None] + times[None, :, None, None] * velocity[:, None]
        return cls(times, points, velocity[:, None].expand_as(points).clone(), sample_ids)

    def save(self, destination):
        with Path(destination).open("xb") as handle:
            np.savez_compressed(handle, times=self.times.numpy(), points=self.points.numpy(),
                                velocities=self.velocities.numpy(), sample_ids=self.sample_ids)

    @classmethod
    def load(cls, source, a0, a1, sample_ids):
        with np.load(source, allow_pickle=False) as archive:
            result = cls(*(archive[key] for key in ("times", "points", "velocities", "sample_ids")))
        result.validate_pairs(a0, a1, sample_ids)
        return result


def endpoint_digest(a0, a1, sample_ids):
    digest = hashlib.sha256()
    for value in (a0, a1):
        array = torch.as_tensor(value, dtype=torch.float32).contiguous().numpy()
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    for identity in sample_ids:
        digest.update(str(identity).encode() + b"\0")
    return digest.hexdigest()


class SelectivePath:
    """T1 sample(indices,s) API; only affected samples have stored Hermite data."""
    def __init__(self, a0, a1, sample_ids, discrete):
        self.linear = LinearPath(a0, a1)
        self.sample_ids = np.asarray(sample_ids, dtype=str)
        if len(self.sample_ids) != len(self.linear.a0) or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("Expected unique pair-noise IDs")
        self.discrete = discrete
        lookup = {identity: i for i, identity in enumerate(self.sample_ids)}
        if any(identity not in lookup for identity in discrete.sample_ids):
            raise ValueError("Unknown precomputed sample ID")
        self.stored_indices = torch.tensor([lookup[identity] for identity in discrete.sample_ids], dtype=torch.long)
        self.lookup = torch.full((len(self.sample_ids),), -1, dtype=torch.long)
        self.lookup[self.stored_indices] = torch.arange(len(self.stored_indices))
        discrete.validate_pairs(self.linear.a0[self.stored_indices], self.linear.a1[self.stored_indices],
                                self.sample_ids[self.stored_indices.numpy()])

    def sample(self, indices, s):
        indices, s = _queries(indices, s, len(self.sample_ids))
        points, velocities = self.linear.sample(indices, s)
        stored = self.lookup[indices]
        mask = stored >= 0
        if mask.any():
            points[mask], velocities[mask] = self.discrete.sample(stored[mask], s[mask])
        return points, velocities

    def save(self, destination):
        with Path(destination).open("xb") as handle:
            np.savez_compressed(handle, times=self.discrete.times.numpy(), points=self.discrete.points.numpy(),
                velocities=self.discrete.velocities.numpy(), sample_ids=self.discrete.sample_ids,
                endpoint_digest=endpoint_digest(self.linear.a0, self.linear.a1, self.sample_ids))

    @classmethod
    def load(cls, source, a0, a1, sample_ids):
        with np.load(source, allow_pickle=False) as archive:
            if str(archive["endpoint_digest"]) != endpoint_digest(a0, a1, sample_ids):
                raise ValueError("Noisy endpoints or pair-noise identity differ from precomputation")
            discrete = DiscretePath(*(archive[key] for key in ("times", "points", "velocities", "sample_ids")))
        return cls(a0, a1, sample_ids, discrete)
