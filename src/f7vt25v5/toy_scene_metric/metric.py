"""Circle-only swept-segment metric in x=A/action_scale coordinates.

The analytic distance gradient includes every preceding displacement. Distances
are nonsmooth at exact centre hits and closest-feature switches; a zero normal
is used at the centre. No walls, softmin, radius inflation or clipped hard
barrier are silently substituted for the requested geometry.
"""

import torch


def barrier(distance, ell, kind):
    if ell <= 0 or kind not in ("soft", "hard"):
        raise ValueError("Invalid barrier")
    soft = ((ell - distance).clamp_min(0) / ell).square()
    if kind == "soft":
        return soft
    positive = distance.clamp_min(torch.finfo(distance.dtype).tiny ** 0.25)
    value = soft * (ell / positive).square()
    return torch.where(distance > 0, value, torch.full_like(value, float("inf")))


class SceneMetric:
    def __init__(self, positions, circles, present, robot_radius=0.015,
                 action_scale=0.035, ell=0.05, beta=40.0, form="conformal", kind="soft", shrink=0.0):
        if form not in ("conformal", "directional") or kind not in ("soft", "hard"):
            raise ValueError("Unknown metric form/barrier")
        if action_scale <= 0 or ell <= 0 or beta < 0 or shrink < 0:
            raise ValueError("Invalid metric scales")
        self.positions = torch.as_tensor(positions, dtype=torch.float64)
        self.circles = torch.as_tensor(circles, dtype=torch.float64)
        self.present = torch.as_tensor(present, dtype=torch.bool)
        self.robot_radius = robot_radius
        self.action_scale, self.ell, self.beta = action_scale, ell, beta
        self.form, self.kind, self.shrink = form, kind, shrink
        if torch.any(self.circles[..., 2][self.present] <= shrink):
            raise ValueError("Shrink must be smaller than every obstacle radius")

    @classmethod
    def from_pairs(cls, pairs, indices, scenes, **kwargs):
        by_id = {s.layout_id: s for s in scenes}
        selected = [by_id[pairs.layout_ids[i]] for i in indices]
        radii = {s.robot_radius for s in selected}
        if len(radii) != 1:
            raise ValueError("Batch requires one robot radius")
        count = max(1, max(len(s.circles) for s in selected))
        circles = torch.zeros(len(selected), count, 3, dtype=torch.float64)
        present = torch.zeros(len(selected), count, dtype=torch.bool)
        for i, scene in enumerate(selected):
            circles[i, :len(scene.circles)] = torch.from_numpy(scene.circles)
            present[i, :len(scene.circles)] = True
        return cls(pairs.positions[indices], circles, present, robot_radius=radii.pop(), **kwargs)

    def select(self, indices, **overrides):
        settings = {key: getattr(self, key) for key in
                    ("robot_radius", "action_scale", "ell", "beta", "form", "kind", "shrink")}
        settings.update(overrides)
        return SceneMetric(self.positions[indices], self.circles[indices], self.present[indices], **settings)

    def geometry(self, x):
        """x[B,Q,H,2] -> gaps/fractions[B,Q,H,J], normals[B,Q,H,J,2]."""
        if x.ndim != 4 or x.shape[0] != len(self.positions) or x.shape[-1] != 2:
            raise ValueError("Expected x[B,Q,H,2]")
        displacement = self.action_scale * x
        starts = self.positions[:, None, None, :] + displacement.cumsum(-2) - displacement
        centers = self.circles[:, None, None, :, :2]
        delta = displacement[..., None, :]
        numerator = ((centers - starts[..., None, :]) * delta).sum(-1)
        denominator = delta.square().sum(-1).clamp_min(1e-24)
        fraction = (numerator / denominator).clamp(0, 1)
        offset = starts[..., None, :] + fraction[..., None] * delta - centers
        norm = offset.square().sum(-1).clamp_min(1e-24).sqrt()
        normal = offset / norm[..., None]
        distance = norm - self.circles[:, None, None, :, 2] + self.shrink - self.robot_radius
        distance = torch.where(self.present[:, None, None], distance, torch.full_like(distance, float("inf")))
        return distance, fraction, normal

    def distances(self, x):
        return self.geometry(x)[0]

    def distance_gradients(self, x, dimensionless=False):
        _, fraction, normal = self.geometry(x)
        horizon = x.shape[-2]
        before = torch.tril(torch.ones(horizon, horizon, dtype=x.dtype), diagonal=-1)
        diagonal = torch.eye(horizon, dtype=x.dtype)
        weights = before[None, None, :, None, :] + fraction[..., None] * diagonal[None, None, :, None, :]
        gradients = self.action_scale * weights[..., None] * normal[..., None, :]
        gradients = gradients * self.present[:, None, None, :, None, None]
        return gradients / self.ell if dimensionless else gradients

    def quadratic(self, x, velocity):
        distance, fraction, normal = self.geometry(x)
        weight = barrier(distance, self.ell, self.kind)
        base = velocity.square().sum((-2, -1))
        if self.form == "conformal":
            value = base * (1 + self.beta * weight.sum((-2, -1)))
        else:
            preceding = velocity.cumsum(-2) - velocity
            closest_velocity = self.action_scale * (preceding[..., None, :] + fraction[..., None] * velocity[..., None, :])
            rate = (normal * closest_velocity).sum(-1) / self.ell
            # inf * 0 is undefined; hard infeasibility is handled explicitly.
            finite_weight = torch.where(torch.isfinite(weight), weight, torch.zeros_like(weight))
            value = base + self.beta * (finite_weight * rate.square()).sum((-2, -1))
        if self.kind == "hard":
            value = torch.where((distance > 0).all((-2, -1)), value, torch.full_like(value, float("inf")))
        return value

    def energy(self, points):
        """Simpson quadrature (three points per interval), uniform time knots."""
        delta = points[:, 1:] - points[:, :-1]
        fractions = torch.tensor([0., 0.5, 1.], dtype=points.dtype)
        query = points[:, :-1, None] + fractions[None, None, :, None, None] * delta[:, :, None]
        velocity = delta[:, :, None].expand_as(query)
        values = self.quadratic(query.flatten(1, 2), velocity.flatten(1, 2)).reshape(len(points), -1, 3)
        weights = torch.tensor([1., 4., 1.], dtype=points.dtype) / 6
        return 0.5 * (points.shape[1] - 1) * (values * weights).sum((1, 2))

    def minimum_gap(self, points, subdivisions=16):
        if subdivisions < 16:
            raise ValueError("At least 16 subdivisions per interval are required")
        fractions = torch.arange(subdivisions, dtype=points.dtype) / subdivisions
        query = points[:, :-1, None] + fractions[None, None, :, None, None] * (points[:, 1:] - points[:, :-1])[:, :, None]
        query = torch.cat((query.flatten(1, 2), points[:, -1:]), dim=1)
        return self.distances(query).amin((1, 2, 3))

    def straight_skip(self, a0, a1, knots=17, subdivisions=16):
        """Certified sufficient condition, stronger than just finite sampling.

        Along affine interpolation each spatial vertex moves at constant speed.
        The swept-segment distance is Lipschitz with the maximum vertex speed;
        the nearest grid point is at most half a grid interval away.
        """
        times = torch.linspace(0, 1, knots, dtype=a0.dtype)
        points = a0[:, None] + times[None, :, None, None] * (a1 - a0)[:, None]
        minimum = self.minimum_gap(points, subdivisions)
        speed = (self.action_scale * (a1 - a0).cumsum(-2)).norm(dim=-1).amax(-1)
        lower_bound = minimum - speed / (2 * (knots - 1) * subdivisions)
        return lower_bound >= self.ell, minimum, lower_bound
