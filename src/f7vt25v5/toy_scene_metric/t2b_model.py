"""T2b flow maps and same-information endpoint penalty, in B3 units.

The network exposes physical displacements, exactly like VelocityMLP. Both
losses divide by action_scale before taking coordinate-wise mean squares.
Consistency uses s~U(0,1), r~U(s,1), m=(s+r)/2. Its algebraically equivalent
average-velocity expression avoids subtracting two nearby positions and
dividing by a tiny r-s. The entire two-hop target is stop-gradient.
"""

import torch
from torch import nn

from .metric import barrier


class FlowMapMLP(nn.Module):
    def __init__(self, condition_dim, horizon=8, hidden_dim=256, depth=4, action_scale=0.035):
        super().__init__()
        if action_scale <= 0 or horizon < 1 or depth < 1:
            raise ValueError("Invalid network dimensions or action scale")
        self.horizon, self.action_scale = horizon, action_scale
        layers = [nn.Linear(horizon * 2 + condition_dim + 2, hidden_dim), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(hidden_dim, hidden_dim), nn.SiLU()))
        layers.append(nn.Linear(hidden_dim, horizon * 2))
        self.network = nn.Sequential(*layers)

    def forward(self, action, s, r, condition):
        features = torch.cat((action.flatten(1) / self.action_scale, s[:, None],
                              (r - s)[:, None], condition), dim=-1)
        return self.network(features).reshape(-1, self.horizon, 2) * self.action_scale


def phi(model, action, s, r, condition):
    return action + (r - s)[:, None, None] * model(action, s, r, condition)


def flow_map_losses(model, action, s, r, condition, target_velocity):
    anchor = ((model(action, s, s, condition) - target_velocity) / model.action_scale).square().mean()
    m = (s + r) / 2
    with torch.no_grad():
        first = model(action, s, m, condition)
        midpoint = action + ((r - s) / 2)[:, None, None] * first
        second = model(midpoint, m, r, condition)
        target = (first + second) / 2
    prediction = model(action, s, r, condition)
    consistency = ((prediction - target) / model.action_scale).square().mean()
    return anchor, consistency


def endpoint_penalty(endpoint, metric):
    """Mean over samples, SUM over H swept segments and original circles.

    No beta multiplier and no walls. Geometry is held fixed, while gradients
    propagate from distances through endpoint and all network outputs.
    """
    if metric.shrink != 0 or metric.kind != "soft":
        raise ValueError("Endpoint penalty requires original circles and soft barrier")
    distance = metric.distances((endpoint / metric.action_scale)[:, None])
    return barrier(distance, .05, "soft").sum((1, 2, 3)).mean()


@torch.no_grad()
def flow_map_sample(model, a0, condition, steps):
    """Uniform jumps and their dense midpoints; exactly steps model calls.

    A midpoint is the point halfway along that predicted jump, using the same
    average velocity (no extra network evaluation or geometric correction).
    """
    if steps < 1 or int(steps) != steps:
        raise ValueError("Expected positive integer jump count")
    action, probes = a0.clone(), {}
    for i in range(steps):
        s = torch.full((len(action),), i / steps, dtype=action.dtype)
        r = torch.full_like(s, (i + 1) / steps)
        velocity = model(action, s, r, condition)
        probes[(i + .5) / steps] = action + velocity / (2 * steps)
        action = action + velocity / steps
        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite flow-map prediction")
    return action, probes
