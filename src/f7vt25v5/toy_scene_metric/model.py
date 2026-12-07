"""Small CPU velocity field and Euler sampling with consistent dense output."""

import torch
from torch import nn


class VelocityMLP(nn.Module):
    def __init__(self, condition_dim, horizon=8, hidden_dim=192, depth=3, action_scale=0.035):
        super().__init__()
        if action_scale <= 0 or horizon < 1 or depth < 1:
            raise ValueError("Invalid network dimensions or action scale")
        self.horizon, self.action_scale = horizon, action_scale
        layers = [nn.Linear(horizon * 2 + condition_dim + 1, hidden_dim), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(hidden_dim, hidden_dim), nn.SiLU()))
        layers.append(nn.Linear(hidden_dim, horizon * 2))
        self.network = nn.Sequential(*layers)

    def forward(self, action, s, condition):
        features = torch.cat((action.flatten(1) / self.action_scale, s[:, None], condition), dim=-1)
        return self.network(features).reshape(-1, self.horizon, 2) * self.action_scale


@torch.no_grad()
def euler_sample(model, a0, condition, steps, probe_times=(0.25, 0.5, 0.75)):
    """Exactly `steps` field evaluations. Probes use Euler's linear dense output.

    Inserting probe times never changes the integration grid or terminal block.
    All returned blocks are raw predictions: no geometric correction or clip.
    """
    if steps < 1 or int(steps) != steps or any(s < 0 or s > 1 for s in probe_times):
        raise ValueError("Invalid integration steps or probe times")
    action, probes = a0.clone(), {}
    for i in range(steps):
        time = i / steps
        velocity = model(action, torch.full((len(action),), time, dtype=action.dtype), condition)
        for probe in probe_times:
            if probe not in probes and time - 1e-12 <= probe <= (i + 1) / steps + 1e-12:
                probes[probe] = action + (probe - time) * velocity
        action = action + velocity / steps
        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite Euler prediction")
    return action, probes
