"""Measured-motion coordinates only; no learned command response model.

The affine decoder is exactly L2 A2AScale.decode_normalized, after undoing
OpenWAM's command-range rotation alignment. Rotation increments are WORLD
rotvecs (left composition); the optimization tangent is BODY angular velocity.
Aperture/held membership are frozen at the context, as in L1c/L2.
"""
import torch
from .manifold import unpack, so3


class HistoryMapping:
    def __init__(self, position, rotation, md_low, md_span, command_low, command_span):
        self.position, self.rotation = position, rotation
        self.md_low, self.md_span = md_low, md_span
        self.command_low, self.command_span = command_low, command_span
        if torch.any(md_span <= 0) or torch.any(command_span <= 0):
            raise ValueError('Normalization spans must be positive')

    @classmethod
    def from_scale(cls, scale, position, rotation):
        tensor = lambda a: torch.as_tensor(a, device=position.device, dtype=position.dtype)
        return cls(position, rotation, tensor(scale.md_low), tensor(scale.md_span),
                   tensor(scale.act_low[3:]), tensor(scale.act_span[3:]))

    @classmethod
    def from_stats(cls, position, rotation, measured_delta, command):
        """From the dataset's float32 statistics blocks (min/max of measured_delta [6] and command_rotvec [3])."""
        tensor = lambda a: torch.as_tensor(a, device=position.device, dtype=position.dtype)
        low, high = (tensor(measured_delta[k]) for k in ('min', 'max'))
        c_low, c_high = (tensor(command[k]) for k in ('min', 'max'))
        return cls(position, rotation, low, high - low, c_low, c_high - c_low)

    def select(self, ids):
        return HistoryMapping(self.position[ids], self.rotation[ids], self.md_low,
                              self.md_span, self.command_low, self.command_span)

    def increments(self, x):
        p, r, _ = unpack(x)
        zrot = 2 * (so3.log(r) - self.command_low) / self.command_span - 1
        z = torch.cat((p, zrot), -1)
        scale = x.new_tensor([.05, .05, .05, .5, .5, .5])
        return (self.md_low + .5 * (z + 1) * self.md_span) * scale

    def poses(self, x, sweep_samples=3):
        """Include f=0,1/2,1 (or a finer uniform grid) for each of H steps.

        This is sampled sweeping, NOT continuous collision detection. It is
        used identically in G and J; dense exact audit reports sampling error.
        """
        if sweep_samples < 3:
            raise ValueError('At least three subposes per physical step')
        d = self.increments(x); b, q, h, _ = d.shape
        f = torch.linspace(0, 1, sweep_samples, device=x.device, dtype=x.dtype)
        before = self.position[:, None, None] + d[..., :3].cumsum(2) - d[..., :3]
        p = before[:, :, :, None] + f[None, None, None, :, None] * d[:, :, :, None, :3]
        r = self.rotation[:, None].expand(b, q, 3, 3); rows = []
        for k in range(h):
            dr = so3.exp(d[:, :, k, 3:6])
            # Principal SO(3) geodesic for subposes, never matrix interpolation.
            w = so3.log(dr)
            rows.append(so3.exp(f[None, None, :, None] * w[:, :, None]) @ r[:, :, None])
            r = dr @ r
        return p, torch.stack(rows, 2)

    def straight_speed_bound(self, a0, a1, extent):
        """Global s-Lipschitz bound on sampled swept ball centers.

        On a principal Log chart ||D Log|| <= pi/2. Crossing either chart cut
        disables skipping. The SDF and min over features are 1-Lipschitz.
        """
        p0, r0, _ = unpack(a0); p1, r1, _ = unpack(a1)
        w = so3.log(r0.transpose(-1, -2) @ r1).norm(dim=-1)
        chart = torch.minimum(so3.log(r0).norm(dim=-1), so3.log(r1).norm(dim=-1)) + w
        valid = (chart < torch.pi - 1e-4).all(-1)
        up = (.025 * self.md_span[:3] * (p1 - p0)).norm(dim=-1)
        ur = (.5 * self.md_span[3:] / self.command_span).abs().max() * (torch.pi / 2) * w
        d0 = self.increments(a0[:, None])[:, 0, :, 3:].norm(dim=-1)
        d1 = self.increments(a1[:, None])[:, 0, :, 3:].norm(dim=-1)
        valid &= (torch.minimum(d0, d1) + ur < torch.pi - 1e-4).all(-1)
        bound = (up.cumsum(-1) + extent[:, None] * ur.cumsum(-1)).amax(-1)
        return torch.where(valid, bound, torch.full_like(bound, float('inf')))


def sample_history_state(history, command_stats, seed, noise_std=.5):
    """Call the production A2A source; isolated RNG, reproducible per sample.

    history/target are EEF10; the extra ten-channel gripper draw is upstream's.
    Seed reproducibility is within the same device/backend, as in PyTorch.
    """
    from openwam.model.action_flow.sources import CommandRangeHistorySource
    source = CommandRangeHistorySource(noise_var=noise_std**2, history_weight=1., noise_dims=[9])
    source.configure(command_stats)
    devices = [history.device.index] if history.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        if history.is_cuda:
            with torch.cuda.device(history.device):
                torch.cuda.manual_seed(int(seed))
        return source.sample_state(history, history)
