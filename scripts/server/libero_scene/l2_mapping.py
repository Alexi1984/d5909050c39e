"""L2 affine maps in physical xyz/world-rotvec increment coordinates."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCALE = np.array([.05] * 3 + [.5] * 3)
NAMES = ("M0", "M1", "M2", "M3", "M4")
HORIZON = 8


def load_stats(path):
    # The supplied training artifact was serialized by NumPy 2, whereas the
    # frozen LIBERO client has NumPy 1. Only remap NumPy's renamed core package
    # when reading this trusted local artifact; do not alter either environment.
    class CompatibleUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("numpy._core"):
                module = module.replace("numpy._core", "numpy.core", 1)
            return super().find_class(module, name)
    with Path(path).open("rb") as handle:
        version = np.lib.format.read_magic(handle)
        assert version in ((1, 0), (2, 0)), version
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = reader(handle)
        assert shape == () and dtype.hasobject
        return CompatibleUnpickler(handle).load().item()


def increments(pos, rot):
    return np.c_[np.diff(pos, axis=0),
                 Rotation.from_matrix(rot[1:] @ rot[:-1].transpose(0, 2, 1)).as_rotvec()]


def history(delta, t):
    # Eight restored poses t-7..t; first difference repeats the second row.
    ids = np.maximum(np.arange(t - 7, t + 1), 0)
    out = np.zeros((8, 6))
    active = ids[1:] > ids[:-1]
    out[1:][active] = delta[ids[:-1][active]]
    out[0] = out[1]
    return out


def command_blocks(u, starts):
    return u[np.minimum(np.asarray(starts)[:, None] + np.arange(8), len(u) - 1)]


def previous_delta(delta, starts):
    starts = np.asarray(starts)
    return np.where((starts > 0)[:, None], delta[np.maximum(starts - 1, 0)], 0.)


def response_design(u, previous):
    """Shared H[lag], horizon-specific B[k], c[k]; no future measured values."""
    x = np.zeros((len(u), 8, 56))
    for k in range(8):
        for lag in range(k + 1):
            x[:, k, 3 * lag:3 * lag + 3] = u[:, k - lag]
        x[:, k, 24 + 3 * k:27 + 3 * k] = previous
        x[:, k, 48 + k] = 1
    return x


class A2AScale:
    def __init__(self, path):
        self.path = str(path)
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.raw = load_stats(path)
        md, c, act = (self.raw[key] for key in ("measured_delta", "command_rotvec", "eef"))
        assert md["rot_frame"] == "world"
        assert md["pos_scale"] == .05 and md["rot_scale"] == .5
        self.md_low = np.asarray(md["min"], dtype=float)
        self.md_span = np.asarray(md["max"], dtype=float) - self.md_low
        self.act_low = np.r_[act["min"][:3], c["min"]].astype(float)
        self.act_span = np.r_[act["max"][:3], c["max"]].astype(float) - self.act_low
        assert self.md_low.shape == (6,) and np.all(self.md_span > 1e-6)
        assert np.all(self.act_span > 1e-6)

    def decode_normalized(self, z):
        return (self.md_low + .5 * (np.asarray(z) + 1) * self.md_span) * SCALE

    def action(self, u):
        # Affine continuation, WITHOUT clipping to training min/max. Native
        # command rotvec is u_rot/.5, not the physical nominal rotation u_rot.
        a = np.asarray(u) / SCALE
        z = 2 * (a - self.act_low) / self.act_span - 1
        return self.decode_normalized(z)

    def history_center(self, past):
        # Match upstream float32 min-max and clipping, then decode the aligned
        # network coordinates. Exp/Log is identity here (norm(h) < pi).
        md = np.asarray(past / SCALE, dtype=np.float32)
        low = np.asarray(self.raw["measured_delta"]["min"], dtype=np.float32)
        span = np.asarray(self.raw["measured_delta"]["max"], dtype=np.float32) - low
        z = np.clip(2 * (md - low) / span - 1, -1, 1)
        return self.decode_normalized(z), z

    def noisy_history(self, past, pair_id):
        center, z = self.history_center(past)
        seed = int.from_bytes(hashlib.sha256(pair_id.encode()).digest()[:16], "little")
        rng = np.random.Generator(np.random.PCG64(seed))
        eps = rng.standard_normal((8, 8, 10))
        rng.standard_normal((8, 8, 10))  # upstream's separate gripper-noise draw
        perturb = .25 * self.md_span * SCALE * eps[..., :6]
        # r0=h+.5*s*eps; physical decoder cancels s=command_span/2.
        r0 = self.act_low[3:] + .5 * (z[:, 3:] + 1) * self.act_span[3:]
        r0 = r0 + .25 * self.act_span[3:] * eps[..., 3:6]
        max_angle = float(np.linalg.norm(r0, axis=-1).max())
        assert max_angle < np.pi, "Exp/Log wrapping invalidates the affine equivalent"
        return center[None] + perturb, perturb, max_angle

    def metadata(self):
        return {"path": self.path, "sha256": self.sha256, "raw_statistics": self.raw,
                "action_coordinate_low": self.act_low, "action_coordinate_span": self.act_span,
                "physical_noise_std_xyz_m_rotvec_rad": .25 * self.md_span * SCALE,
                "formula": "D*(md_min + (a-act_min)*(md_max-md_min)/(act_max-act_min)); a=u/D; D=[.05,.05,.05,.5,.5,.5]",
                "rotation": "a_rot is Log(GS(native action rot6d)), equal to recorded action[3:6] in its principal chart; normalize by command_rotvec min/max, denormalize by measured_delta rotation min/max, then multiply .5 rad. Do NOT multiply a_rot by .5 before command normalization.",
                "affine_extension": "No action min/max clipping: global affine continuation required by L2. History normalization retains upstream clipping. Report out-of-range commands and history clipping separately.",
                "external_stats_scope": "Frozen supplied A2A statistics were computed before its train/validation split; M4 is not refitted on the L2 split and is not independent of that prior corpus."}


def fit_models(episodes):
    u = np.concatenate([e["u"][:len(e["delta"])] for e in episodes])
    y = np.concatenate([e["delta"] for e in episodes])
    gain = np.array([np.sum(u[:, s] * y[:, s]) / np.sum(u[:, s] ** 2)
                     for s in (slice(0, 3), slice(3, 6))])
    m2 = np.stack([np.linalg.lstsq(np.c_[u[:, i], np.ones(len(u))], y[:, i], rcond=None)[0]
                   for i in range(6)])
    weights, diagnostics = [], []
    for offset in (0, 3):
        xs, ys = [], []
        for e in episodes:
            n = len(e["delta"])
            starts = np.arange(n)
            ub = command_blocks(e["u"], starts)[..., offset:offset + 3]
            prev = previous_delta(e["delta"], starts)[:, offset:offset + 3]
            valid = starts[:, None] + np.arange(8) < n
            xs.append(response_design(ub, prev)[valid])
            ys.append(e["delta"][np.minimum(starts[:, None] + np.arange(8), n - 1), offset:offset + 3][valid])
        x, target = np.concatenate(xs), np.concatenate(ys)
        scale = np.sqrt(np.mean(x * x, axis=0))
        assert np.all(scale > 0)
        coef, residuals, rank, singular = np.linalg.lstsq(x / scale, target, rcond=None)
        weights.append(coef / scale[:, None])
        diagnostics.append({"rows": len(x), "rank": int(rank), "columns": x.shape[1],
                            "singular_min_max": [singular[-1], singular[0]], "residual_sum_squares": residuals})
    return {"M1_gain_position_rotation": gain, "M2_gain_bias": m2,
            "M3_weights": np.asarray(weights), "M3_fit": diagnostics,
            "M3_definition": "Two independent 3x3 blocks (xyz, world rotvec); shared causal FIR H[0..7], separate B[k] and c[k]. All valid (t,k) targets, including partial final blocks, in fit demos. Previous increment at t=0 is zero. No actual delta at t or later used as a predictor."}


def predict(name, u, previous, models, a2a):
    if name == "M0":
        return np.array(u, copy=True)
    if name == "M1":
        return u * np.repeat(models["M1_gain_position_rotation"], 3)
    if name == "M2":
        p = np.asarray(models["M2_gain_bias"])
        return u * p[:, 0] + p[:, 1]
    if name == "M4":
        return a2a.action(u)
    assert name == "M3"
    return np.concatenate([response_design(u[..., off:off + 3], previous[..., off:off + 3]) @
                           np.asarray(models["M3_weights"])[i] for i, off in enumerate((0, 3))], axis=-1)


def integrate_batch(blocks, position, rotation):
    p = np.asarray(position)[..., None, :] + blocks[..., :3].cumsum(axis=-2)
    dr = Rotation.from_rotvec(blocks[..., 3:].reshape(-1, 3)).as_matrix().reshape(*blocks.shape[:-1], 3, 3)
    r = np.broadcast_to(rotation, (*blocks.shape[:-2], 3, 3)).copy()
    rs = []
    for k in range(8):
        r = dr[..., k, :, :] @ r
        rs.append(r)
    return p, np.stack(rs, axis=-3)


def pose_error(p, r, reference_p, reference_r):
    pe = np.linalg.norm(p - reference_p, axis=-1)
    re = Rotation.from_matrix((r @ np.swapaxes(reference_r, -1, -2)).reshape(-1, 3, 3)).magnitude()
    return pe, re.reshape(pe.shape)
