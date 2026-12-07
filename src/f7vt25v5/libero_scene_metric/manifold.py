"""RFMP product geometry. State=(normalized xyz, R row-major, gripper).

Tangent=(xyz velocity, BODY angular velocity, gripper velocity). Its squared
norm is sum/(7H), exactly the all-valid-row OpenWAM RFMP loss normalization.
No interpolation or optimizer update takes a linear combination of matrices.
"""
import importlib.util
from pathlib import Path

import torch

# Load the exact upstream SO(3) primitives without importing model registries.
_path = Path(__file__).resolve().parents[3] / 'third_party/OpenWAM/openwam/model/action_flow/so3.py'
_spec = importlib.util.spec_from_file_location('_l5_upstream_so3', _path)
so3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(so3)


def pack(p, r, g):
    return torch.cat((p, r.flatten(-2), g), -1)


def unpack(x):
    return x[..., :3], x[..., 3:12].reshape(*x.shape[:-1], 3, 3), x[..., 12:13]


def from_eef10(x):
    return pack(x[..., :3].double(), so3.rot6d_to_matrix(x[..., 3:9].double()), x[..., 9:10].double())


def to_eef10(x):
    p, r, g = unpack(x)
    return torch.cat((p, so3.matrix_to_rot6d(r), g), -1)


def right_jacobian(w):
    theta2 = w.square().sum(-1, keepdim=True)
    theta = theta2.clamp_min(1e-16).sqrt()
    small = theta2 < 1e-8
    a = torch.where(small, .5-theta2/24+theta2.square()/720, (1-theta.cos())/theta2.clamp_min(1e-16))
    b = torch.where(small, 1/6-theta2/120+theta2.square()/5040, (theta-theta.sin())/theta.pow(3))
    h = so3.hat(w)
    return torch.eye(3, device=w.device, dtype=w.dtype) - a[..., None]*h + b[..., None]*(h@h)


class Euclidean:
    """The toy's unnormalized Euclidean metric, for independent regression."""
    @staticmethod
    def log(x, y): return y-x
    @staticmethod
    def exp(x, v): return x+v
    @staticmethod
    def transport(v, step): return v
    @staticmethod
    def norm2(v): return v.square().sum((-2, -1))
    @staticmethod
    def divisor(x): return 1
    @staticmethod
    def hermite(x, y, v0, v1, u, dt):
        delta = y-x
        a = dt*(v0+v1)-2*delta
        b = 3*delta-dt*(2*v0+v1)
        return x+u*(dt*v0+u*(b+u*a)), v0+u*(2*b+3*u*a)/dt


class Product:
    @staticmethod
    def log(x, y):
        p, r, g = unpack(x); q, s, h = unpack(y)
        return torch.cat((q-p, so3.log(r.transpose(-1,-2)@s), h-g), -1)

    @staticmethod
    def exp(x, v):
        p, r, g = unpack(x)
        return pack(p+v[..., :3], r@so3.exp(v[..., 3:6]), g+v[..., 6:7])

    @staticmethod
    def transport(v, step):
        # Levi-Civita parallel transport for the bi-invariant SO(3) factor,
        # expressed in the destination body frame along Exp_x(step).
        w = (so3.exp(-.5*step[..., 3:6])@v[..., 3:6, None]).squeeze(-1)
        return torch.cat((v[..., :3], w, v[..., 6:7]), -1)

    @staticmethod
    def norm2(v): return v.square().sum((-2, -1))/(7*v.shape[-2])
    @staticmethod
    def divisor(x): return 7*x.shape[-2]

    @staticmethod
    def hermite(x, y, v0, v1, u, dt):
        p, r, g = unpack(x); q, s, h = unpack(y)
        delta = so3.log(r.transpose(-1,-2)@s)
        end = torch.linalg.solve(right_jacobian(delta), v1[..., 3:6, None]).squeeze(-1)
        w, dw = Euclidean.hermite(torch.zeros_like(delta), delta, v0[..., 3:6], end, u, dt)
        omega = (right_jacobian(w)@dw[..., None]).squeeze(-1)
        pp, vp = Euclidean.hermite(p,q,v0[..., :3],v1[..., :3],u,dt)
        gg, vg = Euclidean.hermite(g,h,v0[..., 6:7],v1[..., 6:7],u,dt)
        return pack(pp, r@so3.exp(w), gg), torch.cat((vp,omega,vg),-1)


def interpolate(space, x, y, t):
    return space.exp(x, t*space.log(x,y))
