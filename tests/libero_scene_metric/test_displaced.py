"""displaced_training_path against NetworkPath, finite differences and RFMP's own path."""
import unittest

import torch

from f7vt25v5.libero_scene_metric.manifold import Product, pack, so3, to_eef10, unpack
from f7vt25v5.libero_scene_metric.paths import (DiscretePath, NetworkPath, arc_velocity, displaced_training_path, reparameterize)
from openwam.model.action_flow import rfmp


def state(b=3, h=8):
    p = torch.randn(b, h, 3, dtype=torch.double) * .2
    r = so3.exp(torch.randn(b, h, 3, dtype=torch.double) * .3)
    return pack(p, r, torch.randn(b, h, 1, dtype=torch.double))


def bent_path(x, y, scale=.1, knots=17):
    t = torch.linspace(0, 1, knots, dtype=torch.double)
    points = Product.exp(x[:, None], t[None, :, None, None] * Product.log(x, y)[:, None])
    bend = torch.randn(len(x), knots, 8, 7, dtype=torch.double) * scale * torch.sin(torch.pi * t)[None, :, None, None]
    points = Product.exp(points, bend)
    points[:, 0], points[:, -1] = x, y
    return reparameterize(points, Product())


def problem(dtype=torch.double, bend=.1):
    x, y = state(), state()
    points, velocities, total = bent_path(x, y, bend)
    p, r, g = unpack(x)
    start = (p.to(dtype), r, g.to(dtype))
    return points, velocities, total, start, to_eef10(state()).to(dtype)


class Displaced(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(411)

    def test_arm_labels_preserve_the_rfmp_gripper_at_every_sampled_time(self):
        points, _, _, start, target = problem(torch.float32)
        points[..., 12] = 0.
        points, _, _ = reparameterize(points, Product())
        active = torch.tensor([True, False, True])
        for time in (0., .25, .5, .75, 1.):
            t = torch.full((3,), time)
            observed = displaced_training_path(start, target, t, points, active)
            reference = rfmp.training_path_from_state(start, target, t)
            self.assertTrue(torch.equal(observed[0][..., 9], reference[0][..., 9]))
            self.assertTrue(torch.equal(observed[4], reference[4]))

    def test_velocity_matches_reparameterize(self):
        points, velocities, total, _, _ = problem()
        again, length = arc_velocity(points)
        torch.testing.assert_close(again, velocities * (length / total)[:, None, None, None], atol=1e-10, rtol=1e-10)
        self.assertTrue((length <= total * (1 + 1e-9)).all())                                 # chords of the resampled knots

    def test_inactive_rows_are_rfmp_bitwise(self):
        for dtype in (torch.float32, torch.double):
            points, _, _, start, target = problem(dtype)
            t = torch.tensor([.15, .4, .83], dtype=dtype)
            expected = rfmp.training_path_from_state(start, target, t)
            for active in (torch.zeros(3, dtype=torch.bool), torch.tensor([False, True, False])):
                actual = displaced_training_path(start, target, t, points, active)
                for i in range(3):
                    if not active[i]:
                        for a, e in zip(actual, expected):
                            self.assertTrue(torch.equal(a[i], e[i]))

    def test_matches_network_path(self):
        points, velocities, _, start, target = problem(torch.float32)
        path = NetworkPath(DiscretePath(points, arc_velocity(points)[0]), start, target, torch.zeros(3, dtype=torch.bool))
        t = torch.tensor([.17, .43, .81])
        xt, rt, up, xi, ug = displaced_training_path(start, target, t, points, torch.ones(3, dtype=torch.bool))
        x, v = path.sample(torch.arange(3), t)
        torch.testing.assert_close(xt, x, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(torch.cat((up.double(), xi, ug.double()), -1), v, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(so3.rot6d_to_matrix(xt[..., 3:9].double()), rt, atol=2e-6, rtol=2e-6)

    def test_finite_difference(self):
        points, _, _, start, target = problem()
        active, t, eps = torch.ones(3, dtype=torch.bool), torch.tensor([.23, .51, .87], dtype=torch.double), 1e-6
        lo, hi = (displaced_training_path(start, target, t + e, points, active) for e in (-eps, eps))
        xt, rt, up, xi, ug = displaced_training_path(start, target, t, points, active)
        torch.testing.assert_close((hi[0][..., :3] - lo[0][..., :3]) / (2 * eps), up, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close((hi[0][..., 9:10] - lo[0][..., 9:10]) / (2 * eps), ug, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(so3.log(lo[1].transpose(-1, -2) @ hi[1]) / (2 * eps), xi, atol=5e-6, rtol=5e-6)

    def test_endpoints(self):
        points, _, _, start, target = problem(torch.float32)
        active = torch.ones(3, dtype=torch.bool)
        x0 = displaced_training_path(start, target, torch.zeros(3), points, active)[0]
        x1 = displaced_training_path(start, target, torch.ones(3), points, active)[0]
        torch.testing.assert_close(x0, rfmp.pack(*start), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(x1, target, atol=2e-6, rtol=2e-6)

    def test_straight_label_is_the_line(self):
        points, _, _, start, target = problem(torch.float32)
        z0, z1 = points[:, 0], points[:, -1]
        s = torch.linspace(0, 1, 17, dtype=torch.double)
        line = Product.exp(z0[:, None], s[None, :, None, None] * Product.log(z0, z1)[:, None])
        line, _, _ = reparameterize(line, Product())
        t = torch.tensor([.1, .5, .9])
        a = displaced_training_path(start, target, t, line, torch.ones(3, dtype=torch.bool))
        e = rfmp.training_path_from_state(start, target, t)
        for x, y in zip(a, e):
            torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)

    def test_flow_loss_uses_the_displaced_values(self):
        points, _, _, start, target = problem(torch.float32)
        t = torch.tensor([.17, .43, .81])
        xt, rt, up, xi, ug = displaced_training_path(start, target, t, points, torch.ones(3, dtype=torch.bool))
        rotation_rate = so3.matrix_to_rot6d(rt @ so3.hat(xi))                                 # the six columns of dR/dt
        velocity = torch.cat((up, rotation_rate.to(up.dtype), ug), -1)
        loss = rfmp.flow_loss(velocity, rt, up, xi, ug, torch.ones(3, 8, 10, dtype=torch.bool))
        self.assertLess(float(loss), 1e-10)


if __name__ == '__main__':
    unittest.main()
