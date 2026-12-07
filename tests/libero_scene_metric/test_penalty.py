"""penalty.py against SceneMetric.penalty on the synthetic scenes of test_fast.py."""
import unittest

import torch

from f7vt25v5.libero_scene_metric.fast import Atlas, Rows
from f7vt25v5.libero_scene_metric.manifold import from_eef10, pack, so3, to_eef10, unpack
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping
from f7vt25v5.libero_scene_metric.penalty import block_penalty, displaced_future
from l2_calibrate import DEFAULT_STATS
from l2_mapping import A2AScale
from test_fast import ELL, problem


def rows_of(metric):
    return Rows.from_scene(metric.scene, Atlas(metric.scene.assets, 'cpu', torch.float32))


class Penalty(unittest.TestCase):
    def test_value_and_gradient_match_the_reference(self):
        for seed in range(3):
            metric, x, _ = problem(seed)
            x = x.clone().requires_grad_(True)
            reference = metric.penalty(x)
            g_ref = torch.autograd.grad(reference.sum(), x)[0]
            actual = block_penalty(rows_of(metric), metric.mapping, x, ELL)
            g = torch.autograd.grad(actual.sum(), x)[0]
            torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(g, g_ref, atol=2e-4, rtol=2e-3)
            self.assertGreater(float(reference.max()), 0)                              # the test scene really interacts

    def test_far_blocks_cost_nothing(self):
        metric, x, _ = problem(1)
        # Shift the physical starting pose so the entire swept block clears the scene.
        metric.mapping.position = metric.mapping.position + x.new_tensor([0., 0., 1.])
        self.assertTrue((metric.distances(x[:, None]) > ELL).all())
        self.assertTrue(torch.equal(block_penalty(rows_of(metric), metric.mapping, x, ELL), x.new_zeros(len(x))))

    def test_moving_away_includes_the_start(self):
        metric, x, _ = problem(1)
        x[..., :3] += 100.
        distances = metric.distances(x[:, None])
        self.assertTrue((distances[:, :, 1:] > ELL).all())
        reference = metric.penalty(x)
        self.assertTrue((reference > 0).all())
        actual = block_penalty(rows_of(metric), metric.mapping, x, ELL)
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)

    def test_from_stats_is_from_scale(self):
        scale = A2AScale(DEFAULT_STATS)
        position, rotation = torch.zeros(2, 3, dtype=torch.double), torch.eye(3, dtype=torch.double).repeat(2, 1, 1)
        a = HistoryMapping.from_scale(scale, position, rotation)
        b = HistoryMapping.from_stats(position, rotation, scale.raw['measured_delta'], scale.raw['command_rotvec'])
        for name in ('md_low', 'md_span', 'command_low', 'command_span'):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)))

    def test_displaced_future(self):
        torch.manual_seed(3)
        def block():
            return to_eef10(pack(torch.randn(4, 8, 3, dtype=torch.double) * .3, so3.exp(torch.randn(4, 8, 3, dtype=torch.double) * .4),
                                 torch.randn(4, 8, 1, dtype=torch.double)))
        z1, target, predicted = block(), block(), block()
        torch.testing.assert_close(displaced_future(z1, target, target), from_eef10(z1), atol=1e-12, rtol=0)
        z = displaced_future(z1, target, predicted)
        pz, rz, gz = unpack(z)
        p1, r1, _ = unpack(from_eef10(z1))
        px, rx, gx = unpack(from_eef10(target))
        ph, rh, gh = unpack(from_eef10(predicted))
        torch.testing.assert_close(pz, p1 + ph - px)
        torch.testing.assert_close(r1.transpose(-1, -2) @ rz, rx.transpose(-1, -2) @ rh)
        torch.testing.assert_close(gz, unpack(from_eef10(z1))[2] + gh - gx)

    def test_gradient_reaches_the_prediction(self):
        metric, x, _ = problem(2)
        rows, target = rows_of(metric), to_eef10(x)
        predicted = to_eef10(x).clone().requires_grad_(True)
        f = lambda v: block_penalty(rows, metric.mapping, displaced_future(target, target, v), ELL).sum()
        g = torch.autograd.grad(f(predicted), predicted)[0]
        self.assertGreater(float(g.abs().max()), 0)
        torch.manual_seed(5)
        direction = torch.randn_like(predicted)
        eps = 1e-3                                                                         # float32 queries: steps must stay well above 1e-7 m
        finite = float((f(predicted.detach() + eps * direction) - f(predicted.detach() - eps * direction)) / (2 * eps))
        self.assertAlmostEqual(finite, float((g * direction).sum()), delta=max(.1 * abs(finite), 1e-3))


if __name__ == '__main__':
    unittest.main()
