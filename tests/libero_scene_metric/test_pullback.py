import unittest

import numpy as np
import torch

from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.geometry import SphereScene
from f7vt25v5.libero_scene_metric.manifold import Product, pack
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping
from f7vt25v5.libero_scene_metric.metric import SceneMetric
from test_fast import ELL, BETA, problem
from test_native import bent_points, options, setup


def plane_problem(height=.016):
    eye = torch.eye(3, dtype=torch.double)
    zeros = torch.zeros(1, 1, 3, dtype=torch.double)
    scene = SphereScene(zeros, eye[None, None], torch.ones_like(zeros), torch.zeros(1, 1, dtype=torch.long),
                        zeros, torch.full((1, 1), .001, dtype=torch.double), torch.ones(1, 1, 1, dtype=torch.bool),
                        torch.zeros(1, 1, dtype=torch.long), 1)
    one = torch.ones(6, dtype=torch.double)
    mapping = HistoryMapping(torch.tensor([[0., 0., height]], dtype=torch.double), eye[None],
                             -one, 2*one, -one[:3], 2*one[:3])
    p = torch.zeros(1, 8, 3, dtype=torch.double)
    p[..., 2] = -.02                  # descend 1 mm per step; the end subpose is the closest
    state = pack(p, eye.expand(1, 8, 3, 3), torch.zeros_like(p[..., :1]))
    return SceneMetric(mapping, scene, ELL, BETA, form='pullback'), state


class Pullback(unittest.TestCase):
    def test_tangent_normal_gripper_and_support(self):
        metric, x = plane_problem()
        speed = torch.zeros(1, 8, 7, dtype=torch.double)
        for axis in (0, 6):
            speed.zero_()
            speed[0, 0, axis] = 1.
            torch.testing.assert_close(metric.quadratic(x, speed), Product.norm2(speed))
        speed.zero_()
        speed[0, 0, 2] = 1.          # first translation moves all eight closest poses by 0.05 m
        gaps = .015 - .001 * torch.arange(1, 9, dtype=torch.double)
        expected = (1 + BETA * ((1 - gaps / ELL) * (.05 / ELL)).square().sum()) / 56
        for v in (speed, -speed):
            torch.testing.assert_close(metric.quadratic(x, v)[0], expected)
        far, x_far = plane_problem(.1)
        torch.testing.assert_close(far.quadratic(x_far, speed), Product.norm2(speed))

    def test_graph_energy_integrates_the_analytic_plane_tensor(self):
        metric, x = plane_problem()
        v = torch.zeros(1, 8, 7, dtype=torch.double)
        v[0, 0, 2] = -.01
        times = torch.tensor([0., .5, 1.], dtype=x.dtype)
        path = Product.exp(x[:, None], times[:, None, None] * v[:, None])
        values = metric.quadratic(path, v[:, None].expand(-1, 3, -1, -1))
        exact = (values[:, 0] + 4*values[:, 1] + values[:, 2]) / 12
        torch.testing.assert_close(metric.energy(path), exact, rtol=1e-10, atol=1e-12)

    def test_native_energy_and_body_gradient_against_dense_autograd(self):
        torch.manual_seed(42)
        original, a, b = problem(seed=9, b=2)
        # The production ABI stores voxel samples in float32. Give dense autograd
        # those exact samples while keeping interpolation and differentiation in double.
        for asset in original.scene.assets.values():
            if 'values' in asset:
                asset['values'] = asset['values'].float().double()
        metric = SceneMetric(original.mapping, original.scene, ELL, BETA, form='pullback')
        _, _, solver, geometry, mapping = setup(original)
        opt = options(7, form='pullback')
        points = bent_points(a, b, opt.knots)
        v = torch.zeros(2, opt.knots - 2, 8, 7, dtype=torch.double, requires_grad=True)
        moved = torch.cat((points[:, :1], Product.exp(points[:, 1:-1], v), points[:, -1:]), dim=1)
        reference = 56 * metric.energy(moved)
        gradient, = torch.autograd.grad(reference.sum(), v)
        for i, path in enumerate(points):
            value, actual, bars, _ = native.energy(solver, geometry, i, mapping, opt, path.numpy())
            np.testing.assert_allclose(value, reference[i].item(), rtol=1e-7)
            np.testing.assert_allclose(actual, gradient[i].numpy(), rtol=1e-5, atol=5e-7)
            np.testing.assert_array_equal(bars, np.ones(opt.knots - 1))
            direction = torch.randn_like(v[i])
            results = []
            for eps in (-1e-6, 1e-6):
                perturbed = path.clone()
                perturbed[1:-1] = Product.exp(path[1:-1], eps * direction)
                results.append(native.energy(solver, geometry, i, mapping, opt, perturbed.numpy())[0])
            np.testing.assert_allclose((results[1] - results[0]) / 2e-6,
                                       (actual * direction.numpy()).sum(), rtol=2e-4, atol=1e-5)

    def test_solver_endpoints_and_gripper_separation(self):
        original, a, b = problem(seed=3, b=1)
        _, _, solver, geometry, mapping = setup(original)
        opt = options(9, form='pullback', max_iterations=20)
        left, right = a.numpy().copy(), b.numpy().copy()
        path, info = native.solve_arm(solver, geometry, 0, mapping, opt, left, right)
        self.assertTrue(info['affected'][0])
        self.assertLess(info['energy'][0], info['straight_energy'][0])
        self.assertEqual(info['unverified'][0], 0)
        np.testing.assert_allclose(path[:, 0, :, :12], left[..., :12], atol=1e-12)
        np.testing.assert_allclose(path[:, -1, :, :12], right[..., :12], atol=1e-12)
        self.assertFalse(path[..., 12].any())
        left[..., 12], right[..., 12] = 0., 0.
        other, _ = native.solve_arm(solver, geometry, 0, mapping, opt, left, right)
        np.testing.assert_array_equal(path, other)
