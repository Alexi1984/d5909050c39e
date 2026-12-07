import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from f7vt25v5.toy_scene_metric.geometry import Scene, trajectory_clearance
from f7vt25v5.toy_scene_metric.metric import SceneMetric, barrier
from f7vt25v5.toy_scene_metric.paths import DiscretePath, LinearPath, SelectivePath
from f7vt25v5.toy_scene_metric.solver import initial_guesses, interpolated_minimum, optimize, reparameterize, solve


def metric(**kwargs):
    return SceneMetric([[0.1, 0.5]], [[[0.5, 0.5, 0.1]]], [[True]],
                       robot_radius=0.02, action_scale=0.1, **kwargs)


class DistanceMetricTests(unittest.TestCase):
    def test_swept_distance_matches_independent_numpy_including_zero_segments(self):
        rng = np.random.default_rng(3)
        x = torch.tensor(rng.normal(0, 1, (1, 20, 8, 2)))
        x[:, :, 3] = 0
        m = metric()
        actual = m.distances(x).amin((2, 3)).numpy()[0]
        scene = Scene([0.1, 0.5], [0.9, 0.5], [[0.5, 0.5, 0.1]], 0.02)
        expected = [trajectory_clearance(scene, scene.start, row * 0.1, include_walls=False) for row in x[0].numpy()]
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_distance_gradient_finite_difference_and_autograd(self):
        x = torch.tensor([[[[0.7, 0.3], [1.2, -0.1], [0.4, 0.9], [1.0, 0.1]]]], dtype=torch.float64,
                         requires_grad=True)
        m = metric()
        analytic = m.distance_gradients(x)
        for segment in range(4):
            automatic = torch.autograd.grad(m.distances(x)[0, 0, segment, 0], x, retain_graph=True)[0]
            torch.testing.assert_close(analytic[0, 0, segment, 0], automatic[0, 0], atol=1e-10, rtol=1e-10)
            numerical = torch.zeros_like(x)
            for coordinate in range(8):
                plus, minus = x.detach().clone(), x.detach().clone()
                plus.flatten()[coordinate] += 1e-6
                minus.flatten()[coordinate] -= 1e-6
                numerical.flatten()[coordinate] = (m.distances(plus)[0, 0, segment, 0] - m.distances(minus)[0, 0, segment, 0]) / 2e-6
            torch.testing.assert_close(automatic, numerical, atol=1e-9, rtol=1e-7)
        torch.testing.assert_close(m.distance_gradients(x, True), analytic / m.ell)

    def test_barrier_values_and_hard_divergence(self):
        d = torch.tensor([0.1, 0.05, 0.025, 0., -0.025], dtype=torch.float64)
        torch.testing.assert_close(barrier(d, 0.05, "soft"), torch.tensor([0., 0., 0.25, 1., 2.25], dtype=d.dtype))
        hard = barrier(d, 0.05, "hard")
        torch.testing.assert_close(hard[:3], torch.tensor([0., 0., 1.], dtype=d.dtype))
        self.assertTrue(torch.isinf(hard[3:]).all())
        tiny = torch.tensor([1e-5, 1e-6], dtype=d.dtype)
        ratio = barrier(tiny, 0.05, "hard") * tiny.square()
        np.testing.assert_allclose(ratio, 0.05 ** 2, rtol=0.001)

    def test_two_forms_equal_explicit_matrix_quadratic_and_psd(self):
        x = torch.tensor([[[[3.0, 1.5], [1., 0.2]]]], dtype=torch.float64)
        v = torch.tensor([[[[0.2, 0.4], [-0.3, 0.8]]]], dtype=torch.float64)
        for form in ("conformal", "directional"):
            for kind in ("soft", "hard"):
                m = metric(ell=0.2, beta=3, form=form, kind=kind)
                weight = barrier(m.distances(x), m.ell, kind).flatten()
                jac = m.distance_gradients(x, True).reshape(-1, 4)
                matrix = torch.eye(4, dtype=x.dtype)
                if form == "conformal":
                    matrix *= 1 + m.beta * weight.sum()
                else:
                    matrix += m.beta * (jac.T * weight) @ jac
                expected = v.flatten() @ matrix @ v.flatten()
                torch.testing.assert_close(m.quadratic(x, v).squeeze(), expected)
                self.assertGreaterEqual(float(torch.linalg.eigvalsh(matrix).min()), 1 - 1e-10)

    def test_directional_energy_gradient_includes_distance_gradient_derivative(self):
        x = torch.tensor([[[[1.0, 1.2]], [[2., 1.8]], [[4., 2.0]]]], dtype=torch.float64, requires_grad=True)
        m = metric(ell=0.25, form="directional")
        gradient = torch.autograd.grad(m.energy(x).sum(), x)[0]
        for index in range(x.numel()):
            a, b = x.detach().clone(), x.detach().clone()
            a.flatten()[index] += 1e-6
            b.flatten()[index] -= 1e-6
            difference = (m.energy(a) - m.energy(b)) / 2e-6
            self.assertAlmostEqual(gradient.flatten()[index].item(), difference.item(), delta=1e-5)

    def test_exact_skip_has_euclidean_global_energy_lower_bound(self):
        m = metric()
        a0 = torch.zeros(1, 8, 2, dtype=torch.float64)
        a1 = a0.clone()
        a1[:, :, 1] = 0.1
        skip, _, lower_bound = m.straight_skip(a0, a1)
        self.assertTrue(skip.item())
        self.assertGreater(lower_bound.item(), m.ell)
        times = torch.linspace(0, 1, 17, dtype=torch.float64)
        straight = a0[:, None] + times[None, :, None, None] * (a1 - a0)[:, None]
        base = 0.5 * (a1 - a0).square().sum()
        torch.testing.assert_close(m.energy(straight).squeeze(), base)
        generator = torch.Generator().manual_seed(6)
        for _ in range(6):
            other = straight.clone()
            other[:, 1:-1] += 0.5 * torch.randn(other[:, 1:-1].shape, generator=generator, dtype=torch.float64)
            self.assertGreaterEqual(m.energy(other).item(), base.item())

    def test_straight_collision_not_skipped_and_radius_shrink_applied(self):
        m = metric()
        a0, a1 = torch.zeros(1, 8, 2, dtype=torch.float64), torch.zeros(1, 8, 2, dtype=torch.float64)
        a0[:, 0], a1[:, 0] = torch.tensor([8., 4.]), torch.tensor([8., -4.])
        skip, minimum, _ = m.straight_skip(a0, a1)
        self.assertFalse(skip.item())
        self.assertLess(minimum.item(), 0)
        shrunk = metric(shrink=0.004)
        torch.testing.assert_close(shrunk.distances(a0[:, None]) - m.distances(a0[:, None]),
                                   torch.full((1, 1, 8, 1), 0.004, dtype=torch.float64))

    def test_absent_circles_and_walls_do_not_enter_metric(self):
        m = SceneMetric([[0., 0.]], [[[0., 0., 0.]]], [[False]], kind="hard")
        x = torch.ones(1, 2, 8, 2, dtype=torch.float64) * -100
        v = torch.ones_like(x)
        self.assertTrue(torch.isinf(m.distances(x)).all())
        torch.testing.assert_close(m.quadratic(x, v), v.square().sum((-2, -1)))


class PathSolverTests(unittest.TestCase):
    def test_independent_batch_line_search_matches_single_sample_solves(self):
        a0 = torch.zeros(3, 8, 2, dtype=torch.float64)
        a1 = a0.clone()
        a0[:, 0, 0], a1[:, 0, 0] = 8., 8.
        a0[:, 0, 1], a1[:, 0, 1] = torch.tensor([3.5, 4., 4.5]), torch.tensor([-3.5, -4., -4.5])
        for kind in ("soft", "hard"):
            m = metric(kind=kind, form="directional", beta=10, shrink=0.004).select([0, 0, 0])
            initial = initial_guesses(m, a0, a1, 17)[:, 1]
            points, info = optimize(m, initial, max_iterations=12)
            for i in range(3):
                single, status = optimize(m.select([i]), initial[i:i + 1], max_iterations=12)
                torch.testing.assert_close(points[i:i + 1], single, atol=1e-9, rtol=1e-9)
                for key in info:
                    torch.testing.assert_close(info[key][i:i + 1], status[key], atol=1e-9, rtol=1e-9)

    def test_equal_arc_endpoints_node_speeds_and_finite_difference(self):
        raw = np.zeros((1, 17, 8, 2))
        s = np.linspace(0, 1, 17)
        raw[0, :, 0, 0], raw[0, :, 0, 1] = s, 0.3 * np.sin(np.pi * s)
        points, velocity, length = reparameterize(raw)
        np.testing.assert_array_equal(points[:, 0], raw[:, 0])
        np.testing.assert_array_equal(points[:, -1], raw[:, -1])
        np.testing.assert_allclose(np.linalg.norm(velocity.reshape(1, 17, -1), axis=-1),
                                   np.broadcast_to(length[:, None], (1, 17)))
        path = DiscretePath(s, points, velocity, ["sample"])
        times = torch.tensor([0.17, 0.46, 0.83])
        _, speed = path.sample([0, 0, 0], times)
        plus, _ = path.sample([0, 0, 0], times + 0.001)
        minus, _ = path.sample([0, 0, 0], times - 0.001)
        torch.testing.assert_close((plus - minus) / 0.002, speed, atol=1e-4, rtol=1e-4)
        p0, _ = path.sample([0], [0.])
        p1, _ = path.sample([0], [1.])
        self.assertTrue(torch.equal(p0, path.points[:, 0]))
        self.assertTrue(torch.equal(p1, path.points[:, -1]))

    def test_linear_reparameterization_returns_endpoint_difference(self):
        rng = np.random.default_rng(4)
        a0, a1 = rng.normal(size=(2, 8, 2)), rng.normal(size=(2, 8, 2))
        raw = a0[:, None] + np.linspace(0, 1, 17)[None, :, None, None] * (a1 - a0)[:, None]
        points, velocity, _ = reparameterize(raw)
        np.testing.assert_allclose(points, raw, atol=1e-14)
        np.testing.assert_allclose(velocity, np.broadcast_to((a1 - a0)[:, None], raw.shape), atol=1e-12)

    def test_selective_path_api_order_noisy_endpoint_validation_and_archive(self):
        rng = torch.Generator().manual_seed(9)
        a0 = torch.randn(4, 8, 2, generator=rng) * 0.03
        a1 = torch.randn(4, 8, 2, generator=rng) * 0.03
        ids = np.asarray([f"pair:{i}:noise=0" for i in range(4)])
        discrete = DiscretePath.from_linear(a0[[3, 1]], a1[[3, 1]], ids[[3, 1]], 17)
        selective = SelectivePath(a0, a1, ids, discrete)
        query, times = [3, 0, 1, 2, 3], [0., 0.2, 0.7, 1., 0.6]
        for expected, actual in zip(LinearPath(a0, a1).sample(query, times), selective.sample(query, times)):
            torch.testing.assert_close(expected, actual, atol=3e-7, rtol=1e-5)
        directory = Path(tempfile.mkdtemp(prefix="selective-", dir=Path(os.environ["AG_RUN_DIR"]) / "outputs"))
        selective.save(directory / "paths.npz")
        loaded = SelectivePath.load(directory / "paths.npz", a0, a1, ids)
        self.assertEqual(len(loaded.discrete.points), 2)
        with self.assertRaises(ValueError):
            SelectivePath.load(directory / "paths.npz", a0 + 0.1, a1, ids)
        with self.assertRaises(FileExistsError):
            selective.save(directory / "paths.npz")

    def test_multistart_hard_solver_avoids_hand_constructed_obstacle(self):
        a0 = torch.zeros(1, 8, 2, dtype=torch.float64)
        a1 = a0.clone()
        a0[:, 0], a1[:, 0] = torch.tensor([8., 4.]), torch.tensor([8., -4.])
        for form in ("conformal", "directional"):
            with self.subTest(form=form):
                m = metric(kind="hard", form=form, beta=10, ell=0.05, shrink=0.004)
                points, velocities, info = solve(m, a0, a1, max_iterations=160)
                np.testing.assert_array_equal(points[:, 0], a0)
                np.testing.assert_array_equal(points[:, -1], a1)
                self.assertGreater(info["minimum_gap"][0], 0)
                self.assertGreater(interpolated_minimum(m, points, velocities, 64).item(), 0)
                self.assertFalse(info["hard_initialization_failed"][0])
                self.assertLessEqual(info["selected_energy"][0], info["restored_energy"][0].min() + 1e-8)


if __name__ == "__main__":
    unittest.main()
