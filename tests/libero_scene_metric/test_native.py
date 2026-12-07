"""native/geodesic.cpp against the torch implementation (fast.py, grid.py, solver.py) on the synthetic scenes of test_fast.py."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.fast import Atlas, FastMetric, FlatScene, Rows, candidates, quadrature_points, solve, straight_path, unique_poses
from f7vt25v5.libero_scene_metric.grid import asset_distance
from f7vt25v5.libero_scene_metric.manifold import Product, so3
from f7vt25v5.libero_scene_metric.solver import solve as reference_solve
from test_fast import BETA, ELL, grazing, problem, stacked, straddling

LIBRARY = None


def library():
    """The library under test: AG_NATIVE_LIBRARY (an earlier build) if set, otherwise a fresh build of native/geodesic.cpp."""
    global LIBRARY
    if LIBRARY is None:
        LIBRARY = os.environ.get('AG_NATIVE_LIBRARY')
    if LIBRARY is None:
        directory = os.environ.get('AG_RUN_DIR')
        directory = str(Path(directory) / 'outputs') if directory else tempfile.mkdtemp()
        LIBRARY = str(native.build(tempfile.mkdtemp(dir=directory)))
    return LIBRARY


def setup(metric, dtype=torch.float64):
    atlas = Atlas(metric.scene.assets, 'cpu', dtype)
    rows = Rows.from_scene(metric.scene, atlas)
    return atlas, rows, native.Solver(library(), atlas), native.RowGeometry(rows), native.mapping_of(metric.mapping)


def options(knots, **more):
    return native.Options(knots=knots, ell=ELL, beta=BETA, **more)


def bent_points(a, b, knots, scale=.05):
    line = straight_path(a, b, knots)
    bend = torch.randn(len(a), knots, 8, 7, dtype=torch.double) * scale * torch.sin(torch.pi * torch.linspace(0, 1, knots, dtype=torch.double))[None, :, None, None]
    points = Product.exp(line, bend)
    points[:, 0], points[:, -1] = a, b
    return points


class Native(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1201)

    def test_leaf_distances_and_gradients_match_torch(self):
        metric, *_ = problem(1)
        grid = next(a for a in metric.scene.assets.values() if 'values' in a)
        primitives = [a for a in metric.scene.assets.values() if 'kind' in a]
        self.assertTrue(primitives)
        assets = {0: grid, **{i + 1: a for i, a in enumerate(primitives)}}
        atlas = Atlas(assets, 'cpu', torch.float64)
        solver = native.Solver(library(), atlas)
        local = torch.cat((torch.randn(400, 3, dtype=torch.double) * .06, torch.randn(200, 3, dtype=torch.double) * .2))   # inside and far outside
        for leaf in range(len(atlas.kind)):
            x = local.clone().requires_grad_(True)
            value = atlas.leaf_distance(leaf, x)
            grad, = torch.autograd.grad(value.sum(), x)
            out, ours = solver.leaf_distance(leaf, local.numpy(), gradient=True)
            np.testing.assert_allclose(out, value.detach().numpy(), rtol=0, atol=1e-9)
            # gradients agree away from ties of the max/clamp switches; a tiny share of points may sit on a switch
            agree = np.abs(ours - grad.detach().numpy()).max(1) < 1e-6
            self.assertGreater(agree.mean(), .99, leaf)
        # the analytic distances also agree with the full-asset function of grid.py
        value = asset_distance(grid, local[:, None])[:, 0]
        np.testing.assert_allclose(solver.leaf_distance(0, local.numpy()), value.numpy(), rtol=0, atol=1e-9)

    def test_distances_match_torch_scene(self):
        for seed in (2, 3, 4):
            metric, a, b = problem(seed)
            atlas, rows, solver, geometry, mapping = setup(metric)
            states = quadrature_points(straight_path(a, b, 9))
            for cutoff in (.02, .04):
                full = metric.distances(states)
                for i in range(len(a)):
                    ours = torch.tensor(native.distances(solver, geometry, i, mapping, options(9), states[i].numpy(), cutoff))
                    reference = torch.where(full[i] < cutoff, full[i], torch.full_like(full[i], float('inf')))
                    torch.testing.assert_close(ours, reference, atol=1e-7, rtol=0)
                    self.assertTrue(torch.isfinite(ours).any())

    def check_open_box(self, maker, dropped_by_rho):
        """Screened distances of maker()'s rows equal the full torch distances. `dropped_by_rho(atlas, grid, point, centers,
        radii, cutoff)` asserts that the row needs 2*rho: with the radius alone, a bound of collect() would drop a ball within
        the cutoff."""
        cutoff = .04
        metric, still, position = maker()
        atlas, rows, solver, geometry, mapping = setup(metric)
        grid = next(i for i, kind in enumerate(atlas.kind) if kind < 0)
        full = metric.distances(still[:, None])
        for i in range(len(still)):
            mine = rows.cluster_row == i                               # in search order
            point = lambda hand: torch.as_tensor(position[i]) + hand - metric.scene.centers[i, 1]   # unrotated hand and box
            dropped_by_rho(atlas, grid, point, rows.cluster_center[mine], rows.cluster_radius[mine], cutoff)
            self.assertTrue(bool((full[i, 0, :, 1] < cutoff).all()))
            ours = torch.tensor(native.distances(solver, geometry, i, mapping, options(1), still[i:i + 1].numpy(), cutoff))
            reference = torch.where(full[i] < cutoff, full[i], torch.full_like(full[i], float('inf')))
            torch.testing.assert_close(ours, reference, atol=1e-7, rtol=0)

    @staticmethod
    def grid_point(atlas, grid, local):
        """Distance and depth in the grid domain (negative outside) of a point in the grid frame."""
        return float(atlas.leaf_distance(grid, local[None])[0]), float(torch.minimum(local - atlas.low[grid], atlas.high[grid] - local).min())

    def test_distances_complete_where_the_hand_straddles_a_grid_face(self):
        """The sphere around all balls needs 2*rho once it leaves the grid domain.

        collect() used to pass `depth` in the same call that wrote it through leaf_distance(..., &depth). Read first, it can
        hold the INF left by the preceding sphere element and select rho.
        """
        def dropped_by_rho(atlas, grid, point, centers, radii, cutoff):
            middle = centers.mean(0)                                   # the bounding sphere of Geometry::finish
            rho = float(((centers - middle).norm(dim=-1) + radii).max())
            value, depth = self.grid_point(atlas, grid, point(middle))
            self.assertLess(depth, rho)
            self.assertGreater(value - rho - atlas.slack, cutoff)
        self.check_open_box(straddling, dropped_by_rho)

    def test_distances_complete_where_a_cluster_follows_a_deeper_one(self):
        """A cluster needs twice its radius once it leaves the grid domain, however deep the previous cluster lies.

        Before the fix, the cluster bound could read the depth left by the previous cluster's query.
        """
        def dropped_by_rho(atlas, grid, point, centers, radii, cutoff):
            _, previous = self.grid_point(atlas, grid, point(centers[0]))
            value, depth = self.grid_point(atlas, grid, point(centers[1]))
            self.assertGreaterEqual(previous, float(radii[1]))
            self.assertLess(depth, 0.)
            self.assertGreater(value - float(radii[1]) - atlas.slack, cutoff)
        self.check_open_box(stacked, dropped_by_rho)

    def test_energy_gradient_and_wbar_match_torch(self):
        worst = 0.
        for seed in (5, 6, 9):
            metric, a, b = problem(seed)
            atlas, rows, solver, geometry, mapping = setup(metric)
            for knots in (5, 9):
                points = bent_points(a, b, knots)
                flat = candidates(rows, *unique_poses(metric.mapping, quadrature_points(points)), ELL + .06)
                fast = FastMetric(metric.mapping, FlatScene.build(rows, *flat[:4]), ELL, BETA)
                v = torch.zeros(len(a), knots - 2, 8, 7, dtype=torch.double, requires_grad=True)
                e, wbar = fast.energy(torch.cat((points[:, :1], Product.exp(points[:, 1:-1], v), points[:, -1:]), 1))
                grad, = torch.autograd.grad((e * 7 * 8).sum(), v)
                reference = metric.energy(points)                                   # independent of fast.py's list
                torch.testing.assert_close(e.detach(), reference, rtol=1e-8, atol=0)
                for i in range(len(a)):
                    value, ours, bar, phi = native.energy(solver, geometry, i, mapping, options(knots), points[i].numpy())
                    scale = float(e[i])
                    self.assertLess(abs(value / (7 * 8) - scale), 2e-7 * scale)
                    self.assertLess(np.abs(bar - wbar[i].detach().numpy()).max(), 1e-6 * float(wbar[i].max()))
                    g = grad[i].numpy()
                    worst = max(worst, float(np.abs(ours - g).max() / max(1e-12, np.abs(g).max())))
                    self.assertEqual(phi.shape, (2 * knots - 1,))
        self.assertLess(worst, 1e-5)

    def test_gradient_by_finite_differences(self):
        metric, a, b = problem(7, b=2)
        atlas, rows, solver, geometry, mapping = setup(metric)
        points = bent_points(a, b, 5)[0]
        rng = np.random.default_rng(3)
        value, gradient, *_ = native.energy(solver, geometry, 0, mapping, options(5), points.numpy())
        errors = []
        for _ in range(12):
            direction = rng.normal(size=gradient.shape)
            numeric = []
            for sign in (1, -1):
                v = torch.tensor(direction * 1e-5 * sign)
                moved = points.clone()
                moved[1:-1] = Product.exp(points[1:-1], v)
                numeric.append(native.energy(solver, geometry, 0, mapping, options(5), moved.numpy())[0])
            slope = (numeric[0] - numeric[1]) / 2e-5
            expected = float((direction * gradient).sum())
            errors.append(abs(slope - expected) / max(1., abs(expected)))
        self.assertLess(np.median(errors), 1e-3)                          # kinks may spoil a few directions
        self.assertLess(np.mean(errors), .05)

    def test_collection_is_complete_after_moving_away(self):
        """Energies evaluated through a sequence of nearby paths equal those of a fresh evaluation (reused geometry lists are complete)."""
        metric, a, b = problem(10, b=2)
        atlas, rows, solver, geometry, mapping = setup(metric)
        for i in range(2):
            base = straight_path(a[i:i + 1], b[i:i + 1], 9)[0]
            opt = options(9, delta=.003)
            path = base.clone()
            for step in range(4):
                path = Product.exp(path, torch.randn_like(path[..., :7].clone()) * .01 * torch.sin(torch.pi * torch.linspace(0, 1, 9, dtype=torch.double))[:, None, None])
                path[0], path[-1] = base[0], base[-1]
                fresh = native.energy(solver, geometry, i, mapping, opt, path.numpy())[0]
                again = native.energy(solver, geometry, i, mapping, options(9, delta=.02), path.numpy())[0]
                self.assertAlmostEqual(fresh, again, delta=1e-8 * abs(fresh))

    def test_solve_improves_and_is_verified(self):
        for maker, seed in ((problem, 13), (grazing, 8)):
            metric, a, b = maker(seed)
            atlas, rows, solver, geometry, mapping = setup(metric)
            line = straight_path(a, b, 9)
            straight = metric.energy(line).numpy()
            affected = 0
            for i in range(len(a)):
                points, info = native.solve(solver, geometry, i, mapping, options(9), a[i:i + 1].numpy(), b[i:i + 1].numpy())
                path = torch.tensor(points[0])
                self.assertTrue(np.allclose(points[0, 0], a[i].numpy()) and np.allclose(points[0, -1], b[i].numpy()))
                one = metric.select(torch.tensor([i]))
                gap = float(one.distances(quadrature_points(line[i:i + 1])).flatten().min())
                self.assertEqual(bool(info['affected'][0]), gap < ELL)
                energy = float(info['energy'][0])
                truth = float(one.energy(path[None])[0])
                self.assertAlmostEqual(energy, truth, delta=1e-6 * abs(truth))
                self.assertEqual(int(info['unverified'][0]), 0)
                if info['affected'][0]:
                    affected += 1
                    self.assertLessEqual(energy, straight[i] + 1e-9)
                    self.assertAlmostEqual(float(info['straight_energy'][0]), straight[i], delta=1e-6 * abs(straight[i]))
                else:
                    torch.testing.assert_close(path, line[i], atol=1e-12, rtol=0)
            self.assertGreater(affected, 0)

    def test_arm_factor_is_independent_of_gripper_endpoints(self):
        metric, a, b = grazing(15)
        atlas, rows, solver, geo, mapping = setup(metric)
        affected = 0
        for i in range(len(a)):
            start, end = a[i:i + 1].numpy().copy(), b[i:i + 1].numpy().copy()
            alt_start, alt_end = start.copy(), end.copy()
            alt_start[..., 12], alt_end[..., 12] = -1., 1.
            path, info = native.solve_arm(solver, geo, i, mapping, options(9), start, end)
            alternate, alt_info = native.solve_arm(solver, geo, i, mapping, options(9), alt_start, alt_end)
            np.testing.assert_array_equal(start, a[i:i + 1].numpy())
            np.testing.assert_array_equal(end, b[i:i + 1].numpy())
            np.testing.assert_array_equal(path, alternate)
            self.assertFalse(np.any(path[..., 12]))
            affected += int(info['affected'][0])
            independent = metric.select(torch.tensor([i]))
            arm_energy = independent.energy(torch.from_numpy(path)).item()
            arm_straight = independent.energy(straight_path(torch.from_numpy(path[:, 0]), torch.from_numpy(path[:, -1]), 9)).item()
            for stats, x, y in ((info, start, end), (alt_info, alt_start, alt_end)):
                constant = np.square(y[..., 12] - x[..., 12]).mean() / 14
                np.testing.assert_allclose([stats['energy'][0], stats['straight_energy'][0]],
                                           [arm_energy + constant, arm_straight + constant], rtol=2e-6, atol=1e-9)
        self.assertGreater(affected, 0)

    def test_solve_agrees_with_torch_solve(self):
        metric, a, b = grazing(15)
        atlas, rows, solver, geometry, mapping = setup(metric)
        reference = solve(rows, metric.mapping, a, b, ELL, BETA, knots=9, max_iterations=200, relative_tolerance=1e-7)
        slow = reference_solve(metric, a, b, knots=9, max_iterations=120, subdivisions=4, diagnostics=False)
        for i in range(len(a)):
            points, info = native.solve(solver, geometry, i, mapping, options(9, max_iterations=200, relative_tolerance=1e-7), a[i:i + 1].numpy(), b[i:i + 1].numpy())
            ratio = float(info['energy'][0]) / float(reference[2]['energy'][i])
            self.assertLess(ratio, 1.01)
            self.assertGreater(ratio, .97)
            self.assertLess(float(info['energy'][0]) / float(slow[2]['selected_energy'][i]), 1.01)

    def test_batch_of_draws_is_independent(self):
        metric, a, b = problem(14, b=3)
        atlas, rows, solver, geometry, mapping = setup(metric)
        extra = a.clone()
        together, info = native.solve(solver, geometry, 0, mapping, options(9, max_iterations=25),
                                      torch.stack((a[0], extra[1], extra[2])).numpy(), torch.stack((b[0], b[1], b[2])).numpy())
        self.assertEqual(together.shape, (3, 9, 8, 13))
        for k in range(3):
            one, alone = native.solve(solver, geometry, 0, mapping, options(9, max_iterations=25), a[k:k + 1].numpy(), b[k:k + 1].numpy())
            np.testing.assert_allclose(one[0], together[k], rtol=0, atol=1e-10)
            self.assertEqual(int(alone['iterations'][0]), int(info['iterations'][k]))


if __name__ == '__main__':
    unittest.main()
