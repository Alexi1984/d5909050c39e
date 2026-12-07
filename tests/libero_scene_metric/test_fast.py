"""fast.py against the reference metric, scene and solver on synthetic multi-object scenes."""
import unittest

import numpy as np
import torch

from f7vt25v5.libero_scene_metric.fast import (Atlas, FastMetric, FlatScene, Rows, _refine, bent_path, candidates,
    optimize, precondition, quadrature_points, solve, straight_path, tridiagonal_solve, unique_poses)
from f7vt25v5.libero_scene_metric.grid import GridScene, asset_distance
from f7vt25v5.libero_scene_metric.manifold import Product, pack, so3
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping
from f7vt25v5.libero_scene_metric.metric import SceneMetric
from f7vt25v5.libero_scene_metric.solver import initial_guesses, optimize as reference_optimize, solve as reference_solve
from grid_cache import GridCache
from l2_mapping import A2AScale
from l2_calibrate import DEFAULT_STATS

ELL, BETA = .02, 39.785


def window(rng, held, center):
    """One exported-window dict: floor, a box cluster, a cylinder+sphere cluster and a single box."""
    balls = rng.uniform(-.04, .04, (60, 3))
    if held:
        balls = np.concatenate((balls, rng.uniform(-.03, .03, (25, 3)) + np.array([0, 0, .06])))
    shapes = [([0, 0, 0], [0, 0, 1.], 0, 0)]
    for group, offset in ((1, [.07, .02, .0]), (2, [-.05, .07, .01])):
        for _ in range(3):
            shapes.append((np.asarray(offset) + rng.uniform(-.02, .02, 3), rng.uniform(.008, .02, 3), int(rng.choice([2, 3, 5, 6])), group))
    shapes.append((np.array([.0, -.09, .02]), np.array([.02, .015, .03]), 6, 3))
    r = so3.exp(torch.tensor(rng.normal(size=(len(shapes), 3)) * .4)).numpy()
    r[0] = np.eye(3)
    centers = np.stack([s[0] for s in shapes]) + center
    centers[0] = [0, 0, center[2] - .09]
    groups = np.array([s[3] for s in shapes])
    allowed = np.ones((len(balls), len(shapes)), bool)
    allowed[60:, groups == 2] = False                        # the carried object is exempt for group 2
    return dict(centers=centers, rotations=r, sizes=np.stack([s[1] for s in shapes]), kinds=np.array([s[2] for s in shapes]),
                groups=groups, group_count=4, balls=balls, radii=np.full(len(balls), .001), allowed=allowed)


def problem(seed=0, b=4, cell=.005):
    rng = np.random.default_rng(seed)
    position = rng.uniform(-.02, .02, (b, 3)) + np.array([0, 0, .9])
    scene = GridCache(cell=cell).scene([window(rng, i % 2 == 1, position[i]) for i in range(b)], 'cpu')
    rotation = so3.exp(torch.tensor(rng.normal(size=(b, 3)) * .3))
    mapping = HistoryMapping.from_scale(A2AScale(DEFAULT_STATS), torch.tensor(position), rotation)
    generator = torch.Generator().manual_seed(seed)

    def state():
        p = torch.randn(b, 1, 3, generator=generator, dtype=torch.double) * .25 + torch.randn(b, 8, 3, generator=generator, dtype=torch.double) * .1
        w = torch.randn(b, 8, 3, generator=generator, dtype=torch.double) * .15
        zero = -torch.as_tensor(2 * mapping.md_low + mapping.md_span) / mapping.md_span        # z of a zero increment
        p = p + zero[:3]
        return pack(p, so3.exp(w + .5 * ((zero[3:] + 1) * mapping.command_span) + mapping.command_low),
                    torch.randn(b, 8, 1, generator=generator, dtype=torch.double))
    return SceneMetric(mapping, scene, ELL, BETA), state(), state()


def grazing(seed, b=4):
    """One box grazed by a small sample set: mildly affected, essentially one local minimum."""
    rng = np.random.default_rng(seed)
    data, position = [], rng.uniform(-.005, .005, (b, 3)) + np.array([0, 0, .9])
    for i in range(b):
        balls = rng.uniform(-.015, .015, (20, 3))
        centers = np.array([[0, 0, position[i, 2] - .3], [position[i, 0] + .07, position[i, 1] + rng.uniform(-.01, .01), position[i, 2]]])
        data.append(dict(centers=centers, rotations=np.tile(np.eye(3), (2, 1, 1)), sizes=np.array([[0, 0, 1.], [.02, .03, .03]]),
                         kinds=np.array([0, 6]), groups=np.array([0, 1]), group_count=2, balls=balls, radii=np.full(20, .001),
                         allowed=np.ones((20, 2), bool)))
    scene = GridCache(cell=.005).scene(data, 'cpu')
    mapping = HistoryMapping.from_scale(A2AScale(DEFAULT_STATS), torch.tensor(position), torch.eye(3, dtype=torch.double).repeat(b, 1, 1))
    generator = torch.Generator().manual_seed(seed)
    zero = -(2 * mapping.md_low + mapping.md_span) / mapping.md_span

    def state(metres):
        """A chunk whose steps add up to about `metres` along x (the box face is 50 mm away, the samples reach 16 mm)."""
        p = torch.randn(b, 8, 3, generator=generator, dtype=torch.double) * .05 + zero[:3]
        p[..., 0] = p[..., 0] + metres / (8 * .025 * mapping.md_span[0])
        w = torch.zeros(b, 8, 3, dtype=torch.double) + .5 * (zero[3:] + 1) * mapping.command_span + mapping.command_low
        return pack(p, so3.exp(w), torch.zeros(b, 8, 1, dtype=torch.double))
    return SceneMetric(mapping, scene, ELL, BETA), state(.030), state(.036)


RIM = .9


def open_box(position, balls, radius, inner=.15, cell=.005):
    """Resting, unrotated hands at `position` [B,3] (balls [N,3] in the hand frame) over an open box, a concave grid.

    The box has walls .01 thick and .16 high around an opening of half-width `inner`; its rim is at z = RIM, so the top face
    of the grid domain is one cell higher. A far sphere, a shape, is listed before it. Returns the metric and one still chunk
    per row.
    """
    wall, height = .01, .16
    parts = [([0, 0, wall / 2 - height], [inner, inner, wall / 2]),                       # floor; walls follow
             ([inner + wall / 2, 0, -height / 2], [wall / 2, inner + wall, height / 2]),
             ([-inner - wall / 2, 0, -height / 2], [wall / 2, inner + wall, height / 2]),
             ([0, inner + wall / 2, -height / 2], [inner, wall / 2, height / 2]),
             ([0, -inner - wall / 2, -height / 2], [inner, wall / 2, height / 2])]
    centers = np.array([[0, 0, RIM + 1]] + [np.add(c, [0, 0, RIM]) for c, _ in parts])
    sizes = np.array([[.02, 0, 0]] + [s for _, s in parts])
    balls, b = np.asarray(balls, dtype=float), len(position)
    data = [dict(centers=centers, rotations=np.tile(np.eye(3), (6, 1, 1)), sizes=sizes, kinds=np.array([2] + [6] * 5),
                 groups=np.array([0] + [1] * 5), group_count=2, balls=balls, radii=np.full(len(balls), radius),
                 allowed=np.ones((len(balls), 6), bool)) for _ in range(b)]
    scene = GridCache(cell=cell).scene(data, 'cpu')
    mapping = HistoryMapping.from_scale(A2AScale(DEFAULT_STATS), torch.tensor(position), torch.eye(3, dtype=torch.double).repeat(b, 1, 1))
    zero = -(2 * mapping.md_low + mapping.md_span) / mapping.md_span
    p = torch.zeros(b, 8, 3, dtype=torch.double) + zero[:3]
    w = torch.zeros(b, 8, 3, dtype=torch.double) + .5 * (zero[3:] + 1) * mapping.command_span + mapping.command_low
    return SceneMetric(mapping, scene, ELL, BETA), pack(p, so3.exp(w), torch.zeros(b, 8, 1, dtype=torch.double))


def straddling(lengths=(.121, .123, .125, .127), reach=.04):
    """Two balls at +-(reach, 0, reach) around a hand level with the rim, `lengths` from the inner face of the +x wall.

    The sphere bounding both balls leaves the grid domain through its top face. Above the domain the clamped extension falls
    faster than the distance moved, so the upper ball is closer than a bound with the sphere radius rho suggests; only 2*rho
    covers it. Returns the metric, the still chunks and the hand positions.
    """
    position = np.array([[.15 - length, 0, RIM] for length in lengths])
    return (*open_box(position, [[reach, 0, reach], [-reach, 0, -reach]], .01), position)


def stacked(lengths=(.0855, .0868, .0881, .0894), above=.01, cell=.0025):
    """A one-ball cluster deep in the grid domain, searched just before a two-ball cluster that rises out of it.

    Clusters are 4 cm cells of the hand frame, searched in key order (here: upward). The upper cluster's centre lies `above`
    the top face of the domain and `lengths` from the inner face of the +x wall; its balls sit at +-(.019, 0, .019) around it,
    the one toward the wall within the cutoff. Only twice its radius covers it, as for the sphere in straddling().
    """
    centre = np.array([.02, .02, .02])                                          # upper cluster, hand frame
    position = np.array([[.10 - length, 0, RIM + cell + above] for length in lengths]) - centre
    return (*open_box(position, [[.039, .02, .039], [.001, .02, .001], [.02, .02, -.06]], .001, inner=.10, cell=cell), position)


class Fast(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1201)

    def rows(self, metric, dtype=torch.float64):
        atlas = Atlas(metric.scene.assets, 'cpu', dtype)
        return Rows.from_scene(metric.scene, atlas)

    def flat(self, metric, rows, states, cutoff):
        position, rotation = unique_poses(metric.mapping, states)
        return FlatScene.build(rows, *candidates(rows, position, rotation, cutoff)[:4])

    def test_atlas_matches_every_asset_kind(self):
        metric, *_ = problem(1)
        grid = next(a for a in metric.scene.assets.values() if 'values' in a)
        single = next(a for a in metric.scene.assets.values() if 'kind' in a and int(a['kind']) == 6)
        turn = so3.exp(torch.tensor([.3, -.2, .5], dtype=torch.double))
        both = dict(pieces=[dict(center=torch.tensor([.02, 0, .01], dtype=torch.double), rotation=turn, asset=grid),
                            dict(center=torch.tensor([-.03, .02, 0], dtype=torch.double), rotation=turn.T, asset=single)])
        union = dict(primitives=dict(centers=torch.randn(4, 3, dtype=torch.double) * .03, rotations=so3.exp(torch.randn(4, 3, dtype=torch.double)),
                                     sizes=torch.rand(4, 3, dtype=torch.double) * .02 + .01, kinds=torch.tensor([2, 3, 5, 6])))
        assets = {0: grid, 1: single, 2: both, 3: union}
        atlas = Atlas(assets, 'cpu', torch.float64)
        local = torch.randn(500, 3, dtype=torch.double) * .08
        for key, asset in assets.items():
            parts = range(int(atlas.part_start[key]), int(atlas.part_start[key] + atlas.part_count[key]))
            value = torch.stack([atlas.distance(atlas.part_leaf[i].expand(500), ((local - atlas.part_center[i]) @ atlas.part_rotation[i])[:, None])[:, 0]
                                 for i in parts]).amin(0)
            torch.testing.assert_close(value, asset_distance(asset, local[:, None])[:, 0], atol=1e-12, rtol=0)
        x = local[:40].clone().requires_grad_(True)
        a = torch.autograd.grad(atlas.distance(torch.zeros(40, dtype=torch.long), x[:, None]).sum(), x)[0]
        r = torch.autograd.grad(asset_distance(grid, x[:, None]).sum(), x)[0]
        torch.testing.assert_close(a, r, atol=1e-9, rtol=0)

    def test_candidates_drop_nothing_below_the_cutoff(self):
        for seed in (2, 3, 4):
            metric, a, b = problem(seed)
            rows = self.rows(metric)
            states = quadrature_points(straight_path(a, b, 9))
            for cutoff in (.02, .04, .06):
                flat = self.flat(metric, rows, states, cutoff)
                fast = flat.distances(*unique_poses(metric.mapping, states), cutoff)
                full = metric.distances(states)
                below = full < cutoff
                self.assertTrue(below.any() and (~below).any())
                torch.testing.assert_close(fast[below], full[below], atol=1e-10, rtol=0)
                self.assertTrue(torch.isinf(fast[~below]).all())

    def test_energy_and_gradient_equal_the_reference(self):
        for dtype, energy_tolerance, gradient_tolerance in ((torch.float64, 1e-10, 1e-7), (torch.float32, 2e-5, 2e-3)):
            for seed in (5, 6):
                metric, a, b = problem(seed)
                rows = self.rows(metric, dtype)
                line = straight_path(a, b, 9)
                bend = torch.randn(4, 9, 8, 7, dtype=torch.double) * .05 * torch.sin(torch.pi * torch.linspace(0, 1, 9, dtype=torch.double))[None, :, None, None]
                points = Product.exp(line, bend)
                points[:, 0], points[:, -1] = a, b
                fast = FastMetric(metric.mapping, self.flat(metric, rows, quadrature_points(points), ELL + .02), ELL, BETA)

                def both(m, p):
                    v = torch.zeros(4, 7, 8, 7, dtype=torch.double, requires_grad=True)
                    out = m.energy(torch.cat((p[:, :1], Product.exp(p[:, 1:-1], v), p[:, -1:]), 1))
                    energy = out[0] if isinstance(out, tuple) else out
                    return energy.detach(), torch.autograd.grad(energy.sum(), v)[0]
                e, g = both(fast, points)
                reference, gradient = both(metric, points)
                self.assertGreater(float((reference - .5 * 8 * Product.norm2(Product.log(points[:, :-1], points[:, 1:])).sum(1)).abs().max()), 1e-3)
                torch.testing.assert_close(e, reference, atol=0, rtol=energy_tolerance)
                self.assertLess(float((g - gradient).norm() / gradient.norm()), gradient_tolerance)
                _, wbar = fast.energy(points)
                self.assertEqual(wbar.shape, (4, 8))

    def test_select_and_repeat(self):
        metric, a, b = problem(7, b=6)
        rows = self.rows(metric)
        states = quadrature_points(straight_path(a, b, 5))
        position, rotation = unique_poses(metric.mapping, states)
        triple = candidates(rows, position, rotation, .04)
        flat = FlatScene.build(rows, *triple[:4])
        full = flat.distances(position, rotation, .04)
        ids = torch.tensor([4, 1, 3])
        torch.testing.assert_close(flat.select(ids).distances(position[ids], rotation[ids], .04), full[ids], atol=0, rtol=0)
        twice = flat.repeat(2).distances(position.repeat_interleave(2, 0), rotation.repeat_interleave(2, 0), .04)
        torch.testing.assert_close(twice, full.repeat_interleave(2, 0), atol=0, rtol=0)
        part = rows.select(ids)
        again = candidates(part, position[ids], rotation[ids], .04)
        torch.testing.assert_close(FlatScene.build(part, *again[:4]).distances(position[ids], rotation[ids], .04), full[ids], atol=0, rtol=0)
        inside = torch.isin(triple[0], ids)
        key = rows.key(*triple[1:4], position.shape[2])[inside]
        other = part.key(*again[1:4], position.shape[2])
        self.assertTrue(torch.equal(key.sort().values, other.sort().values))

    def test_tridiagonal_preconditioner_against_dense(self):
        wbar = torch.rand(3, 8, dtype=torch.double) * 4 + 1
        r = torch.randn(3, 7 * 56, dtype=torch.double)
        for i in range(3):
            t = torch.diag(wbar[i, :-1] + wbar[i, 1:]) - torch.diag(wbar[i, 1:-1], 1) - torch.diag(wbar[i, 1:-1], -1)
            expected = torch.linalg.solve(t, r[i].reshape(7, 56)) / 8
            torch.testing.assert_close(precondition(r, wbar)[i].reshape(7, 56), expected, atol=1e-12, rtol=1e-12)
        self.assertEqual(tridiagonal_solve(wbar[:, :-1], wbar[:, 1:-1], r.reshape(3, 7, 56)).shape, (3, 7, 56))

    def test_optimum_against_long_reference(self):
        """Independent solver on the full scene: the pruned energy must not be worse (single-minimum problem)."""
        metric, a, b = grazing(8)
        rows = self.rows(metric)
        line = straight_path(a, b, 9)
        fast = FastMetric(metric.mapping, self.flat(metric, rows, quadrature_points(line), ELL + .06), ELL, BETA)
        guesses = initial_guesses(metric, a, b, 9, 2)
        torch.testing.assert_close(bent_path(fast, line), guesses[:, 1], atol=1e-8, rtol=0)
        repeated = metric.select(torch.arange(4).repeat_interleave(2))
        straight = metric.energy(line)
        self.assertGreater(float((straight / (.5 * Product.norm2(Product.log(a, b)))).min()), 1.05)      # really affected
        solved, info = optimize(fast.repeat(2), guesses.flatten(0, 1), max_iterations=200, relative_tolerance=1e-8, gradient_tolerance=1e-6)
        reference, details = reference_optimize(repeated, guesses.flatten(0, 1), max_iterations=120, gradient_tolerance=1e-6)
        full = repeated.energy(solved)
        torch.testing.assert_close(full, info['energy'], rtol=1e-8, atol=1e-10)                           # nothing was missed
        best = full.reshape(4, 2).amin(1)
        expected = details['energy'].reshape(4, 2).amin(1)
        self.assertLess(float((best / expected).max()), 1.003)
        self.assertTrue(torch.equal(solved[:, 0], guesses.flatten(0, 1)[:, 0]) and torch.equal(solved[:, -1], guesses.flatten(0, 1)[:, -1]))
        loose, relaxed = optimize(fast.repeat(2), guesses.flatten(0, 1), max_iterations=40, relative_tolerance=1e-4)
        self.assertLess(float((relaxed['energy'].reshape(4, 2).amin(1) / best).max()), 1.02)

    def test_solve_screening_and_straight_rows(self):
        metric, a, b = problem(10, b=6)
        metric.scene.centers[3:, :, 0] += 5.
        metric.scene.centers[3:, 0, 2] -= 5.                     # the floor is a plane: move it down, not sideways
        rows = self.rows(metric)
        path, velocity, info = solve(rows, metric.mapping, a, b, ELL, BETA, knots=9)
        self.assertTrue((~info['affected'][3:]).all() and info['affected'][:3].any())
        line = straight_path(a, b, 9)
        self.assertTrue(torch.equal(path[~info['affected']], line[~info['affected']]))
        expected = Product.log(a, b)[:, None].expand(-1, 9, -1, -1)
        self.assertTrue(torch.equal(velocity[~info['affected']], expected[~info['affected']]))
        self.assertTrue(torch.equal(path[:, 0], a) and torch.equal(path[:, -1], b))
        self.assertTrue((info['energy'] <= info['straight_energy'] + 1e-9).all())
        self.assertFalse(info['unverified'].any())
        gap = metric.distances(quadrature_points(line)).flatten(1).amin(-1)
        self.assertTrue(torch.equal(info['affected'], gap < ELL))
        near = info['straight_gap'] < ELL + .03
        torch.testing.assert_close(info['straight_gap'][near], gap[near], atol=1e-10, rtol=0)
        zero = solve(rows, metric.mapping, a, b, ELL, 0., knots=9)
        torch.testing.assert_close(zero[0][:, 1:-1], line[:, 1:-1], atol=1e-6, rtol=0)

    def test_dropped_geometry_is_found_and_added(self):
        """A tiny margin misses the escape route, which verification must recover (cluttered scenes)."""
        repeated = 0
        for seed in (11, 12, 13):
            metric, a, b = problem(seed)
            rows = self.rows(metric)
            line = straight_path(a, b, 9)
            fast = FastMetric(metric.mapping, self.flat(metric, rows, quadrature_points(line), ELL), ELL, BETA)
            keep = torch.where((metric.distances(quadrature_points(line)).flatten(1).amin(-1) < ELL))[0]
            if not len(keep):
                continue
            part, mapping = rows.select(keep), metric.mapping.select(keep)
            position, rotation = unique_poses(mapping, quadrature_points(line[keep]))
            triple = candidates(part, position, rotation, ELL)[:4]
            scene = FlatScene.build(part, *triple)
            small = FastMetric(mapping, scene, ELL, BETA)
            guesses = torch.stack((line[keep], bent_path(small, line[keep])), 1)
            solved, info = _refine(part, mapping, scene, part.key(*triple[1:], position.shape[2]), guesses, ELL, BETA, .004,
                                   10, dict(max_iterations=80))
            self.assertFalse(info['unverified'].any())
            repeated += int((info['rounds'] > 1).sum())
            for s in range(2):
                torch.testing.assert_close(metric.select(keep).energy(solved[:, s]), info['energy'][:, s], rtol=1e-8, atol=1e-10)
            del fast
        self.assertGreater(repeated, 0)

    def test_rows_do_not_interact(self):
        metric, a, b = problem(14, b=5)
        rows = self.rows(metric)
        together = solve(rows, metric.mapping, a, b, ELL, BETA, knots=9, max_iterations=25)
        for i in range(5):
            one = solve(rows.select(torch.tensor([i])), metric.mapping.select(torch.tensor([i])), a[i:i + 1], b[i:i + 1], ELL, BETA,
                        knots=9, max_iterations=25)
            torch.testing.assert_close(one[0][0], together[0][i], atol=1e-7, rtol=0)
            self.assertEqual(int(one[2]['iterations'][0]), int(together[2]['iterations'][i]))

    def test_agrees_with_reference_solve(self):
        metric, a, b = grazing(15)
        rows = self.rows(metric)
        fast = solve(rows, metric.mapping, a, b, ELL, BETA, knots=9, max_iterations=200, relative_tolerance=1e-7)
        slow = reference_solve(metric, a, b, knots=9, max_iterations=120, subdivisions=4, diagnostics=False)
        ratio = fast[2]['energy'] / slow[2]['selected_energy']
        self.assertLess(float(ratio.max()), 1.003)
        self.assertGreater(float(ratio.min()), .98)


if __name__ == '__main__':
    unittest.main()
