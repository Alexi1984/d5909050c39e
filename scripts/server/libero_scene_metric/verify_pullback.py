"""Independent energy and direction checks on real LIBERO label pairs (CPU)."""
import numpy as np
import torch

from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.fast import FastMetric, FlatScene, candidates, quadrature_points, unique_poses
from f7vt25v5.libero_scene_metric.manifold import Product


def check_path(rows, mapping, options, path, expected):
    """Rebuild the geometry candidates for the optimized knots and recompute E in PyTorch."""
    points = torch.from_numpy(path)[None]
    poses = unique_poses(mapping, quadrature_points(points))
    scene = FlatScene.build(rows, *candidates(rows, *poses, options.ell + .03)[:4])
    metric = FastMetric(mapping, scene, options.ell, options.beta, form='pullback')
    value = metric.energy(points)[0].item()
    np.testing.assert_allclose(value, expected, rtol=1e-4, atol=2e-7)
    return abs(value - expected)


def check_directions(solver, geometry, mapping, options, path):
    """Use SDF differences to identify directions, then measure them with the native path energy."""
    horizon = path.shape[1]
    dimension = 6 * horizon
    basis = torch.zeros(dimension, horizon, 7, dtype=torch.double)
    basis[:, :, :6] = torch.eye(dimension, dtype=torch.double).reshape(dimension, horizon, 6)
    step = 1e-5
    middle = len(path) // 2
    for knot in sorted(range(len(path)), key=lambda k: abs(k - middle)):
        x = torch.from_numpy(path[knot])
        states = Product.exp(x, torch.cat((-step * basis, step * basis)))
        distances = native.distances(solver, geometry, 0, mapping, options, states.numpy(), options.ell)
        features = .5 * np.maximum(1 - distances / options.ell, 0)**2
        jacobian = ((features[dimension:] - features[:dimension]) / (2 * step)).reshape(dimension, -1).T
        _, singular, axes = np.linalg.svd(jacobian, full_matrices=True)
        if not len(singular) or singular[0] < 1e-3:
            continue
        rank = int((singular > singular[0] * 1e-7).sum())
        if rank == dimension:
            continue
        # A tangential arm motion involving multiple controls, drawn in the joint nullspace.
        tangent = np.random.default_rng(42).standard_normal(dimension - rank) @ axes[rank:]
        tangent /= np.linalg.norm(tangent)
        ratios = []
        for direction in (tangent, axes[0]):
            v = torch.zeros(horizon, 7, dtype=torch.double)
            v[:, :6] = torch.from_numpy(direction.reshape(horizon, 6))
            # On a short symmetric segment, 2E / (2 eps)^2 approaches G_x(v,v).
            eps = step / 4
            segment = torch.stack((Product.exp(x, -eps * v), x, Product.exp(x, eps * v)))
            unnormalized = native.energy(solver, geometry, 0, mapping, options, segment.numpy())[0]
            ratios.append(unnormalized / (2 * eps**2))
        predicted = 1 + options.beta * singular[0]**2
        np.testing.assert_allclose(ratios, (1., predicted), rtol=2e-3, atol=1e-5)
        return dict(knot=knot, active_jacobian_rank=rank, tangent_to_base=ratios[0], normal_to_base=ratios[1],
                    normal_from_clearance_derivative=predicted)
    return None


def refined_path(path, subdivisions):
    """Sample the same piecewise product geodesic more densely, without reoptimizing it."""
    points = torch.from_numpy(path)
    times = torch.arange(subdivisions, dtype=points.dtype) / subdivisions
    delta = Product.log(points[:-1], points[1:])
    inner = Product.exp(points[:-1, None], times[None, :, None, None] * delta[:, None])
    return torch.cat((inner.flatten(0, 1), points[-1:])).numpy()


def main():
    """Revisit a fixed sample of nonconverged paths with more iterations and finer energy quadrature."""
    import argparse
    import json
    from pathlib import Path
    import make_labels
    from common import OUT, write_json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--per-status', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=300)
    args = parser.parse_args()
    original = json.loads((args.labels / 'settings.json').read_text())
    assert original['metric_form'] == 'pullback' and original['scene_dofs'] == 'arm' and args.iterations > original['max_iterations']
    make_labels.setup(argparse.Namespace(**original))
    state = make_labels.STATE
    longer = make_labels.solver_options(argparse.Namespace(**{**original, 'max_iterations': args.iterations}))
    cases = {2: [], 3: []}  # Armijo line search stopped, or iteration limit reached
    for path in sorted((args.labels / 'chunks').glob('*.npz')):
        with np.load(path) as chunk:
            for code in cases:
                for row, draw in zip(*np.nonzero((chunk['affected'] == 1) & (chunk['status'] == code))):
                    cases[code].append((int(chunk['windows'][row]), int(draw), float(chunk['energy'][row, draw])))
    rng = np.random.default_rng(1203)
    results = []
    for code, pool in cases.items():
        for index in rng.choice(len(pool), min(len(pool), args.per_status), replace=False):
            w, d, stored = pool[index]
            _, geometry, mapping, a0, a1, _, _ = make_labels.prepare([w])
            start = a0[0, d:d + 1]
            solver = state['solver']
            path, info = native.solve_arm(solver, geometry, 0, mapping, state['options'], start, a1)
            np.testing.assert_allclose(info['energy'][0], stored, rtol=1e-6)
            assert info['status'][0] == code
            _, new = native.solve_arm(solver, geometry, 0, mapping, longer, start, a1)
            assert new['unverified'][0] == 0 and new['status'][0] != 4 and np.isfinite(new['energy'][0])
            div = 7 * path.shape[-2]
            gripper = .5 * np.square(start[..., 12] - a1[..., 12]).sum() / div
            energy = []
            for n in (1, 2, 4):
                fine = path[0] if n == 1 else refined_path(path[0], n)
                value = native.energy(solver, geometry, 0, mapping, state['options'], fine)[0] / div + gripper
                energy.append(value)
            np.testing.assert_allclose(energy[0], info['energy'][0], rtol=1e-9)
            result = dict(window=w, draw=d, status=code, extended_status=int(new['status'][0]),
                          extended_ratio=float(new['energy'][0] / energy[0]), energies=energy)
            results.append(result)
            print(result, flush=True)
    write_json(OUT / 'solver_sensitivity.json', dict(seed=1203, original_iterations=original['max_iterations'],
               extended_iterations=args.iterations, subdivisions=[1, 2, 4], results=results))


if __name__ == '__main__':
    main()
