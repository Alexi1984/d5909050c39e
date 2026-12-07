"""Energy reached per evaluation by several batch optimisers on real windows (short shared-GPU run).

All variants get the same objective (FastMetric on a fixed, generous geometry margin), the same two starts and
the same windows. Reported per variant: seconds, evaluations, and the ratio of the window energy (minimum over
the two starts) to the lowest energy any variant found for that window. No training, no label files.
"""
import bootstrap
import argparse
import json
import time

import numpy as np
import torch

from batch import Windows
from common import OUT, write_json
from summaries import summary
from f7vt25v5.libero_scene_metric.fast import (Atlas, FastMetric, FlatScene, Rows, bent_path, candidates, optimize,
    quadrature_points, straight_path, unique_poses)
from f7vt25v5.libero_scene_metric.manifold import Product


def whitened_adam(metric, initial, steps, lr, decay=True, history=None):
    """Adam on L^-1 g with T_w = L L^T the path Laplacian of the current weights; keeps the best iterate."""
    space, (total, knots, horizon) = Product(), initial.shape[:3]
    inner = (knots - 2, horizon, 7)
    points = initial.detach().clone()
    best_points, best = points.clone(), torch.full((total,), float('inf'), device=points.device, dtype=points.dtype)
    m = points.new_zeros((total,) + (knots - 2, horizon * 7))
    v = m.clone()
    evaluations = 0
    for i in range(steps):
        tangent = points.new_zeros((total,) + inner, requires_grad=True)
        energy, wbar = metric.energy(torch.cat((points[:, :1], space.exp(points[:, 1:-1], tangent), points[:, -1:]), 1))
        energy = energy * space.divisor(points)
        g = torch.autograd.grad(energy.sum(), tangent)[0].flatten(2)
        energy, wbar = energy.detach(), wbar.detach()
        evaluations += 1
        better = energy < best
        best = torch.where(better, energy, best)
        best_points = torch.where(better[:, None, None, None], points, best_points)
        diagonal, off = wbar[:, :-1] + wbar[:, 1:], -wbar[:, 1:-1]
        l = [diagonal[:, 0].sqrt()]
        sub = []
        for j in range(1, knots - 2):
            sub.append(off[:, j - 1] / l[-1])
            l.append((diagonal[:, j] - sub[-1].square()).clamp_min(1e-6).sqrt())
        z = [g[:, 0] / l[0][:, None]]
        for j in range(1, knots - 2):
            z.append((g[:, j] - sub[j - 1][:, None] * z[-1]) / l[j][:, None])
        z = torch.stack(z, 1) / (knots - 1) ** .5
        m = .9 * m + .1 * z
        v = .99 * v + .01 * z.square()
        rate = lr * (.5 * (1 + np.cos(np.pi * i / steps)) if decay else 1.)
        step = rate * (m / (1 - .9 ** (i + 1))) / ((v / (1 - .99 ** (i + 1))).sqrt() + 1e-8)
        x = [step[:, -1] / l[-1][:, None]]
        for j in range(knots - 4, -1, -1):
            x.append((step[:, j] - sub[j][:, None] * x[-1]) / l[j][:, None])
        move = -torch.stack(x[::-1], 1) / (knots - 1) ** .5
        points = points.clone()
        points[:, 1:-1] = space.exp(points[:, 1:-1], move.reshape((total,) + inner))
    return best_points, dict(energy=best / space.divisor(points), evaluations=torch.full((total,), evaluations),
                             iterations=torch.full((total,), steps), status=torch.zeros(total, dtype=torch.long))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--sdf-cache', required=True)
    p.add_argument('--moving-mm', type=int, default=25)
    p.add_argument('--windows', type=int, default=256)
    p.add_argument('--use', type=int, default=64)
    p.add_argument('--margin', type=float, default=.02)
    p.add_argument('--seconds', type=float, default=500)
    p.add_argument('--ell', type=float, default=.02)
    p.add_argument('--beta', type=float, default=39.785163964294284)
    args = p.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    data = Windows(args.source, sdf_cache=args.sdf_cache, moving_mm=args.moving_mm)
    ids = np.random.default_rng(911).choice(len(data.rows), args.windows, replace=False)
    metric, a, b, *_ = data.load(ids, 'cuda', args.ell, args.beta)
    atlas = Atlas(metric.scene.assets, 'cuda')
    rows = Rows.from_scene(metric.scene, atlas)
    print('LOADED', time.perf_counter() - start, flush=True)
    line = straight_path(a, b, 17)
    with torch.no_grad():
        position, rotation = unique_poses(metric.mapping, quadrature_points(line))
        screening = {}
        for margin in (.01, .02, .03, .05):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            found = candidates(rows, position, rotation, args.ell + margin)
            torch.cuda.synchronize()
            screening[margin] = dict(seconds=time.perf_counter() - begin, triples=int(len(found[0])), peak=torch.cuda.max_memory_allocated())
            print('SCREEN', margin, screening[margin], flush=True)
            if margin == args.margin:
                kept = found
    found = kept
    gap = torch.full((len(a),), float('inf'), device=a.device, dtype=found[4].dtype).scatter_reduce(0, found[0], found[4], 'amin')
    hit = torch.where(gap < args.ell)[0][:args.use]
    mapped, scene = metric.mapping.select(hit), FlatScene.build(rows, *found[:4]).select(hit)
    fast = FastMetric(mapped, scene, args.ell, args.beta)
    guesses = torch.stack((line[hit], bent_path(fast, line[hit])), 1).flatten(0, 1)
    both = fast.repeat(2)
    straight = fast.energy(line[hit])[0].detach()
    result = dict(args=vars(args), affected=int((gap < args.ell).sum()), used=len(hit), triples=summary(torch.bincount(scene.row, minlength=len(hit)).cpu().numpy()),
                  straight_energy=summary(straight.cpu().numpy()), screening={str(k): v for k, v in screening.items()}, variants=[])
    print('AFFECTED', result['affected'], 'USED', len(hit), 'TRIPLES', result['triples'], flush=True)
    for step in range(3):                                                    # cost of one energy+gradient evaluation
        torch.cuda.synchronize()
        begin = time.perf_counter()
        v = torch.zeros((len(guesses), 15, 8, 7), dtype=torch.double, device='cuda', requires_grad=True)
        states = torch.cat((guesses[:, :1], Product.exp(guesses[:, 1:-1], v), guesses[:, -1:]), 1)
        torch.cuda.synchronize()
        built = time.perf_counter()
        energy = both.energy(states)[0]
        torch.cuda.synchronize()
        forward = time.perf_counter()
        torch.autograd.grad(energy.sum(), v)
        torch.cuda.synchronize()
        print('EVALUATION', dict(points=len(guesses), build=round(built - begin, 4), forward=round(forward - built, 4), backward=round(time.perf_counter() - forward, 4)), flush=True)
    result['evaluation_seconds'] = time.perf_counter() - begin

    def timed(name, function):
        if time.perf_counter() - start > args.seconds:
            return
        torch.cuda.synchronize()
        begin = time.perf_counter()
        points, info = function()
        torch.cuda.synchronize()
        energy = info['energy'].reshape(len(hit), 2).cpu()
        record = dict(name=name, seconds=time.perf_counter() - begin, evaluations=float(info['evaluations'].double().mean()),
                      status=[int((info['status'] == i).sum()) for i in range(5)], iterations=float(info['iterations'].double().mean()),
                      energy=energy.tolist())
        result['variants'].append(record)
        low = energy.amin(1)
        print('VARIANT', name, round(record['seconds'], 2), 's', round(record['evaluations'], 1), 'evals', 'mean energy', float(low.mean()), 'status', record['status'], flush=True)

    long = dict(relative_tolerance=1e-9, gradient_tolerance=1e-7)
    for n in (20, 40, 80, 160):
        timed(f'armijo_{n}', lambda: optimize(both, guesses, max_iterations=n, **long))
        timed(f'wolfe_{n}', lambda: optimize(both, guesses, max_iterations=n, curvature=.9, **long))
        timed(f'wolfe_h20_{n}', lambda: optimize(both, guesses, max_iterations=n, curvature=.9, history_size=20, **long))
        timed(f'wolfe_step2_{n}', lambda: optimize(both, guesses, max_iterations=n, curvature=.9, step_limit=2., **long))
        timed(f'reference_like_{n}', lambda: optimize(both, guesses, max_iterations=n, preconditioned=False, step_limit=2., **long))
        timed(f'adam_{2 * n}', lambda: whitened_adam(both, guesses, 2 * n, .03))
    best = torch.tensor([v['energy'] for v in result['variants']]).amin(0).amin(-1)
    for record in result['variants']:
        ratio = torch.tensor(record['energy']).amin(-1) / best
        record['ratio_to_best'] = summary(ratio.numpy())
        print('RATIO', record['name'], {k: round(v, 4) for k, v in record['ratio_to_best'].items() if not isinstance(v, dict)}, flush=True)
    result['wall_seconds'] = time.perf_counter() - start
    write_json(OUT / 'optimizer_trials.json', result)


if __name__ == '__main__':
    main()
