"""Accuracy and cost of fast.solve on exported true-geometry windows (shared GPU, bounded time).

1. The 32 windows and the metric of cost_variants.py (seed 902, K=17, starts=2): energies of the fast
   solutions re-evaluated with the reference SceneMetric, and against a much longer fast run.
2. The same on more windows, varying one setting at a time: seconds per affected pair, energy ratio to
   the long run, and the label error relative to the size of the correction itself.
No training, no label files.
"""
import bootstrap
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from batch import Windows
from common import OUT, write_json
from summaries import summary
from f7vt25v5.libero_scene_metric.fast import Atlas, FastMetric, FlatScene, Rows, candidates, quadrature_points, solve, straight_path, unique_poses
from f7vt25v5.libero_scene_metric.manifold import Product
from f7vt25v5.libero_scene_metric.metric import SceneMetric


def sync():
    torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--sdf-cache', required=True)
    p.add_argument('--moving-mm', type=int, default=25)
    p.add_argument('--count', type=int, default=256)
    p.add_argument('--seconds', type=float, default=600)
    p.add_argument('--ell', type=float, default=.02)
    p.add_argument('--beta', type=float, default=39.785163964294284)
    p.add_argument('--fine', action='store_true', help='also re-evaluate the reference energy of the 32-window set')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    started = time.perf_counter()
    deadline = started + args.seconds
    torch.set_num_threads(1)
    data = Windows(args.source, sdf_cache=args.sdf_cache, moving_mm=args.moving_mm)
    result = dict(args=vars(args))

    def prepare(ids, noise=0):
        start = time.perf_counter()
        metric, a, b, *_ = data.load(ids, args.device, args.ell, args.beta, noise_sample=noise)
        loaded = time.perf_counter() - start
        atlas = Atlas(metric.scene.assets, args.device)
        rows = Rows.from_scene(metric.scene, atlas)
        sync()
        return metric, a, b, rows, dict(load=loaded, build=time.perf_counter() - start - loaded, atlas_values=int(len(atlas.values)),
                                        leaves=int(len(atlas.kind)), balls=int(len(rows.ball)), clusters=int(len(rows.cluster_count)),
                                        elements=int(len(rows.leaf)))

    def stages(metric, a, b, rows, margin):
        """Cost of the straight-path screening alone."""
        with torch.no_grad():
            sync()
            start = time.perf_counter()
            position, rotation = unique_poses(metric.mapping, quadrature_points(straight_path(a, b, 17)))
            sync()
            poses = time.perf_counter()
            found = candidates(rows, position, rotation, args.ell + margin)
            sync()
        return dict(poses=poses - start, candidates=time.perf_counter() - poses, triples=int(len(found[0])))

    def run(metric, a, b, rows, **options):
        torch.cuda.reset_peak_memory_stats()
        sync()
        start = time.perf_counter()
        path, velocity, info = solve(rows, metric.mapping, a, b, args.ell, args.beta, **options)
        sync()
        seconds = time.perf_counter() - start
        hit = info['affected']
        n = int(hit.sum())
        record = dict(options=options, pairs=len(a), affected=n, seconds=seconds, seconds_per_affected=seconds / max(1, n),
                      seconds_per_pair=seconds / len(a), peak_bytes=torch.cuda.max_memory_allocated(),
                      unverified=int(info['unverified'].sum()), rounds=summary(info['rounds'][hit].cpu().numpy()) if n else None,
                      triples=summary(info['triples'][hit].cpu().numpy()) if n else None,
                      iterations=summary(info['iterations'][hit].cpu().numpy()) if n else None,
                      evaluations=summary(info['evaluations'][hit].cpu().numpy()) if n else None,
                      status=[int((info['status'][hit] == i).sum()) for i in range(5)],
                      winner=[int((info['winner'][hit] == i).sum()) for i in range(2)],
                      energy=summary(info['energy'].cpu().numpy()), straight_energy=summary(info['straight_energy'].cpu().numpy()))
        return path, velocity, info, record

    # 1. the 32 windows of the earlier cost run.
    ids = np.random.default_rng(902).choice(len(data.rows), 32, replace=False)
    metric, a, b, rows, build = prepare(ids)
    record = dict(build=build)
    long_path, long_velocity, long_info, long_record = run(metric, a, b, rows, max_iterations=400, relative_tolerance=1e-7, gradient_tolerance=1e-6)
    record['long'] = long_record
    print('LONG', json.dumps(long_record), flush=True)
    path, velocity, info, record['default'] = run(metric, a, b, rows)
    print('DEFAULT', json.dumps(record['default']), flush=True)
    hit = torch.where(long_info['affected'])[0]
    if args.fine and len(hit):
        # One evaluation of the reference objective on the fast solutions' optimised knots is not available after
        # re-parameterisation, so compare energies of the returned (re-parameterised) paths with both evaluators.
        with torch.no_grad():
            reference = metric.select(hit)
            line = straight_path(a[hit], b[hit], 17)
            chosen = rows.select(hit)
            mapping = metric.mapping.select(hit)
            values = []
            for name, points in (('straight', line), ('solution', long_path[hit])):
                position, rotation = unique_poses(mapping, quadrature_points(points))
                triple = candidates(chosen, position, rotation, args.ell)[:4]
                fast = FastMetric(mapping, FlatScene.build(chosen, *triple), args.ell, args.beta).energy(points)[0]
                slow = torch.cat([reference.select(torch.tensor([i], device=hit.device)).energy(points[i:i + 1]) for i in range(len(hit))])
                values.append(dict(name=name, max_relative=float(((fast - slow) / slow).abs().max()), fast=fast.tolist(), reference=slow.tolist()))
        record['against_reference_metric'] = values
        print('REFERENCE', json.dumps([dict(name=v['name'], max_relative=v['max_relative']) for v in values]), flush=True)
    result['first'] = record
    write_json(OUT / 'first.json', result)

    # 2. more windows: one setting at a time.
    ids = np.random.default_rng(907).choice(len(data.rows), args.count, replace=False)
    metric, a, b, rows, build = prepare(ids)
    second = dict(build=build, screening={str(m): stages(metric, a, b, rows, m) for m in (.01, .03)})
    print('BUILD', json.dumps(build), json.dumps(second['screening']), flush=True)
    long_path, _, long_info, record = run(metric, a, b, rows, max_iterations=300, relative_tolerance=1e-7, gradient_tolerance=1e-6)
    second['long'] = record
    print('LONG', json.dumps(record), flush=True)
    hit = long_info['affected']
    line = straight_path(a, b, 17)
    signal = Product.norm2(Product.log(line, long_path)).sqrt()[hit]
    trials = [dict(), dict(margin=.02), dict(margin=.01), dict(relative_tolerance=1e-3), dict(relative_tolerance=1e-3, max_iterations=20),
              dict(step_limit=2.), dict(step_limit=8.), dict(preconditioned=False), dict(history_size=16), dict(starts=1), dict(knots=9)]
    second['trials'] = []
    for options in trials:
        if time.perf_counter() > deadline - 20:
            break
        path, velocity, info, record = run(metric, a, b, rows, **options)
        if options.get('knots', 17) == 17:
            error = Product.norm2(Product.log(long_path, path)).sqrt()[hit]
            record['node_error_over_signal'] = float((error.square().sum() / signal.square().sum()).sqrt())
            record['node_error_over_signal_per_pair'] = summary((error.square().sum(1) / signal.square().sum(1).clamp_min(1e-12)).sqrt().cpu().numpy())
        ratio = (info['energy'] / long_info['energy'])[hit]
        record['energy_ratio_to_long'] = summary(ratio.cpu().numpy())
        second['trials'].append(record)
        print('TRIAL', json.dumps(record), flush=True)
    result['second'] = second
    result['wall_seconds'] = time.perf_counter() - started
    write_json(OUT / 'fast_benchmark.json', result)


if __name__ == '__main__':
    main()
