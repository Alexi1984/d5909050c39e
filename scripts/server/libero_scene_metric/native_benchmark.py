"""CPU kernel on real windows: seconds per window, effort statistics and agreement with fast.solve (CPU, no label files).

Single process first (one core), then the same windows over several processes to measure the throughput of the machine.
"""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import time

import numpy as np
import torch

from batch import Windows
from common import OUT, write_json
from summaries import summary
from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.fast import Atlas, Rows, solve

STATE = {}


def prepare(args):
    data = Windows(args.source, sdf_cache=args.sdf_cache, moving_mm=args.moving_mm)
    ids = np.random.default_rng(911).choice(len(data.rows), args.windows, replace=False)
    metric, a, b, *_ = data.load(ids, 'cpu', args.ell, args.beta)
    atlas = Atlas(metric.scene.assets, 'cpu')
    rows = Rows.from_scene(metric.scene, atlas)
    STATE.update(atlas=atlas, rows=rows, metric=metric, a=a.numpy(), b=b.numpy(), geometry=native.RowGeometry(rows), mapping=native.mapping_of(metric.mapping))
    STATE['solver'] = native.Solver(args.library, atlas)
    STATE['options'] = native.Options(max_iterations=args.max_iterations, ell=args.ell, beta=args.beta, delta=args.delta, kappa=args.kappa,
                                      relative_tolerance=args.relative_tolerance, stall=args.stall)


def one(index):
    s = STATE
    start = time.perf_counter()
    points, info = native.solve(s['solver'], s['geometry'], index, s['mapping'], s['options'], s['a'][index:index + 1], s['b'][index:index + 1])
    return index, time.perf_counter() - start, {k: float(v[0]) for k, v in info.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--sdf-cache', required=True)
    p.add_argument('--moving-mm', type=int, default=25)
    p.add_argument('--windows', type=int, default=256)
    p.add_argument('--compare', type=int, default=0, help='number of affected windows also solved by fast.solve')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--max-iterations', type=int, default=60)
    p.add_argument('--relative-tolerance', type=float, default=1e-4)
    p.add_argument('--stall', type=int, default=3)
    p.add_argument('--delta', type=float, default=.004)
    p.add_argument('--kappa', type=float, default=1.5)
    p.add_argument('--ell', type=float, default=.02)
    p.add_argument('--beta', type=float, default=39.785163964294284)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.library = str(native.build(OUT))
    start = time.perf_counter()
    prepare(args)
    print('LOADED', round(time.perf_counter() - start, 1), flush=True)
    serial = [one(i) for i in range(args.windows)]
    affected = [r for r in serial if r[2]['affected']]
    free = [r for r in serial if not r[2]['affected']]
    result = dict(args=vars(args), affected=len(affected), windows=args.windows,
                  seconds_affected=summary(np.array([r[1] for r in affected])), seconds_free=summary(np.array([r[1] for r in free])),
                  evaluations=summary(np.array([r[2]['evaluations'] for r in affected])), iterations=summary(np.array([r[2]['iterations'] for r in affected])),
                  builds=summary(np.array([r[2]['builds'] for r in affected])), queries=summary(np.array([r[2]['queries'] for r in affected])),
                  status={str(k): int(sum(r[2]['status'] == k for r in affected)) for k in range(5)},
                  unverified=float(sum(r[2]['unverified'] for r in affected)), rounds=summary(np.array([r[2]['rounds'] for r in affected])),
                  gap=summary(np.array([r[2]['gap'] for r in affected])),
                  energies=[r[2]['energy'] for r in serial], affected_flags=[r[2]['affected'] for r in serial])
    for name in ('cluster_queries', 'sphere_queries', 'collect_seconds'):
        result[name] = summary(np.array([r[2][name] for r in affected]))
    for name in ('seconds_affected', 'seconds_free', 'evaluations', 'iterations', 'builds', 'queries', 'cluster_queries', 'sphere_queries', 'collect_seconds', 'rounds'):
        print(name, result[name], flush=True)
    print('status', result['status'], 'unverified', result['unverified'], 'affected', len(affected), 'of', args.windows, flush=True)
    if args.compare:
        ids = torch.tensor([r[0] for r in affected[:args.compare]])
        start = time.perf_counter()
        s = STATE
        points, velocities, info = solve(s['rows'].select(ids), s['metric'].mapping.select(ids), torch.as_tensor(s['a'][ids.numpy()]), torch.as_tensor(s['b'][ids.numpy()]),
                                         args.ell, args.beta, max_iterations=args.max_iterations)
        result['torch_seconds_per_window'] = (time.perf_counter() - start) / len(ids)
        ours = np.array([r[2]['energy'] for r in affected[:args.compare]])
        torch_energy = info['energy'].numpy()
        result['ratio_native_to_torch'] = summary(ours / torch_energy)
        result['torch_energy'] = torch_energy.tolist()
        result['native_energy'] = ours.tolist()
        print('RATIO native/torch', result['ratio_native_to_torch'], 'torch s/window', result['torch_seconds_per_window'], flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(one, range(args.windows), chunksize=4))
    result['parallel_seconds'] = time.perf_counter() - start
    result['parallel_windows_per_second'] = args.windows / result['parallel_seconds']
    print('PARALLEL', args.workers, 'workers', result['parallel_seconds'], 's', result['parallel_windows_per_second'], 'windows/s', flush=True)
    write_json(OUT / 'native_benchmark.json', result)


if __name__ == '__main__':
    main()
