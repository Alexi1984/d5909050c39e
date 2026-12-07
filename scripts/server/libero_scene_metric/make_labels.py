"""Scene-geodesic labels of every training window and noise draw of a dataset (CPU only, many processes).

For window w and draw d the start is the production A2A source (history plus noise) with the seed labels.label_seed(w, d) and the end
is the encoded achieved motion of the next eight steps. The straight path is kept when it stays at least ell away from the obstacles;
otherwise native/geodesic.cpp optimizes the chosen scene metric. Files: labels.py.
"""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch

from common import OUT, write_json
from summaries import summary
from window_inputs import Inputs
from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.fast import solve as torch_solve
from f7vt25v5.libero_scene_metric.labels import encode_points, label_seed, statistics_digest
from f7vt25v5.libero_scene_metric.manifold import Product, from_eef10, pack
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping, sample_history_state
from f7vt25v5.libero_scene_metric.paths import reparameterize
from f7vt25v5.libero_scene_metric.store import GeometryStore

STATE = {}
FIELDS = ('affected', 'gap', 'straight_energy', 'energy', 'gradient', 'iterations', 'status', 'unverified')


def solver_options(args):
    return native.Options(knots=args.knots, ell=args.ell, beta=args.beta, max_iterations=args.max_iterations,
                          relative_tolerance=args.relative_tolerance, stall=args.stall, starts=args.starts,
                          kappa=args.kappa, delta=args.delta, form=args.metric_form)


def setup(args, library=None):
    """`library`: an already compiled geodesic.so (audits of earlier builds); by default the kernel is compiled into OUT."""
    torch.set_num_threads(1)
    inputs = Inputs(args.dataset)
    store = GeometryStore(args.geometry, args.assets, 'cpu', torch.float32)
    if store.start[-1] != inputs.frames:
        raise ValueError('Geometry frames differ from dataset rows')
    scale = inputs.scale
    library = native.build(OUT) if library is None else library
    options = solver_options(args)
    solve = native.solve_arm if args.scene_dofs == 'arm' else native.solve
    STATE.update(inputs=inputs, store=store, solver=native.Solver(library, store.atlas), solve=solve, options=options, scale=scale, draws=args.draws, out=OUT,
                 command=scale.raw['command_rotvec'], ell=args.ell, args=args)


def mapping_of(positions, rotations):
    scale = STATE['scale']
    return native.mapping_arrays(positions, rotations, scale.md_low, scale.md_span, scale.act_low[3:], scale.act_span[3:])


def starts(history, windows, draws, command):
    """a0 [len(windows), draws, 8, 13] of the windows with the given histories (n,8,10)."""
    out = np.empty((len(windows), draws, 8, 13))
    for i, w in enumerate(windows):
        h = torch.from_numpy(history[i])[None]
        for d in range(draws):
            state = sample_history_state(h, command, label_seed(w, d))
            out[i, d] = pack(*(v.double() for v in state))[0].numpy()
    return out


def prepare(windows):
    """Inputs of a set of windows: geometry, mapping, starts and ends, in the arrays used by native.solve."""
    history, z1, frames = STATE['inputs'].batch(windows)
    rows, position, rotation = STATE['store'].rows(frames)
    geometry = native.RowGeometry(rows)
    mapping = mapping_of(position.numpy(), rotation.numpy())
    a1 = from_eef10(torch.from_numpy(z1)).numpy()
    return rows, geometry, mapping, starts(history, windows, STATE['draws'], STATE['command']), a1, position, rotation


def chunk_file(lo, hi):
    return STATE['out'] / 'chunks' / f'{lo:07d}-{hi:07d}.npz'


def work(job):
    lo, hi = job
    began = time.perf_counter()
    cpu_start = time.process_time()
    windows = np.arange(lo, hi)
    rows, geometry, mapping, a0, a1, position, rotation = prepare(windows)
    s, m = STATE, STATE['draws']
    values = {name: np.zeros((len(windows), m), np.float32) for name in FIELDS}
    slot = np.full((len(windows), m), -1, np.int32)
    pieces, count = [], 0
    for i in range(len(windows)):
        points, info = s['solve'](s['solver'], geometry, i, mapping, s['options'], a0[i], np.repeat(a1[i:i + 1], m, 0))
        if s['options'].form == 'pullback':
            valid = (np.isfinite(info['energy']) & np.isfinite(info['straight_energy']) &
                     (info['energy'] <= info['straight_energy'] * (1 + 1e-7) + 1e-10) &
                     (info['unverified'] == 0) & (info['status'] != 4))
            if not valid.all():
                raise ValueError(f"Invalid pullback solution at window {windows[i]}, draws {np.flatnonzero(~valid)}")
        for name in FIELDS:
            values[name][i] = info[name]
        hit = np.flatnonzero(info['affected'])
        if len(hit):
            path, _, _ = reparameterize(torch.from_numpy(points[hit]), Product())
            pieces.append(encode_points(path).float().numpy())
            slot[i, hit] = np.arange(count, count + len(hit))
            count += len(hit)
    points = np.concatenate(pieces) if pieces else np.empty((0, s['options'].knots, 8, 7), np.float32)
    path = chunk_file(lo, hi)
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, windows=windows, slot=slot, points=points, **values)
    tmp.rename(path)
    return dict(lo=lo, hi=hi, affected=int((slot >= 0).sum()), pairs=int(slot.size), unverified=int(values['unverified'].sum()),
                seconds=time.perf_counter() - began, cpu_seconds=time.process_time() - cpu_start)


def verify(args, count):
    """Random affected pairs re-solved by fast.solve (torch, independent code) on the same rows."""
    rng = np.random.default_rng(5)
    results, pullback = [], []
    total = len(STATE['inputs'])
    for w in rng.choice(total, min(400, total), replace=False):
        rows, geometry, mapping, a0, a1, position, rotation = prepare([int(w)])
        points, info = STATE['solve'](STATE['solver'], geometry, 0, mapping, STATE['options'], a0[0], np.repeat(a1[:1], STATE['draws'], 0))
        hit = np.flatnonzero(info['affected'])
        if not len(hit):
            continue
        d = int(hit[0])
        m = HistoryMapping.from_scale(STATE['scale'], position, rotation)
        one, end = torch.from_numpy(a0[0, d:d + 1]).clone(), torch.from_numpy(a1[:1]).clone()
        constant = 0.
        if args.scene_dofs == 'arm':
            altered_start, altered_end = a0[0, d:d + 1].copy(), a1[:1].copy()
            altered_start[..., 12], altered_end[..., 12] = 1., -1.
            alternate, stats = native.solve_arm(STATE['solver'], geometry, 0, mapping, STATE['options'], altered_start, altered_end)
            np.testing.assert_array_equal(points[d], alternate[0])
            assert bool(stats['affected'][0]) and not np.any(alternate[..., 12])
            constant = float((end[..., 12] - one[..., 12]).square().mean()) / 14
            one[..., 12] = end[..., 12] = 0.
        path, _, t = torch_solve(rows, m, one, end, args.ell, args.beta, form=args.metric_form,
                                 max_iterations=args.max_iterations, knots=args.knots)
        if args.scene_dofs == 'arm':
            assert bool(t['affected'][0]) and np.isfinite(t['energy'][0].item())
            np.testing.assert_allclose(info['straight_energy'][d], float(t['straight_energy'][0]) + constant, rtol=2e-5, atol=1e-8)
        if args.metric_form == 'pullback':
            from verify_pullback import check_directions, check_path
            error = check_path(rows, m, STATE['options'], points[d], info['energy'][d] - constant)
            directional = check_directions(STATE['solver'], geometry, mapping, STATE['options'], points[d])
            pullback.append(dict(window=int(w), draw=d, arm_energy_absolute_error=error, directions=directional))
        results.append((float(info['energy'][d]), float(t['energy'][0]) + constant, float(t['straight_energy'][0]) + constant, float(info['straight_energy'][d]), bool(t['affected'][0]), float(info['gap'][d])))
        if len(results) >= count:
            break
    if len(results) != count:
        raise ValueError(f'Only found {len(results)} affected pairs to verify, expected {count}')
    if pullback:
        write_json(OUT / 'pullback_audit.json', pullback)
    return results


RESULT_SETTINGS = ('dataset', 'geometry', 'assets', 'draws', 'ell', 'beta', 'knots', 'starts', 'max_iterations', 'relative_tolerance', 'stall',
                   'kappa', 'delta', 'chunk', 'scene_dofs', 'metric_form')


def settings_of(args):
    """The arguments that determine the content of a chunk file."""
    return {name: getattr(args, name) for name in RESULT_SETTINGS}


def reuse_chunks(args, jobs):
    """Link the finished chunks of an earlier run with the same settings; returns the jobs still to do."""
    source = Path(args.reuse)
    previous = json.loads((source / 'settings.json').read_text())
    previous.setdefault('scene_dofs', 'full')
    previous.setdefault('metric_form', 'conformal')
    if previous != json.loads(json.dumps(settings_of(args))):
        raise ValueError('The earlier run has other settings')
    todo = []
    for job in jobs:
        have = source / 'chunks' / chunk_file(*job).name
        if have.is_file():
            chunk_file(*job).hardlink_to(have)
        else:
            todo.append(job)
    return todo


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--geometry', required=True)
    p.add_argument('--assets', required=True)
    p.add_argument('--draws', type=int, default=10)
    p.add_argument('--metric-form', choices=('conformal', 'pullback'), default='conformal')
    p.add_argument('--scene-dofs', choices=('full', 'arm'),
                   help='Apply obstacle weighting to all directions, or just arm translations and rotations')
    p.add_argument('--ell', type=float, default=.02)
    p.add_argument('--beta', type=float, default=39.785163964294284)
    p.add_argument('--knots', type=int, default=17)
    p.add_argument('--starts', type=int, default=2)
    p.add_argument('--max-iterations', type=int, default=100)
    p.add_argument('--relative-tolerance', type=float, default=1e-5)
    p.add_argument('--stall', type=int, default=3)
    p.add_argument('--kappa', type=float, default=1.0)
    p.add_argument('--delta', type=float, default=.008)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--chunk', type=int, default=64)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--last', type=int, default=-1, help='-1: all windows')
    sample = p.add_mutually_exclusive_group()
    sample.add_argument('--sample', type=int, default=0, help='generate diagnostic labels only for these many random windows')
    sample.add_argument('--sample-chunks', type=int, default=0,
                        help='sample complete production chunks uniformly for timing and later reuse')
    p.add_argument('--verify', type=int, default=0)
    p.add_argument('--reuse', help='outputs directory of an earlier run with identical settings: its finished chunks are linked, not recomputed')
    args = p.parse_args()
    if args.scene_dofs is None:
        args.scene_dofs = 'arm' if args.metric_form == 'pullback' else 'full'
    if args.metric_form == 'pullback' and args.scene_dofs != 'arm':
        p.error('pullback labels use --scene-dofs arm to preserve the independent gripper path')
    (OUT / 'chunks').mkdir()
    write_json(OUT / 'settings.json', settings_of(args))
    start = time.perf_counter()
    setup(args)
    total = len(STATE['inputs'])
    print('SETUP', round(time.perf_counter() - start, 1), 'windows', total, 'frames', STATE['inputs'].frames, flush=True)
    if args.verify:
        for e in verify(args, args.verify):
            print('VERIFY native', round(e[0], 6), 'torch', round(e[1], 6), 'ratio', round(e[0] / e[1], 5), 'straight', round(e[2], 4), round(e[3], 4), 'affected', e[4], 'gap', round(e[5], 5), flush=True)
    last = total if args.last < 0 else min(args.last, total)
    if args.sample:
        rng = np.random.default_rng(7)
        chosen = np.sort(rng.choice(total, args.sample, replace=False))
        jobs = [(int(w), int(w) + 1) for w in chosen]
    else:
        jobs = [(lo, min(lo + args.chunk, last)) for lo in range(args.first, last, args.chunk)]
        if args.sample_chunks:
            chosen = np.random.default_rng(7).choice(len(jobs), args.sample_chunks, replace=False)
            jobs = [jobs[i] for i in sorted(chosen)]
    done, affected, pairs, unverified, slowest = 0, 0, 0, 0, 0.
    todo = reuse_chunks(args, jobs) if args.reuse else jobs
    print('JOBS', len(jobs), 'to compute', len(todo), flush=True)
    began = time.perf_counter()
    timings = []
    ctx = multiprocessing.get_context('fork')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for future in as_completed([pool.submit(work, job) for job in todo]):
            r = future.result()
            if args.sample_chunks:
                timings.append(r)
                print('TIMED_CHUNK', json.dumps(r), flush=True)
            done += 1
            affected, pairs, unverified = affected + r['affected'], pairs + r['pairs'], unverified + r['unverified']
            slowest = max(slowest, r['seconds'])
            if done % 50 == 0 or done == len(todo):
                rate = (time.perf_counter() - began) / done
                print('PROGRESS', done, len(todo), 'affected', affected, 'of', pairs, f'{affected / pairs:.4f}', 'unverified', unverified, 'slowest_chunk_s', round(slowest, 1),
                      'eta_s', round(rate * (len(todo) - done)), flush=True)
                slowest = 0.
    if args.sample_chunks:
        write_json(OUT / 'timing.json', dict(workers=args.workers, seconds=time.perf_counter() - began, chunks=timings))
    merge(args, total, last, jobs)
    print('LABELS_OK', round(time.perf_counter() - start, 1), 'affected', affected, 'pairs', pairs, '(computed here)', flush=True)


def merge(args, total, last, jobs):
    """Concatenate the chunk files into index.npy, points.npy and the statistics."""
    m, knots = args.draws, args.knots
    files = [chunk_file(*j) for j in jobs]
    windows = np.concatenate([np.arange(lo, hi) for lo, hi in jobs]) if jobs else np.zeros(0, int)
    n_points = 0
    stats = {name: [] for name in FIELDS}
    index = np.full((total, m), -1, np.int32)
    counts = []
    for f in files:
        with np.load(f) as z:
            counts.append(len(z['points']))
    n_points = sum(counts)
    store = np.lib.format.open_memmap(OUT / 'points.npy', mode='w+', dtype=np.float32, shape=(max(n_points, 1), knots, 8, 7)) if n_points else None
    at = 0
    sample = {name: [] for name in FIELDS}
    for (lo, hi), f in zip(jobs, files):
        with np.load(f) as z:
            slot = z['slot']
            p = z['points']
            if len(p):
                store[at:at + len(p)] = p
            mask = slot >= 0
            full = np.where(mask, slot + at, -1).astype(np.int32)
            index[z['windows']] = full
            at += len(p)
            for name in FIELDS:
                sample[name].append(z[name])
    if store is not None:
        store.flush()
    np.save(OUT / 'index.npy', index)
    values = {name: np.concatenate(v) for name, v in sample.items()}
    hit = values['affected'] > 0
    finite = np.isfinite(values['gap'])
    record = dict(complete=bool(not args.sample and not args.sample_chunks and args.first == 0 and last == total), rows=int(n_points), windows=int(total), draws=m,
                  pairs=int(hit.size), affected=int(hit.sum()), affected_fraction=float(hit.mean()),
                  unverified=int(values['unverified'].sum()), settings={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
                  statistics={name: statistics_digest(getattr(STATE['inputs'].ds, attr)) for name, attr in
                              (('command_rotvec', '_command_rotvec_stats'), ('measured_delta', '_measured_delta_stats'))},
                  seeds='sha256("{window}:{draw}")[:8] little-endian mod (2^63-1); window is the global training window index',
                  statuses={str(k): int((values['status'][hit] == k).sum()) for k in range(5)},
                  gap_affected_mm=summary(values['gap'][hit] * 1e3) if hit.any() else None,
                  energy_ratio=summary(values['energy'][hit] / np.maximum(values['straight_energy'][hit], 1e-9)) if hit.any() else None,
                  iterations=summary(values['iterations'][hit]) if hit.any() else None)
    write_json(OUT / 'manifest.json', record)


if __name__ == '__main__':
    main()
