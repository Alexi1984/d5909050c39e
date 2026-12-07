"""Effect of the argument-order fix in native/geodesic.cpp collect() on stored conformal labels, full or arm-only.

Before the fix collect() called lower_bound(L, leaf_distance(L, local, nullptr, &depth), depth, rho). C++17 does not order the
two arguments. If `depth` is read first, a grid element's bound uses a depth that is not the current query's and can take rho
where 2*rho is needed (test_native.py: the hand straddling a grid face, and a cluster that follows a deeper one).

1. compile: the label run's source and the fixed source with the production command plus -Wall -Wextra; the label run's source
   again with the production command, compared byte for byte with its library; a probe of the call shape, same compiler and flags.
2. fixed: every chunk of the label run re-solved by make_labels.work with the fixed library and compared bit for bit.
3. control: random chunks and every differing chunk, re-solved in a fresh process that loads only the label run's library. Its
   chunks are compared with the stored ones, and its outputs and search counters with those of the fixed library.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import bootstrap
import numpy as np

import make_labels
from common import OUT, write_json
from f7vt25v5.libero_scene_metric import native

COMMAND = ('c++', '-std=c++17', '-shared', '-fPIC', '-O3', '-march=native')          # native.build
OUTPUTS = ('affected', 'gap', 'straight_energy', 'energy', 'gradient', 'iterations', 'evaluations', 'status', 'winner', 'rounds',
           'unverified')
COUNTERS = ('builds', 'queries', 'cluster_queries', 'sphere_queries')
SEED = 42
PROBE = r'''#include <cstdio>
struct Leaf { int kind; };
// collect() before the fix: leaf_distance writes 1 into depth, the earlier query left 7, and rho is 3.
inline double leaf_distance(const Leaf& L, double* depth) { if (depth) *depth = L.kind < 0 ? 1. : 1e300; return 2.; }
inline double lower_bound(const Leaf& L, double value, double depth, double rho) {
    if (L.kind >= 0) return value - rho;
    return value - (depth >= rho ? rho : 2 * rho);
}
int main(int argc, char**) {
    Leaf L{argc > 5 ? 0 : -1};
    double depth = argc > 5 ? 0. : 7.;
    double value = lower_bound(L, leaf_distance(L, &depth), depth, 3.);
    std::printf("%s\n", value == -1. ? "stale: depth read before leaf_distance" : value == -4. ? "fresh: leaf_distance first" : "other");
    return 0;
}
'''


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(x):
    x = float(x)
    return x if math.isfinite(x) else str(x)


def run(command):
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f'{command}: {done.stderr}')
    return done


def compile_checks(source, library, folder):
    folder.mkdir()
    report = dict(compiler=run(['c++', '--version']).stdout.splitlines()[0], command=' '.join(COMMAND), production_source=str(source),
                  production_source_sha256=sha256(source), fixed_source_sha256=sha256(native.SOURCE))
    for name, path in (('production', source), ('fixed', native.SOURCE)):
        lines = run([*COMMAND, '-Wall', '-Wextra', path, '-o', folder / f'{name}-warnings.so']).stderr.splitlines()
        report[f'{name}_warnings'] = lines
        report[f'{name}_depth_warnings'] = [line for line in lines if 'depth' in line and 'uninit' in line]
    rebuilt = folder / 'production-rebuilt.so'
    run([*COMMAND, source, '-o', rebuilt])
    report.update(production_library_sha256=sha256(library), rebuilt_sha256=sha256(rebuilt))
    report['rebuilt_identical'] = report['production_library_sha256'] == report['rebuilt_sha256']
    (folder / 'probe.cpp').write_text(PROBE)
    run(['c++', '-std=c++17', '-O3', '-march=native', folder / 'probe.cpp', '-o', folder / 'probe'])
    report['probe'] = run([folder / 'probe']).stdout.strip()
    return report


def differing_pairs(new, old):
    """Per (window, draw): the fields whose float32 bits differ, the affected flags, and the largest change of a stored point."""
    if not np.array_equal(new['windows'], old['windows']):
        raise ValueError('Chunks cover other windows')
    fields = {name: new[name].view(np.uint32) != old[name].view(np.uint32) for name in make_labels.FIELDS}
    hit_new, hit_old = new['slot'] >= 0, old['slot'] >= 0
    moved = np.zeros(hit_new.shape, bool)
    change = np.zeros(hit_new.shape)
    for i, d in zip(*np.nonzero(hit_new & hit_old)):
        a, b = new['points'][new['slot'][i, d]], old['points'][old['slot'][i, d]]
        moved[i, d] = bool(np.any(a.view(np.uint32) != b.view(np.uint32)))
        change[i, d] = float(np.abs(a.astype(np.float64) - b).max())
    differ = np.logical_or.reduce([*fields.values(), hit_new != hit_old, moved])
    return [dict(window=int(new['windows'][i]), draw=int(d), fields=[name for name, x in fields.items() if x[i, d]],
                 affected=[bool(hit_old[i, d]), bool(hit_new[i, d])], points_differ=bool(moved[i, d]),
                 point_change=number(change[i, d]) if hit_new[i, d] and hit_old[i, d] else None,
                 **{name: [number(old[name][i, d]), number(new[name][i, d])] for name in ('gap', 'straight_energy', 'energy', 'status')})
            for i, d in zip(*np.nonzero(differ))]


def run_chunk(job):
    """make_labels.work on one stored chunk; its file is compared with the stored file. Keeps every solver call if asked."""
    lo, hi, keep = job
    state = make_labels.STATE
    solve, calls = state['solve'], []

    def recorded(*args):
        points, info = solve(*args)
        calls.append((np.stack([info[name] for name in native.INFO], 1), [hashlib.sha256(p.tobytes()).hexdigest() for p in points]))
        return points, info

    state['solve'] = recorded
    try:
        make_labels.work((lo, hi))
    finally:
        state['solve'] = solve
    mine = make_labels.chunk_file(lo, hi)
    with np.load(mine) as a, np.load(state['labels'] / 'chunks' / mine.name) as b:
        new, old = {k: a[k] for k in a.files}, {k: b[k] for k in b.files}
    mine.unlink()
    same = new.keys() == old.keys() and all(new[k].dtype == old[k].dtype and new[k].shape == old[k].shape
                                           and new[k].tobytes() == old[k].tobytes() for k in old)
    out = dict(lo=lo, hi=hi, same=bool(same), pairs_total=int(new['slot'].size), pairs=[] if same else differing_pairs(new, old))
    if keep:
        out.update(info=np.stack([c[0] for c in calls]), digest=np.array([c[1] for c in calls]))
    return out


def pool_map(jobs, workers, label):
    results, began = [], time.perf_counter()
    if not jobs:
        return results
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
        futures = [pool.submit(run_chunk, job) for job in jobs]
        for n, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if n % 100 == 0 or n == len(jobs):
                print(label, n, len(jobs), 'differing_chunks', sum(not r['same'] for r in results), 'seconds',
                      round(time.perf_counter() - began), flush=True)
    return sorted(results, key=lambda r: r['lo'])


def save_kept(path, results):
    np.savez(path, **{f'{r["lo"]}_{key}': r[key] for r in results if 'info' in r for key in ('info', 'digest')})


def load_kept(path):
    with np.load(path) as z:
        starts = sorted({int(k.split('_')[0]) for k in z.files})
        return {lo: dict(info=z[f'{lo}_info'], digest=z[f'{lo}_digest']) for lo in starts}


def compare_libraries(fixed, production):
    """Same chunks solved by both libraries: pairs whose points, outputs or search counters differ."""
    if fixed.keys() != production.keys():
        raise ValueError('Different control chunks')
    column = {name: native.INFO.index(name) for name in native.INFO}
    pairs = points = outputs = 0
    counters = {name: dict(pairs_differ=0, fixed_more=0, fixed_fewer=0, sum_fixed=0, sum_production=0) for name in COUNTERS}
    examples = []
    for lo in sorted(fixed):
        a, b = fixed[lo], production[lo]
        pairs += a['digest'].size
        points += int((a['digest'] != b['digest']).sum())
        pick = [column[n] for n in OUTPUTS]
        moved = (a['info'][..., pick].view(np.uint64) != b['info'][..., pick].view(np.uint64)).any(-1)
        outputs += int(moved.sum())
        for name in COUNTERS:
            x, y = a['info'][..., column[name]], b['info'][..., column[name]]
            c = counters[name]
            c['pairs_differ'] += int((x != y).sum())
            c['fixed_more'] += int((x > y).sum())
            c['fixed_fewer'] += int((x < y).sum())
            c['sum_fixed'] += float(x.sum())
            c['sum_production'] += float(y.sum())
        for i, d in zip(*np.nonzero(moved | (a['digest'] != b['digest']))):
            if len(examples) < 200:
                examples.append(dict(window=lo + int(i), draw=int(d), **{n: [number(b['info'][i, d, column[n]]), number(a['info'][i, d, column[n]])]
                                                                         for n in OUTPUTS + COUNTERS}))
    return dict(chunks=len(fixed), pairs=pairs, points_differ=points, outputs_differ=outputs, counters=counters,
                examples_production_then_fixed=examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels', type=Path, help='outputs directory of the label run')
    p.add_argument('--production-library', type=Path, required=True, help='geodesic.so of the label run')
    p.add_argument('--production-source', type=Path, help='the geodesic.cpp it was built from (phase fixed)')
    p.add_argument('--phase', choices=('fixed', 'production'), default='fixed')
    p.add_argument('--chunks', type=Path, help='phase production: JSON list of the chunk starts to re-solve')
    p.add_argument('--control-chunks', type=int, default=50)
    p.add_argument('--first-chunks', type=int, default=0, help='only the first n chunks (smoke test)')
    p.add_argument('--workers', type=int, default=40)
    args = p.parse_args()
    began = time.perf_counter()
    settings = json.loads((args.labels / 'settings.json').read_text())
    settings.setdefault('scene_dofs', 'full')            # label runs older than both options stored neither (as make_labels.reuse_chunks)
    settings.setdefault('metric_form', 'conformal')
    if settings['metric_form'] != 'conformal' or settings['scene_dofs'] not in ('full', 'arm'):
        raise ValueError('This audit covers conformal labels, full or arm-only')
    if args.phase == 'fixed' and args.production_source is None:
        p.error('--production-source is required in phase fixed')
    if args.phase == 'production' and args.chunks is None:
        p.error('--chunks is required in phase production')
    run_compile = None
    if args.phase == 'fixed':
        run_compile = compile_checks(args.production_source, args.production_library, OUT / 'compile')
        write_json(OUT / 'compile.json', run_compile)
        print('COMPILE probe', run_compile['probe'], 'production_depth_warnings', len(run_compile['production_depth_warnings']),
              'fixed_depth_warnings', len(run_compile['fixed_depth_warnings']), 'rebuilt_identical', run_compile['rebuilt_identical'], flush=True)
    make_labels.setup(argparse.Namespace(**settings), library=args.production_library if args.phase == 'production' else None)
    library = args.production_library if args.phase == 'production' else OUT / 'geodesic.so'       # make_labels.setup builds into OUT
    scratch = Path(tempfile.mkdtemp(prefix='ag-screening-'))
    (scratch / 'chunks').mkdir()
    make_labels.STATE.update(out=scratch, labels=args.labels)
    total = len(make_labels.STATE['inputs'])
    jobs = [(lo, min(lo + settings['chunk'], total)) for lo in range(0, total, settings['chunk'])]
    if sorted(f.name for f in (args.labels / 'chunks').glob('*.npz')) != [make_labels.chunk_file(*j).name for j in jobs]:
        raise ValueError('Stored chunks differ from the jobs of the label run')
    try:
        if args.phase == 'production':
            wanted = set(json.loads(args.chunks.read_text()))
            results = pool_map([(lo, hi, True) for lo, hi in jobs if lo in wanted], args.workers, 'PRODUCTION')
            save_kept(OUT / 'production_control.npz', results)
            write_json(OUT / 'production_chunks.json', [dict(lo=r['lo'], hi=r['hi'], same=r['same'], pairs=r['pairs']) for r in results])
            return
        todo = jobs[:args.first_chunks] if args.first_chunks else jobs
        rng = np.random.default_rng(SEED)
        control = {todo[int(k)][0] for k in rng.choice(len(todo), min(args.control_chunks, len(todo)), replace=False)}
        results = pool_map([(lo, hi, lo in control) for lo, hi in todo], args.workers, 'FIXED')
        differing_starts = {r['lo'] for r in results if not r['same']}
        rerun = [(r['lo'], r['hi'], True) for r in results if r['lo'] in differing_starts - control]
        kept = [r for r in results if 'info' in r] + pool_map(rerun, args.workers, 'FIXED_KEEP')
        save_kept(OUT / 'fixed_control.npz', kept)
        starts = sorted(r['lo'] for r in kept)
        write_json(OUT / 'control_chunks.json', starts)
        differing = [pair for r in results for pair in r['pairs']]
        write_json(OUT / 'fixed_differences.json', differing)
        subprocess.run([sys.executable, '-u', __file__, str(args.labels), '--phase', 'production', '--production-library',
                        str(args.production_library), '--chunks', str(OUT / 'control_chunks.json'), '--workers', str(args.workers)], check=True)
        production = json.loads((OUT / 'production_chunks.json').read_text())
        libraries = compare_libraries(load_kept(OUT / 'fixed_control.npz'), load_kept(OUT / 'production_control.npz'))
        summary = dict(
            labels=str(args.labels), settings=settings, production_library=str(args.production_library),
            production_library_sha256=sha256(args.production_library),
            fixed_library=str(library), fixed_library_sha256=sha256(library), fixed_source_sha256=sha256(native.SOURCE),
            compile=dict(probe=run_compile['probe'], production_depth_warnings=run_compile['production_depth_warnings'],
                         fixed_depth_warnings=run_compile['fixed_depth_warnings'], rebuilt_identical=run_compile['rebuilt_identical']),
            fixed=dict(chunks=len(results), pairs=sum(r['pairs_total'] for r in results), chunks_identical=sum(r['same'] for r in results),
                       pairs_differing=len(differing), affected_changed=sum(d['affected'][0] != d['affected'][1] for d in differing),
                       points_differ=sum(d['points_differ'] for d in differing)),
            control=dict(chunks=len(production), production_identical_to_stored=sum(r['same'] for r in production),
                         production_differing_pairs=sum(len(r['pairs']) for r in production), random_chunks=len(control),
                         differing_chunks=len(differing_starts), libraries=libraries),
            seconds=round(time.perf_counter() - began))
        write_json(OUT / 'summary.json', summary)
        print('SUMMARY', json.dumps({k: summary[k] for k in ('fixed', 'compile')}), flush=True)
        print('CONTROL', json.dumps({k: v for k, v in summary['control'].items() if k != 'libraries'}),
              json.dumps({k: v for k, v in libraries.items() if k != 'examples_production_then_fixed'}), flush=True)
    finally:
        shutil.rmtree(scratch)


if __name__ == '__main__':
    main()
