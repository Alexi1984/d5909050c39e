"""Exact MuJoCo distances at random end-effector poses of exported frames (simulator environment, no torch).

For each task a few demonstration frames are restored from their sidecar states. The gripper (with whatever it holds) is placed at
the context pose and at perturbed poses, and the exact minimum distance to the obstacles is recorded. Compared by audit_export.py.
"""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from common import OUT, make_env, load_demo
from l2_native import build_native
from scene import MetricGeometry


def job(arguments):
    root, task, episodes, first, per_episode, perturbations = arguments
    root = Path(root)
    rng = np.random.default_rng(1000 + task)
    path = Path(episodes[0]['official_hdf5'])
    rows = []
    with h5py.File(path, 'r') as handle:
        env = make_env(handle['data'], path.parent.name, path.name)
        for episode in episodes:
            load_demo(env, handle['data'][episode['demo']])
            with np.load(root / episode['sidecar'], allow_pickle=False) as side:
                states = side['sim_state']
            for t in sorted(rng.choice(len(states), min(per_episode, len(states)), replace=False)):
                env.sim.set_state_from_flattened(states[t])
                env.sim.forward()
                geometry = MetricGeometry(env, path.name)
                geometry.context()
                p0, r0 = geometry.p0.copy(), geometry.r0.copy()
                held = sorted(geometry.held)
                for k in range(perturbations + 1):
                    if k == 0:
                        p, r = p0, r0
                    else:
                        p = p0 + rng.normal(size=3) * [.02, .02, .015]
                        r = Rotation.from_rotvec(rng.normal(size=3) * .12).as_matrix() @ r0
                    rows.append(dict(task=task, frame=first[episode['episode_index']] + int(t), t=int(t), episode=episode['episode_index'],
                                     position=p.tolist(), rotation=r.ravel().tolist(), exact=float(geometry.exact(p[None], r[None])), held=len(held)))
                    if k == 0:
                        geometry.context()           # exact() moves and restores the scene
            print('EXACT_TASK', task, episode['demo'], len(rows), flush=True)
        env.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--per-episode', type=int, default=2)
    p.add_argument('--episodes', type=int, default=6)
    p.add_argument('--perturbations', type=int, default=4)
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    root = Path(args.dataset)
    manifest = json.loads((root / 'meta/scene_index.json').read_text())
    episodes = sorted(manifest['episodes'], key=lambda e: e['episode_index'])
    starts = np.cumsum([0] + [e['length'] for e in episodes])
    first = {e['episode_index']: int(s) for e, s in zip(episodes, starts)}
    build_native()
    jobs = []
    for task in sorted({e['task_index'] for e in episodes}):
        chosen = [e for e in episodes if e['task_index'] == task]
        rng = np.random.default_rng(77 + task)
        chosen = [chosen[i] for i in sorted(rng.choice(len(chosen), min(args.episodes, len(chosen)), replace=False))]
        jobs.append((str(root), task, chosen, first, args.per_episode, args.perturbations))
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]
    with (OUT / 'exact.json').open('x') as handle:
        json.dump(rows, handle)
    print('EXACT_OK', len(rows), time.perf_counter() - start, flush=True)


if __name__ == '__main__':
    main()
