"""Measure official obstacle displacement under the settling command for the next 64 policy steps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from libero.libero import benchmark

from protocol import DUMMY, WAIT, NativeCollision, SUITES, make_env


def scenario(spec):
    suite_name, level, task_id, steps = spec
    suite = benchmark.get_benchmark_dict()[suite_name](safety_level=level)
    task = suite.get_task(task_id)
    states = suite.get_task_init_states(task_id)
    assert len(states) == 50
    env = make_env(task, render=False, seed=7)
    rows = []
    try:
        for trial, state in enumerate(states):
            env.reset()
            obs = env.set_init_state(state)
            for _ in range(WAIT):
                obs, *_ = env.step(DUMMY)
            native = NativeCollision(env.sim.model.joint_names, obs)
            for t in range(WAIT, WAIT + steps):
                obs, _, done, _ = env.step(DUMMY)
                native.sample(t, obs)
                if done:
                    break
            rows.append(dict(suite=suite_name, level=level, task_id=task_id, trial=trial, steps=t-WAIT+1,
                             success=bool(done), native=native.result(done)))
    finally:
        env.close()
    print('CHECKED', suite_name, level, task_id, flush=True)
    return rows


def key(r):
    return r['suite'], r['level'], r['task_id'], r['trial']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_index', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    specs = [(s,l,i,args.steps) for s in SUITES for l in ('I','II') for i in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for group in pool.map(scenario, specs) for r in group]
    assert len(rows) == len({key(r) for r in rows}) == 1600
    snapshots = json.loads(args.result_index.read_bytes())['models']
    comparison = {}
    for name, run in snapshots.items():
        records = {}
        for shard in run['shards']:
            path = Path(os.environ['AG_RUNS'])/shard/'outputs/evaluation.json'
            for row in json.loads(path.read_bytes())['rows']:
                assert key(row) not in records
                records[key(row)] = row['native']
        assert set(records) == {key(row) for row in rows}
        crossed, control, shared = 0, 0, 0
        errors = []
        for row in rows:
            recorded, held = records[key(row)], row['native']
            assert recorded['obstacle'] == held['obstacle']
            errors.append(float(np.max(np.abs(np.array(recorded['initial_position']) - held['initial_position']))))
            hit = recorded['first_step'] is not None and recorded['first_step'] < WAIT + args.steps
            crossed += hit
            control += held['collided']
            shared += hit and held['collided']
        comparison[name] = dict(policy=crossed, hold=control, both=shared, max_reference_abs_m=max(errors),
                                reference_within_1e_7_m=sum(e < 1e-7 for e in errors))
    with (Path(os.environ['AG_RUN_DIR'])/'outputs/control.json').open('x') as stream:
        json.dump(dict(steps=args.steps, comparison=comparison, rows=rows), stream, allow_nan=False)
    print('COMPLETE', comparison, flush=True)


if __name__ == '__main__':
    main()
