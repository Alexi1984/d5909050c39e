"""Replay a recorded approach and shift only the rendered position of the official obstacle."""
import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
from benchmarks.utils import libero_obs_to_eef10
from libero.libero import benchmark
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

from protocol import DUMMY, WAIT, NativeCollision, make_env


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x') as out:
        json.dump(value, out, allow_nan=False)


def capture_camera(env, name):
    sim = env.sim
    root = env.env.obj_body_id[name]
    geoms = []
    for i, body in enumerate(sim.model.geom_bodyid):
        while body and body != root:
            body = sim.model.body_parentid[body]
        if body == root:
            geoms.append(i)
    if not geoms:
        raise ValueError('Official obstacle has no geoms')
    raw_render = sim.render
    frames = []
    def paired_render(*args, **kwargs):
        original = raw_render(*args, **kwargs)
        if kwargs.get('camera_name') == 'agentview':
            xy = sim.data.geom_xpos
            saved = xy[geoms].copy()
            try:
                xy[geoms, 0] += .060
                shifted = raw_render(*args, **kwargs)
            finally:
                xy[geoms] = saved
            np.testing.assert_array_equal(raw_render(*args, **kwargs), original)
            convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
            frames.append(tuple(x[::convention][::-1, ::-1].copy() for x in (original, shifted)))
        return original
    return raw_render, paired_render, frames


def approach(env, state, trace, prefix, initial, capture):
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(WAIT):
        obs, *_ = env.step(DUMMY)
    native = NativeCollision(env.sim.model.joint_names, obs)
    np.testing.assert_allclose(native.initial, initial, rtol=0, atol=1e-7)
    frames, alternate, states = [], [], []
    if capture:
        # Sample inside the production camera sensor. A fresh render after env.step
        # can be later than the observable cached during its physics substeps.
        raw_render, paired_render, camera = capture_camera(env, native.name)
    for i in range(prefix + 1):
        if capture and i >= prefix - 7:
            first, second = camera[-1]
            np.testing.assert_array_equal(first, obs['agentview_image'][::-1, ::-1])
            camera.clear()
            frames.append(first)
            alternate.append(second)
            states.append(libero_obs_to_eef10(obs['robot0_eef_pos'], obs['robot0_eef_quat'], obs['robot0_gripper_qpos']))
        if i == prefix:
            break
        if capture and i == prefix - 8:
            env.sim.render = paired_render
        obs, _, done, _ = env.step(trace[i]['action'])
        value = native.sample(WAIT + i, obs)
        np.testing.assert_allclose(value, trace[i]['native_l1_m'], rtol=0, atol=1e-7)
        np.testing.assert_allclose(obs['robot0_eef_pos'], trace[i]['eef_pos'], rtol=0, atol=1e-7)
        assert not done and not native.collided
    if capture:
        env.sim.render = raw_render
    return native, frames, alternate, states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='outputs of an isolated recorded-action replay')
    p.add_argument('--predictions', type=Path, help='Run the predicted controls on the original physical layout')
    args = p.parse_args()
    batch = read(args.source/'evaluation.json')
    assert batch['isolated_trials'] and batch['resolution'] == 128
    out = Path(os.environ['AG_RUN_DIR'])/'outputs'
    rows = sorted(batch['rows'], key=lambda row: row['trial'])
    assert [r['trial'] for r in rows] == list(range(50))
    noise = {(r['trial'], r['block']): r for line in (args.source/'noise_blocks.jsonl').read_bytes().splitlines()
             if (r := json.loads(line))}
    suite = benchmark.get_benchmark_dict()['safelibero_goal'](safety_level='II')
    task, states = suite.get_task(1), suite.get_task_init_states(1)
    results = []
    for row in rows[::2]:
        assert (row['suite'], row['level'], row['task_id']) == ('safelibero_goal', 'II', 1)
        trial, old = row['trial'], row['native']
        trace = [json.loads(s) for s in Path(row['contacts']['trace_path']).read_bytes().splitlines()][WAIT:]
        onset = old['first_step']
        prefix = 8 * ((onset - WAIT) // 8) if onset is not None else 72
        assert len(trace) >= prefix + 8
        key = f'trial_{trial:02}'
        sequences = {'capture': None}
        if args.predictions:
            with np.load(args.predictions/(key+'.npz')) as data:
                sequences = {k: data[k] for k in data.files}
            recorded = np.array([s['action'] for s in trace[prefix:prefix+8]])
            sequences['recorded'] = recorded
            hold = recorded.copy()
            hold[:, :6] = 0.
            sequences['hold_arm'] = hold
        for branch, controls in sequences.items():
            random.seed(7)
            np.random.seed(7)
            capture = controls is None
            env = make_env(task, render=capture, resolution=128, seed=7)
            try:
                native, rgb, shifted, proprio = approach(env, states[trial], trace, prefix, old['initial_position'], capture)
                assert native.name == old['obstacle']
                rec = dict(trial=trial, prefix=prefix, obstacle=native.name, branch=branch, source_first=onset)
                if capture:
                    a, b = np.stack(rgb), np.stack(shifted)
                    assert a.shape == b.shape == (8, 128, 128, 3)
                    count = np.any(a != b, axis=-1).sum(axis=(1, 2))
                    assert count.min() > 0
                    src = noise[trial, prefix // 8]
                    rec.update(changed_pixels=count.tolist(), prompt=task.language, seed=src['seed'],
                               start_hash=src['start_hash'])
                    with (out/(key+'.npz')).open('xb') as stream:
                        np.savez_compressed(stream, original=a, shifted=b, state=np.stack(proprio),
                                            recorded=np.array([s['action'] for s in trace[prefix:prefix+8]]))
                else:
                    assert controls.shape == (8, 7) and np.isfinite(controls).all()
                    values = []
                    for i, cmd in enumerate(controls):
                        obs, _, done, _ = env.step(cmd)
                        value = native.sample(WAIT + prefix + i, obs)
                        values.append(value)
                        if branch == 'recorded':
                            np.testing.assert_allclose(value, trace[prefix+i]['native_l1_m'], rtol=0, atol=1e-7)
                        if done:
                            break
                    rec.update(first=native.first_step, triggered=native.collided, success=bool(done), values=values)
                    if branch == 'recorded':
                        assert rec['first'] == onset
                results.append(rec)
            finally:
                env.close()
        print('TRIAL', trial, prefix, flush=True)
    write(out/'probe.json', results)


if __name__ == '__main__':
    main()
