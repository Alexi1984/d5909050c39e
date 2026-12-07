"""Replay paired eight-step proposals from the same official MuJoCo state and freshly reset controller."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import h5py
import numpy as np

from common import OUT, eef_pose, load_demo, make_env, write_json
from short_replay import reset_controller
from scripts.server.libero_data.window_scene import WindowSceneIndex
from scripts.server.libero_eval.contacts import ContactMonitor


def replay(env, task, saved_state, baseline, commands):
    env.sim.reset()
    env.sim.set_state_from_flattened(saved_state)
    env.sim.forward()
    np.testing.assert_allclose(env.sim.get_state().flatten(), saved_state, rtol=0, atol=1e-9)
    robot = env.robots[0]
    vars(robot.controller).update(deepcopy(baseline))
    env.timestep, env.done, env.cur_time = 0, False, float(saved_state[0])
    reset_controller(robot, env.sim)
    monitor = ContactMonitor(env, task)
    monitor.sample(0)
    positions = []
    for t, action in enumerate(commands, 1):
        env.step(action)
        # Match the post-step contact sampling used for policy evaluation.
        monitor.sample(t)
        positions.append(eef_pose(env)[0].copy())
    frames = monitor.episode.frames
    return dict(initial_hit=frames[0]['collided'], hit=any(f['collided'] for f in frames[1:]),
                max_depth_m=max(f['max_depth_m'] for f in frames[1:])), np.asarray(positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--commands', required=True, type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--windows', type=int, help='Replay the first N windows from the randomized source file')
    selection.add_argument('--end-disagreements', type=Path,
                           help='Use every window where the training geometry classifies the two final blocks differently')
    args = parser.parse_args()
    index = WindowSceneIndex(args.dataset)
    with np.load(args.commands, allow_pickle=False) as archive:
        names, windows, draws, commands = (archive[k] for k in ('names', 'windows', 'draws', 'commands'))
    assert commands.shape == (len(windows), len(names), 8, 7) and np.isfinite(commands).all()
    if args.windows is not None and not 1 <= args.windows <= len(windows):
        parser.error('--windows is outside the supplied command file')
    chosen = range(len(windows) if args.windows is None else args.windows)
    if args.end_disagreements:
        rows = json.loads(args.end_disagreements.read_bytes())['records']
        np.testing.assert_array_equal([(row['window'], row['draw']) for row in rows], np.column_stack((windows, draws)))
        chosen = [i for i, row in enumerate(rows) if row['a_end']['penetration'] != row['b_end']['penetration']]
    cases = defaultdict(list)
    for i in chosen:
        episode, t = index.locate(int(windows[i]))
        cases[episode['official_hdf5']].append((i, episode, t))
    result = []
    for filename, group in sorted(cases.items()):
        path = Path(filename)
        with h5py.File(path, 'r') as handle:
            env = make_env(handle['data'], path.parent.name, path.name)
            try:
                for i, ep, t in group:
                    demo = handle['data'][ep['demo']]
                    load_demo(env, demo)
                    # Observation k was recorded after command k. The dataset stores separate official clocks.
                    with np.load(Path(args.dataset) / ep['sidecar'], allow_pickle=False) as side:
                        state = demo['states'][int(side['sim_state_frame'][t])]
                        np.testing.assert_array_equal(state, side['sim_state'][t])
                        actions_at = side['action_frame'][t:t + 8]
                        observations_at = side['observation_frame'][t + 1:t + 9]
                    if len(actions_at) != 8 or len(observations_at) != 8:
                        raise ValueError(f'Window {windows[i]} lacks eight recorded future steps')
                    baseline = deepcopy({k: v for k, v in vars(env.robots[0].controller).items() if k != 'sim'})
                    official = demo['actions'][actions_at]
                    row = dict(window=int(windows[i]), draw=int(draws[i]), task=ep['task'])
                    results = {}
                    for name, actions in zip(names.tolist(), commands[i]):
                        results[name], xyz = replay(env, path.stem, state, baseline, actions)
                        if name == 'line_mid':
                            reference = xyz
                        if name == 'demonstration':
                            row['demo_command_error'] = float(np.abs(actions - official).max())
                            recorded = demo['obs/ee_pos'][observations_at]
                            row['demo_pose_error_m'] = np.linalg.norm(xyz - recorded, axis=1).tolist()
                    repeated, xyz = replay(env, path.stem, state, baseline, commands[i, 0])
                    np.testing.assert_allclose(xyz, reference, rtol=0, atol=1e-9)
                    assert repeated == results['line_mid'] and len({v['initial_hit'] for v in results.values()}) == 1
                    row['branches'] = results
                    result.append(row)
            finally:
                env.close()
    write_json(OUT / 'replay.json', dict(source=args.commands, end_disagreements=args.end_disagreements, rows=result))
    print('Paired MuJoCo replay completed for', len(result), 'windows')


if __name__ == '__main__':
    main()
