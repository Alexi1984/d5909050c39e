"""Paired 8-step replay with fresh per-window controller baselines, CPU only."""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common import ROOT, OUT, SUITES, demos, eef_pose, load_demo, make_env, save_npz, summary, write_json
from geometry import blocks, integrate
from scale_audit import scaling_metadata

VARIANTS = ("without_reset", "with_reset", "nominal_c", "l1b_open_loop")


def pose_errors(pos, rot, reference_pos, reference_rot):
    return (np.linalg.norm(pos - reference_pos, axis=-1),
            Rotation.from_matrix(rot @ reference_rot.transpose(0, 2, 1)).magnitude())


def reset_controller(robot, sim):
    controller = robot.controller
    assert controller.interpolator_pos is None and controller.interpolator_ori is None
    controller.update(force=True)  # current pose/velocity, joints, Jacobians, mass matrix
    controller.reset_goal()
    controller.relative_ori = np.zeros(3)
    controller.ori_ref = controller.ee_ori_mat.copy()
    # Preserve the configured nullspace rest posture initial_joint. It is a
    # control parameter, not a stale state estimate (same choice as diagnosis).
    ids = robot._ref_joint_gripper_actuator_indexes
    ranges = sim.model.actuator_ctrlrange[ids]
    fingers = sim.data.qpos[robot._ref_gripper_joint_pos_indexes]
    robot.gripper.current_action = np.clip(2 * (fingers - ranges[:, 0]) / np.diff(ranges, axis=1)[:, 0] - 1, -1, 1)
    np.testing.assert_array_equal(controller.goal_pos, controller.ee_pos)
    np.testing.assert_array_equal(controller.goal_ori, controller.ee_ori_mat)


def check(arguments):
    filename, limit, max_windows, previous_replay = arguments
    path = Path(filename)
    records = []
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        env = make_env(data, path.parent.name, path.name)
        names = demos(data)
        for name in [names[0], names[len(names) // 2]][:limit]:
            started = time.perf_counter()
            demo = data[name]
            load_demo(env, demo)
            robot = env.robots[0]
            controller = robot.controller
            # Clone controller-only Python state; never clone or replace sim.
            baseline = deepcopy({k: v for k, v in vars(controller).items() if k != "sim"})
            baseline_gripper = robot.gripper.current_action.copy()
            states, actions = demo["states"][()], demo["actions"][()]
            positions, rotations = [], []
            for state in states:
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                p, r = eef_pose(env)
                positions.append(p)
                rotations.append(r)
            positions, rotations = np.asarray(positions), np.asarray(rotations)
            starts = np.arange(0, len(states) - 8, 10)
            if max_windows:
                starts = starts[:max_windows]
            prefix = path.parent.name + "__" + path.stem + "__" + name
            with np.load(Path(previous_replay) / "outputs" / (prefix + ".npz"), allow_pickle=False) as prior:
                l1b_states = states[1:] + prior["action_rollout_state_error"]
                np.testing.assert_allclose(prior["eef_position"], positions, atol=1e-12, rtol=0)
            errors_p = np.empty((len(VARIANTS), len(starts), 8))
            errors_r = np.empty_like(errors_p)
            for window, t in enumerate(starts):
                ref_p, ref_r = positions[t + 1:t + 9], rotations[t + 1:t + 9]
                _, future = blocks(positions, rotations, actions, t, controller)
                nominal_p, nominal_r = integrate(future, positions[t], rotations[t])
                errors_p[2, window], errors_r[2, window] = pose_errors(nominal_p, nominal_r, ref_p, ref_r)
                for variant in (0, 1):
                    # Both branches start with identical simulator and controller
                    # baseline; no dependence on the preceding window or branch.
                    env.sim.reset()
                    env.sim.set_state_from_flattened(states[t])
                    env.sim.forward()
                    vars(controller).update(deepcopy(baseline))
                    robot.gripper.current_action = baseline_gripper.copy()
                    env.timestep, env.done, env.cur_time = 0, False, float(states[t, 0])
                    if variant == 1:
                        reset_controller(robot, env.sim)
                    trial_p, trial_r = [], []
                    for action in actions[t:t + 8]:
                        env.step(action)
                        env.sim.forward()
                        p, r = eef_pose(env)
                        trial_p.append(p)
                        trial_r.append(r)
                    errors_p[variant, window], errors_r[variant, window] = pose_errors(
                        np.asarray(trial_p), np.asarray(trial_r), ref_p, ref_r)
                trial_p, trial_r = [], []
                for state in l1b_states[t:t + 8]:
                    env.sim.set_state_from_flattened(state)
                    env.sim.forward()
                    p, r = eef_pose(env)
                    trial_p.append(p)
                    trial_r.append(r)
                errors_p[3, window], errors_r[3, window] = pose_errors(
                    np.asarray(trial_p), np.asarray(trial_r), ref_p, ref_r)
            save_npz(OUT / (prefix + ".npz"), starts=starts, variants=np.asarray(VARIANTS),
                     position_error_m=errors_p, orientation_error_rad=errors_r)
            record = {"suite": path.parent.name, "task": path.stem, "demo": name,
                      "frames": len(states), "windows": len(starts), "seconds": time.perf_counter() - started,
                      "mujoco_version": mujoco.__version__, "model_enableflags": int(env.sim.model.opt.enableflags),
                      "scaling": scaling_metadata(controller), "nullspace_initial_joint": baseline["initial_joint"],
                      "controller_control_freq": controller.control_freq,
                      "model_timestep": env.sim.model.opt.timestep}
            write_json(OUT / (prefix + ".json"), record)
            records.append(record)
            print(json.dumps({k: record[k] for k in ("suite", "task", "demo", "windows", "seconds")}), flush=True)
        env.close()
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--file")
    parser.add_argument("--demos", type=int, choices=(1, 2), default=2)
    parser.add_argument("--max-windows", type=int, default=0, help="Smoke only; 0=all")
    parser.add_argument("--previous-replay", type=Path, required=True)
    args = parser.parse_args()
    assert 1 <= args.workers <= (os.cpu_count() or 1)
    paths = [ROOT / args.file] if args.file else [p for s in SUITES for p in sorted((ROOT / s).glob("*.hdf5"))]
    started = time.perf_counter()
    jobs = [(str(p), args.demos, args.max_windows, str(args.previous_replay)) for p in paths]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [r for batch in pool.map(check, jobs) for r in batch]
    result = {"definitions": {
        "sampling": "Per task demo_0 and middle sorted demo (demo_25); t=0,10,... with t+8<T; no edge padding",
        "without_reset": "Fresh copy of controller Python state and gripper accumulator immediately after load_demo; set sim states[t] and forward only",
        "with_reset": "Same baseline, then update(force=True), reset_goal(), relative_ori=0, ori_ref=current orientation; invert actuator ctrlrange affine map from actual gripper qpos to current_action. Preserve configured initial_joint nullspace posture. Interpolators asserted None.",
        "simulator": "sim.reset() then set_state_from_flattened and forward for both variants; same qpos/qvel/time, cleared warmstart/ctrl. No nativeccd flag changes for dynamics.",
        "nominal_c": "Same windows, scale_action and world-frame increment integration; compares to restored states[t+k]",
        "l1b_open_loop": "Same sampled target frames reconstructed from saved L1b state errors + states[t+k], then forward; no rerun of full open-loop",
        "errors": "Euclidean grip-site position and geodesic eef-body orientation, metres/radians",
        "limitations": "Controller internal state not in HDF5. Reset baseline is explicit, not reconstruction of the recording controller. MuJoCo-version causation is unproven."},
        "previous_replay": str(args.previous_replay), "records": records, "suites": {},
        "wall_seconds": time.perf_counter() - started, "workers": args.workers}
    all_p, all_r = [], []
    for suite in SUITES:
        ps, rs = [], []
        for path in sorted(OUT.glob(suite + "__*.npz")):
            with np.load(path, allow_pickle=False) as values:
                ps.append(values["position_error_m"])
                rs.append(values["orientation_error_rad"])
        if not ps:
            continue
        ps, rs = np.concatenate(ps, axis=1), np.concatenate(rs, axis=1)
        all_p.append(ps)
        all_r.append(rs)
        result["suites"][suite] = summarize_errors(ps, rs)
    result["all_suites"] = summarize_errors(np.concatenate(all_p, axis=1), np.concatenate(all_r, axis=1))
    write_json(OUT / "short_replay_summary.json", result)
    print("SHORT_REPLAY_SUMMARY_OK", {k: v["windows"] for k, v in result["suites"].items()}, flush=True)


def summarize_errors(ps, rs):
    return {"windows": ps.shape[1], "variants": {
        name: {"position_error_m_by_step": [summary(v) for v in ps[j].T],
               "orientation_error_rad_by_step": [summary(v) for v in rs[j].T],
               "position_error_m_pooled": summary(ps[j]), "orientation_error_rad_pooled": summary(rs[j])}
        for j, name in enumerate(VARIANTS)}}


if __name__ == "__main__":
    main()
