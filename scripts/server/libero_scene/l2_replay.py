"""Recreate L1c f's reset-controller truth and evaluate every L2 affine map."""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time

import h5py
import numpy as np

from common import OUT, ROOT, SUITES, eef_pose, load_demo, make_env, save_npz, write_json
from l2_calibrate import read, error_summary
from l2_mapping import A2AScale, NAMES, command_blocks, increments, integrate_batch, pose_error, predict, previous_delta
from short_replay import reset_controller


def one_task(job):
    filename, records, calibration_file, short_run = job
    path = Path(filename)
    calibration = read(calibration_file)
    a2a = A2AScale(calibration["M4"]["path"])
    results = []
    with h5py.File(path, "r") as file:
        env = make_env(file["data"], path.parent.name, path.name)
        for record in records:
            start = time.perf_counter()
            name = record["demo"]
            demo = file["data"][name]
            load_demo(env, demo)
            robot, sim = env.robots[0], env.sim
            controller = robot.controller
            baseline = deepcopy({k: v for k, v in vars(controller).items() if k != "sim"})
            states, actions = demo["states"][()], demo["actions"][()]
            pos, rot = [], []
            for state in states:
                sim.set_state_from_flattened(state)
                sim.forward()
                p, r = eef_pose(env)
                pos.append(p)
                rot.append(r)
            pos, rot = np.asarray(pos), np.asarray(rot)
            delta = increments(pos, rot)
            prefix = path.parent.name + "__" + path.stem + "__" + name
            with np.load(Path(short_run) / "outputs" / (prefix + ".npz"), allow_pickle=False) as prior:
                starts = prior["starts"]
                prior_p, prior_r = prior["position_error_m"][1], prior["orientation_error_rad"][1]
            replay_p, replay_r = [], []
            for t in starts:
                sim.reset()
                sim.set_state_from_flattened(states[t])
                sim.forward()
                vars(controller).update(deepcopy(baseline))
                env.timestep, env.done, env.cur_time = 0, False, float(states[t, 0])
                reset_controller(robot, sim)
                pp, rr = [], []
                for action in actions[t:t + 8]:
                    env.step(action)
                    sim.forward()
                    p, r = eef_pose(env)
                    pp.append(p)
                    rr.append(r)
                replay_p.append(pp)
                replay_r.append(rr)
            replay_p, replay_r = np.asarray(replay_p), np.asarray(replay_r)
            ids = starts[:, None] + np.arange(1, 9)
            reset_pe, reset_re = pose_error(replay_p, replay_r, pos[ids], rot[ids])
            max_diff = [float(np.max(np.abs(reset_pe - prior_p))), float(np.max(np.abs(reset_re - prior_r)))]
            np.testing.assert_allclose(reset_pe, prior_p, atol=1e-10, rtol=0)
            np.testing.assert_allclose(reset_re, prior_r, atol=1e-10, rtol=0)
            u = np.stack([controller.scale_action(a[:6]) for a in actions])
            ub, prev = command_blocks(u, starts), previous_delta(delta, starts)
            ps, rs = [], []
            for model in NAMES:
                block = predict(model, ub, prev, calibration["models"], a2a)
                p, r = integrate_batch(block, pos[starts], rot[starts])
                ep, er = pose_error(p, r, replay_p, replay_r)
                ps.append(ep)
                rs.append(er)
            save_npz(OUT / (prefix + ".npz"), starts=starts, models=np.asarray(NAMES),
                reference_position=pos[ids], reference_rotation=rot[ids], replay_position=replay_p, replay_rotation=replay_r,
                position_error_m=np.asarray(ps), orientation_error_rad=np.asarray(rs),
                reset_vs_recorded_position_error_m=reset_pe, reset_vs_recorded_orientation_error_rad=reset_re)
            result = {"suite": path.parent.name, "task": path.stem, "demo": name, "windows": len(starts),
                      "l1c_reproduction_max_abs": max_diff, "seconds": time.perf_counter() - start}
            write_json(OUT / (prefix + ".json"), result)
            results.append(result)
            print(json.dumps(result), flush=True)
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    assert 1 <= args.workers <= (os.cpu_count() or 1)
    started = time.perf_counter()
    calibration = read(args.calibration)
    report = read(calibration["l1c_report"])
    by_task = {}
    for r in report["short_replay"]["records"]:
        by_task.setdefault((r["suite"], r["task"]), []).append(r)
    jobs = [(str(ROOT / suite / (task + ".hdf5")), records, str(args.calibration), report["short_run"])
            for (suite, task), records in by_task.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [r for batch in pool.map(one_task, jobs) for r in batch]
    result = {"calibration": str(args.calibration), "l1c_short_run": report["short_run"], "records": records, "models": {}}
    arrays = [(p.name.split("__")[0], np.load(p, allow_pickle=False)) for p in sorted(OUT.glob("*.npz"))]
    for model_index, model in enumerate(NAMES):
        result["models"][model] = {}
        for suite in (*SUITES, "ALL"):
            values = [a for s, a in arrays if suite == "ALL" or s == suite]
            p, r = (np.concatenate([a[key][model_index] for a in values]) for key in ("position_error_m", "orientation_error_rad"))
            result["models"][model][suite] = error_summary(p, r)
    for _, arr in arrays:
        arr.close()
    result["wall_seconds"] = time.perf_counter() - started
    write_json(OUT / "replay.json", result)
    print("L2_REPLAY_OK", sum(r["windows"] for r in records), flush=True)


if __name__ == "__main__":
    main()
