"""Full spatial or deterministic sampled suites: poses, distances, and a--e."""
from __future__ import annotations

import os
from f7vt25v5.resources import time_limit_seconds
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from common import ROOT, OUT, SUITES, demos, eef_pose, load_demo, make_env, object_poses, save_npz, summary, write_json
from geometry import Distances, blocks, integrate

GRID = np.arange(11) / 10.


def rates(values):
    values = np.asarray(values)
    return {str(threshold): {"count": int(np.sum(values < threshold)),
                             "fraction": float(np.mean(values < threshold))}
            for threshold in (-.005, -.002, -.001, 0., .001, .002, .005, .01, .02, .05)}


def one_file(arguments):
    filename, limit = arguments
    path = Path(filename)
    directory = OUT / path.parent.name / path.stem
    directory.mkdir(parents=True)
    records = []
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        env = make_env(data, path.parent.name, path.name)
        names = demos(data)
        chosen = names if limit == 0 else [names[i] for i in np.linspace(0, len(names) - 1, limit, dtype=int)]
        for name in chosen:
            start = time.perf_counter()
            demo = data[name]
            load_demo(env, demo)
            distance = Distances(env)
            states, actions = demo["states"][()], demo["actions"][()]
            n = len(states)
            pos, rot, objects, fingers, frame_dist, frame_held, held_names = [], [], [], [], [], [], []
            validation_errors = []
            for t, state in enumerate(states):
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                p, r = eef_pose(env)
                pos.append(p)
                rot.append(r)
                objects.append(object_poses(env))
                fingers.append(env.sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes].copy())
                distance.context()
                group_values, carried = distance.query(by_group=True)
                frame_dist.append(group_values)
                frame_held.append(carried)
                held_names.append(",".join(distance.held))
                if t in {0, n // 2, n - 1}:
                    brute, brute_carried = distance.query(by_group=True, brute=True)
                    error = max(np.max(np.abs(brute - group_values)), abs(brute_carried - carried))
                    assert error < 2.e-6, (path, name, t, error)
                    distance.place(p, r)
                    identity, _ = distance.query(by_group=True)
                    error = max(error, np.max(np.abs(identity - group_values)))
                    assert error < 2.e-6, ("identity transform", error)
                    distance.place(p + np.array([.003, -.002, .001]), Rotation.from_rotvec([.02, -.03, .01]).as_matrix() @ r)
                    shifted = distance.query()
                    shifted_brute = distance.query(brute=True)
                    error = max(error, float(np.max(np.abs(np.asarray(shifted) - shifted_brute))))
                    assert error < 2.e-6, ("shifted transform", error)
                    validation_errors.append(float(error))
                    distance.restore()
            pos, rot, frame_dist = map(np.asarray, (pos, rot, frame_dist))
            frame_timing = distance.timing()
            pair_dist = np.empty((n - 1, 11, 8, 2), dtype=np.float32)
            pos_error = np.full((n - 1, 8), np.nan)
            rot_error = np.full((n - 1, 8), np.nan)
            for t in range(n - 1):
                env.sim.set_state_from_flattened(states[t])
                env.sim.forward()
                distance.context()
                past, future = blocks(pos, rot, actions, t, env.robots[0].controller)
                for j, s in enumerate(GRID):
                    pp, rr = integrate((1 - s) * past + s * future, pos[t], rot[t])
                    for k in range(8):
                        distance.place(pp[k], rr[k])
                        direct, carried = distance.query()
                        pair_dist[t, j, k] = direct, carried
                    if j == 10:
                        valid = min(8, n - t - 1)
                        pos_error[t, :valid] = np.linalg.norm(pp[:valid] - pos[t + 1:t + 1 + valid], axis=1)
                        rot_error[t, :valid] = Rotation.from_matrix(rr[:valid] @ rot[t + 1:t + 1 + valid].transpose(0, 2, 1)).magnitude()
                distance.restore()
            record = {"suite": path.parent.name, "task": path.stem, "demo": name, "frames": n,
                      "pairs": n - 1, "metadata": distance.metadata, "timing": distance.timing(),
                      "pair_timing": {key: distance.timing()[key] - frame_timing[key]
                                      for key in ("native_calls", "native_loop_seconds", "queries", "query_seconds")},
                      "maximum_brute_and_identity_error_m": max(validation_errors),
                      "held_object_frames": int(np.sum(np.asarray(held_names) != "")),
                      "controller_scaling": {key: getattr(env.robots[0].controller, key)
                                             for key in ("input_min", "input_max", "output_min", "output_max")},
                      "seconds": time.perf_counter() - start}
            save_npz(directory / (name + ".npz"), eef_position=pos, eef_rotation=rot,
                     object_position_quaternion_wxyz=np.asarray(objects), object_names=np.asarray(sorted(env.obj_body_id)),
                     gripper_qpos=np.asarray(fingers), obstacle_names=np.asarray(distance.group_names),
                     frame_obstacle_distance_m=frame_dist, frame_gripper_plus_held_minimum_m=np.asarray(frame_held),
                     held_object_names=np.asarray(held_names), pair_distance_m=pair_dist,
                     flow_s=GRID, position_error_m=pos_error, orientation_error_rad=rot_error,
                     pair_t=np.arange(n - 1), full_window_mask=(np.arange(n - 1) >= 7) & (np.arange(n - 1) + 8 < n))
            write_json(directory / (name + ".json"), record)
            records.append(record)
            print(json.dumps({k: record[k] for k in ("suite", "task", "demo", "frames", "pairs", "seconds")}), flush=True)
            # Refuse unexpectedly long runs after measuring the first demo.
            estimate = record["seconds"] * len(chosen)
            if len(records) == 1 and estimate > time_limit_seconds():
                raise RuntimeError(f"Estimated per-task run exceeds the time limit: {estimate:.0f}s")
        env.close()
    return records


def summarize(directory):
    result = {"definitions": {
        "context": "Restored states[t], obstacle poses and finger opening frozen for every block",
        "training_pairs": "Every t=0..T-2, matching A2A index count; all demos, no validation holdout",
        "past": "8 poses t-7..t with first-state padding; 7 world pose differences, first row repeats second as measured_delta",
        "future": "8 actions t..t+7, last-action padding, scaled/clipped by actual OSC scale_action",
        "rotation": "Physical world rotvec; Exp(delta_R) left-multiplies previous orientation",
        "straight_path": "Linear interpolation of physical xyz/rotvec increments, s=0.1..0.9; not interpolation of flattened rot6d",
        "distance_channels": ["gripper", "gripper_plus_held"],
        "pair_minimum": "Minimum over k=1..8; e additionally minimizes over nine internal s points",
        "conversion_error": "Command-integrated path versus recorded states[t+k]; padded future steps excluded",
        "units": "metres and radians; strict < thresholds",
        "scope": "No policy training, IK, robot-link collisions, or gripper actuation prediction"}, "suites": {}}
    for suite in SUITES:
        paths = sorted((directory / suite).glob("*/*.npz"))
        if not paths:
            continue
        frames, carried_frames, pairs, errors_p, errors_r, masks = [], [], [], [], [], []
        records = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                frames.append(data["frame_obstacle_distance_m"].min(axis=1))
                carried_frames.append(data["frame_gripper_plus_held_minimum_m"])
                pairs.append(data["pair_distance_m"].min(axis=2))
                errors_p.append(data["position_error_m"])
                errors_r.append(data["orientation_error_rad"])
                masks.append(data["full_window_mask"])
            with path.with_suffix(".json").open() as handle:
                records.append(json.load(handle))
        frames, carried_frames, pairs, errors_p, errors_r, masks = map(np.concatenate, (frames, carried_frames, pairs, errors_p, errors_r, masks))
        stats = {"demos": len(paths), "tasks": len(set(p.parent for p in paths)), "frames": len(frames), "pairs": len(pairs),
                 "full_window_pairs": int(masks.sum()), "metrics": {}}
        for channel, name in enumerate(("gripper", "gripper_plus_held")):
            values = frames if channel == 0 else carried_frames
            start, end, middle = pairs[:, 0, channel], pairs[:, -1, channel], pairs[:, 1:-1, channel].min(axis=1)
            stats["metrics"][name] = {"a_frame_minimum_m": summary(values), "a_frame_thresholds_m": rates(values),
                "b_start_minimum_m": summary(start), "b_end_minimum_m": summary(end),
                "b_start_thresholds_m": rates(start), "b_end_thresholds_m": rates(end),
                "b_either_endpoint_thresholds_m": rates(np.minimum(start, end)),
                "e_middle_minimum_m": summary(middle), "e_middle_thresholds_m": rates(middle),
                "e_middle_by_s_thresholds_m": {str(s): rates(pairs[:, j, channel]) for j, s in enumerate(GRID) if 0 < s < 1},
                "full_window_only": {"b_start_minimum_m": summary(start[masks]), "b_end_minimum_m": summary(end[masks]),
                                     "e_middle_minimum_m": summary(middle[masks]),
                                     "b_start_thresholds_m": rates(start[masks]), "b_end_thresholds_m": rates(end[masks]),
                                     "b_either_endpoint_thresholds_m": rates(np.minimum(start[masks], end[masks])),
                                     "e_middle_thresholds_m": rates(middle[masks])}}
        stats["c_position_error_m_by_step"] = [summary(v[np.isfinite(v)]) for v in errors_p.T]
        stats["c_orientation_error_rad_by_step"] = [summary(v[np.isfinite(v)]) for v in errors_r.T]
        stats["d_timing"] = {key: sum(r["timing"][key] for r in records)
                              for key in ("native_calls", "native_loop_seconds", "queries", "query_seconds")}
        timing = stats["d_timing"]
        timing["seconds_per_query"] = timing["query_seconds"] / timing["queries"]
        timing["native_loop_seconds_per_call"] = timing["native_loop_seconds"] / timing["native_calls"]
        stats["d_pair_timing"] = {key: sum(r["pair_timing"][key] for r in records)
                                  for key in ("native_calls", "native_loop_seconds", "queries", "query_seconds")}
        stats["d_pair_timing"]["seconds_per_query"] = stats["d_pair_timing"]["query_seconds"] / stats["d_pair_timing"]["queries"]
        stats["maximum_brute_and_identity_error_m"] = max(r["maximum_brute_and_identity_error_m"] for r in records)
        result["suites"][suite] = stats
    write_json(directory / "summary.json", result)
    print("SUMMARY_OK", {s: {k: v[k] for k in ("tasks", "demos", "frames", "pairs")} for s, v in result["suites"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES, action="append")
    parser.add_argument("--file")
    parser.add_argument("--demos", type=int, default=0, help="0=all; otherwise evenly spaced deterministic demos/task")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    paths = [ROOT / args.file] if args.file else [p for suite in args.suite for p in sorted((ROOT / suite).glob("*.hdf5"))]
    assert paths and 1 <= args.workers <= (os.cpu_count() or 1)
    start = time.perf_counter()
    jobs = [(str(p), args.demos) for p in paths]
    if args.workers == 1:
        for job in jobs:
            one_file(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(one_file, jobs))
    summarize(OUT)
    write_json(OUT / "runtime.json", {"wall_seconds": time.perf_counter() - start, "workers": args.workers})


if __name__ == "__main__":
    main()
