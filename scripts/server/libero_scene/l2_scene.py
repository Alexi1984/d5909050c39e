"""Default calibrated b/e and eight noisy sources per pair.

The second obstacle axis is a direct-name-only exploratory diagnostic.
The final fixture control MUST use l2_fixtures.py (BDDL region resolution and
complete fixture body subtrees); l2_report.py replaces this exploratory axis.
"""
import os
from f7vt25v5.resources import time_limit_seconds
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import h5py
import numpy as np

from common import ROOT, OUT, SUITES, eef_pose, load_demo, make_env, save_npz, write_json
from l2_calibrate import read
from l2_distance import ThresholdDistances
from l2_native import build_native
from l2_mapping import (A2AScale, SCALE, command_blocks, history, increments,
                        integrate_batch, predict, previous_delta)

S_GRID = np.arange(1, 10) / 10.


def evaluate_pair(distance, start, end, p, r, alternate=True):
    middle = (1 - S_GRID[:, None, None]) * start + S_GRID[:, None, None] * end
    pp, rr = integrate_batch(middle, p, r)
    return distance.classify(pp, rr, alternate), pp, rr


def one_task(job):
    filename, source_dir, calibration_path, demo_limit, pair_limit = job
    started = time.perf_counter()
    path, source_dir = Path(filename), Path(source_dir)
    calibration = read(calibration_path)
    selected = calibration["selected"]
    names = list(dict.fromkeys((selected, "M1", "M4")))
    models = calibration["models"]
    a2a = A2AScale(calibration["M4"]["path"])
    directory = OUT / path.parent.name / path.stem
    directory.mkdir(parents=True)
    records = []
    with h5py.File(path, "r") as handle:
        env = make_env(handle["data"], path.parent.name, path.name)
        paths = sorted(source_dir.glob("*.npz"), key=lambda p: int(p.stem.split("_")[-1]))
        if demo_limit:
            paths = paths[:demo_limit]
        for source in paths:
            begin = time.perf_counter()
            name = source.stem
            demo = handle["data"][name]
            load_demo(env, demo)
            distance = ThresholdDistances(env)
            with np.load(source, allow_pickle=False) as prior:
                pos, rot = prior["eef_position"], prior["eef_rotation"]
                old_start = prior["pair_distance_m"][:, 0].min(axis=1)
                old_a = np.stack((prior["frame_obstacle_distance_m"].min(axis=1),
                                  prior["frame_gripper_plus_held_minimum_m"]), axis=-1)
            states, actions = demo["states"][()], demo["actions"][()]
            delta = increments(pos, rot)
            u = np.stack([env.robots[0].controller.scale_action(a[:6]) for a in actions])
            np.testing.assert_allclose(u, np.clip(actions[:, :6], -1, 1) * SCALE, atol=1e-15)
            n = len(pos)
            starts = np.arange(n - 1)
            if pair_limit and len(starts) > pair_limit:
                starts = np.linspace(0, n - 2, pair_limit, dtype=int)
            full = (starts >= 7) & (starts + 8 < n)
            futures = {m: predict(m, command_blocks(u, starts), previous_delta(delta, starts), models, a2a) for m in names}
            # axes: pair, mapping, start/end/middle, default/exclude-target-fixtures, direct/union
            clean = np.empty((len(starts), len(names), 3, 2, 2))
            noisy = np.empty((len(starts), 8, 2, 2))  # pair, draw, start/middle, channel
            frames = np.empty((n, 2, 2))
            frames[:, 0] = old_a
            frames[:, 1] = old_a
            noise_sum = np.zeros((8, 6))
            noise_sumsq = np.zeros((8, 6))
            angle_max, reference_checks, l1c_start_disagreements = 0., 0, 0
            thresholds = np.array([0., .001, .002, .005, .01, .02, .05])
            for row, t in enumerate(starts):
                env.sim.set_state_from_flattened(states[t])
                env.sim.forward()
                distance.context()
                if row in {0, len(starts) // 2, len(starts) - 1}:
                    restored_p, restored_r = eef_pose(env)
                    np.testing.assert_allclose(restored_p, pos[t], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(restored_r, rot[t], atol=1e-12, rtol=0)
                past = history(delta, t)
                pp, rr = integrate_batch(past, pos[t], rot[t])
                b_start = distance.classify(pp, rr)
                l1c_start_disagreements += int(np.sum((b_start[0, :, None] < thresholds) != (old_start[t, :, None] < thresholds)))
                if row in {0, len(starts) // 2, len(starts) - 1}:
                    reference_checks += distance.verify(pp, rr, b_start)
                for j, m in enumerate(names):
                    future = futures[m][row]
                    end_p, end_r = integrate_batch(future, pos[t], rot[t])
                    b_end = distance.classify(end_p, end_r)
                    middle, mid_p, mid_r = evaluate_pair(distance, past, future, pos[t], rot[t])
                    clean[row, j] = np.stack((b_start, b_end, middle))
                    if row == len(starts) // 2:
                        reference_checks += distance.verify(end_p, end_r, b_end)
                        reference_checks += distance.verify(mid_p, mid_r, middle)
                pair_id = f"{path.parent.name}/{path.stem}/{name}/{t}"
                sources, perturb, angle = a2a.noisy_history(past, pair_id)
                angle_max = max(angle_max, angle)
                noise_sum += perturb.sum(axis=0)
                noise_sumsq += (perturb ** 2).sum(axis=0)
                for draw, source_block in enumerate(sources):
                    pp, rr = integrate_batch(source_block, pos[t], rot[t])
                    start_values = distance.classify(pp, rr, alternate=False)
                    middle, mid_p, mid_r = evaluate_pair(distance, source_block, futures[selected][row], pos[t], rot[t], alternate=False)
                    noisy[row, draw] = np.stack((start_values[0], middle[0]))
                    if row == len(starts) // 2 and draw == 0:
                        reference_checks += distance.verify(pp, rr, start_values)
                        reference_checks += distance.verify(mid_p, mid_r, middle)
            # a uses every actual frame, even during a pair-subsampled smoke.
            if distance.target_fixtures:
                for t in range(n):
                    env.sim.set_state_from_flattened(states[t])
                    env.sim.forward()
                    distance.context()
                    values = distance.context_values()
                    np.testing.assert_array_equal(values[0, :, None] < thresholds, old_a[t, :, None] < thresholds)
                    frames[t, 1] = values[1]
            record = {"suite": path.parent.name, "task": path.stem, "demo": name,
                "frames": n, "pairs": len(starts), "full_pairs": int(full.sum()), "models": names,
                "selected": selected, "target_fixtures": distance.target_fixtures,
                "fixture_collision_geoms": {f: distance.metadata["obstacle_groups"][f] for f in distance.target_fixtures},
                "reference_pose_checks": reference_checks,
                "l1c_start_threshold_disagreements": l1c_start_disagreements,
                "native_calls": distance.threshold_calls, "distance_seconds": distance.threshold_seconds,
                "seconds": time.perf_counter() - begin, "max_noisy_network_rotvec_norm": angle_max,
                "noise_samples_per_step": len(starts) * 8,
                "noise_sum_by_step": noise_sum, "noise_sumsq_by_step": noise_sumsq,
                "source": str(source), "source_geometry": distance.metadata}
            # L1c saves float32 distances; tiny threshold-rounding differences
            # are counted rather than silently suppressing the discrepancy.
            save_npz(directory / (name + ".npz"), starts=starts, full_window_mask=full, models=np.asarray(names),
                     clean_threshold_witness_m=clean, noisy_threshold_witness_m=noisy, a_threshold_witness_m=frames)
            write_json(directory / (name + ".json"), record)
            records.append(record)
            print(json.dumps({k: record[k] for k in ("suite", "task", "demo", "pairs", "seconds", "native_calls", "target_fixtures")}), flush=True)
            if len(records) == 1 and record["seconds"] * len(paths) > time_limit_seconds():
                raise RuntimeError("Measured per-task estimate exceeds the time limit")
        env.close()
    return {"suite": path.parent.name, "task": path.stem, "demos": len(records), "seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert 1 <= args.workers <= (os.cpu_count() or 1)
    build_native()
    calibration = read(args.calibration)
    report = read(calibration["l1c_report"])
    jobs = []
    for suite in SUITES:
        root = Path(report["analysis"][suite]["run"]) / "outputs" / suite
        tasks = sorted(p for p in root.iterdir() if p.is_dir())
        if args.smoke:
            fixture_tasks = [p for p in tasks if set(report["task_geometry"][suite][p.name]["target_objects_bddl_obj_of_interest"]) &
                set(report["task_geometry"][suite][p.name]["fixtures_retained_even_if_targets"])]
            tasks = (fixture_tasks or tasks)[:1]
        for directory in tasks:
            jobs.append((str(ROOT / suite / (directory.name + ".hdf5")), str(directory), str(args.calibration),
                         1 if args.smoke else 0, 24 if args.smoke else 0))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(one_task, jobs))
    write_json(OUT / "scene_runtime.json", {"wall_seconds": time.perf_counter() - started, "workers": args.workers,
        "smoke": args.smoke, "calibration": str(args.calibration), "tasks": records,
        "fixture_control_status": "Direct-name-only exploratory axis; superseded by l2_fixtures.py. Final reports must use that separate pass.",
        "threshold_semantics": "min witness over k=1..8; e over s=.1..9. 5cm cap, stop after a negative witness. Exact classifications at the requested thresholds; witnesses are not penetration-depth estimates.",
        "noise": "M=8 per pair, PCG64 seeded from first 128 SHA256 bits (little-endian) of suite/task/demo/t. Independent standard normals in 10 coordinates; unused rot6d and gripper draws retained. Noise is in physical increments after the A2A md decoder; finger aperture and held status frozen at context, same as L1c."})
    print("L2_SCENE_OK", len(records), time.perf_counter() - started, flush=True)


if __name__ == "__main__":
    main()
