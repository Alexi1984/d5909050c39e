"""Restore EVERY official HDF5 state; never replay actions for calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import h5py
import numpy as np
from common import ROOT, OUT, SUITES, demos, load_demo, make_env, write_json
from scripts.server.libero_eval.contacts import ContactMonitor

CHANNELS = ("counted", "exempt_held_support", "held_support_raw", "gripper_target_fixture_raw")


def select(pairs, channel):
    if channel == "counted":
        return [p for p in pairs if not p["exempt_reason"]]
    if channel == "exempt_held_support":
        return [dict(p, depth_m=p["nonsupport_depth_m"]) if p["actor_kind"] == "held" else p
                for p in pairs if not p["exempt_reason"]]
    if channel == "held_support_raw":
        return [dict(p, depth_m=p["support_depth_m"]) for p in pairs if p["actor_kind"] == "held"]
    return [p for p in pairs if p["actor_kind"] == "gripper" and p["target_fixture"]]


def distribution(values):
    a = np.asarray(values, float)
    return dict(n=len(a), p50=float(np.quantile(a, .5)) if len(a) else None,
                p95=float(np.quantile(a, .95)) if len(a) else None,
                p99=float(np.quantile(a, .99)) if len(a) else None,
                maximum=float(a.max()) if len(a) else None)


def summarize(frames):
    out = []
    for phase in ["all", "free_before_grasp", "holding", "free_after_grasp"]:
        fs = [f for f in frames if phase == "all" or f["phase"] == phase]
        for channel in CHANNELS:
            values = [max((p["depth_m"] for p in select(f["pairs"], channel)), default=0.) for f in fs]
            runs, last_key, length = [], None, 0
            for f, v in zip(fs, values):
                key = (f["demo"], f["step"])
                consecutive = last_key is not None and key == (last_key[0], last_key[1] + 1)
                if (v <= .002 or not consecutive) and length:
                    runs.append(length)
                    length = 0
                if v > .002:
                    length += 1
                last_key = key
            if length:
                runs.append(length)
            out.append(dict(phase=phase, channel=channel, frames=len(fs),
                contact_frames=sum(v > 0 for v in values), over_2mm_frames=sum(v > .002 for v in values),
                depth_m=distribution(values), penetrating_depth_m=distribution([v for v in values if v > 0]),
                consecutive_over_threshold_steps=distribution(runs)))
    return out


def one_task(job):
    path, demo_limit = job
    path = Path(path)
    begin = time.perf_counter()
    directory = OUT / path.parent.name / path.stem
    directory.mkdir(parents=True)
    records, frames = [], []
    with h5py.File(path, "r") as h:
        env = make_env(h["data"], path.parent.name, path.name)
        try:
            names = demos(h["data"])
            for name in names[:demo_limit or None]:
                demo = h["data"][name]
                load_demo(env, demo)
                monitor = ContactMonitor(env, path.stem)
                error = 0.
                for t, state in enumerate(demo["states"]):
                    env.sim.set_state_from_flattened(state)
                    env.sim.forward()
                    error = max(error, float(np.max(np.abs(env.sim.get_state().flatten() - state))))
                    monitor.sample(t)
                native_success = bool(env._check_success())
                result = monitor.finish(native_success, directory / (name + ".jsonl"))
                result.update(demo=name, final_restored_state_success=native_success,
                    hdf5_last_reward=float(demo["rewards"][-1]) if "rewards" in demo else None,
                    hdf5_last_done=bool(demo["dones"][-1]) if "dones" in demo else None,
                    max_state_restore_error=error)
                records.append(result)
                for f in monitor.episode.frames:
                    f["demo"] = name
                frames.extend(monitor.episode.frames)
                print("DEMO", path.parent.name, path.stem, name, result["sampled_steps"],
                      result["collided"], native_success, flush=True)
        finally:
            env.close()
    report = dict(suite=path.parent.name, task=path.stem, demos=records, tables=summarize(frames),
                  seconds=time.perf_counter()-begin)
    # Separate final-state-success strata from all official demonstrations.
    successful = {r["demo"] for r in records if r["final_restored_state_success"]}
    report["successful_state_tables"] = summarize([f for f in frames if f["demo"] in successful])
    write_json(directory / "calibration.json", report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--demos", type=int, default=0)
    p.add_argument("--task-limit", type=int, default=0)
    args = p.parse_args()
    paths = [p for s in SUITES for p in sorted((ROOT / s).glob("*.hdf5"))]
    assert len(paths) == 40 and 1 <= args.workers <= 8
    jobs = [(str(p), args.demos) for p in paths[:args.task_limit or None]]
    begin = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(one_task, jobs))
    write_json(OUT / "calibration.json", dict(run_id=os.environ["AG_RUN_ID"],
        snapshot=os.environ["AG_SNAPSHOT"], seconds=time.perf_counter()-begin,
        workers=args.workers, tasks=reports, definition="Strict >2mm, contact endpoints. All restored official frames; no action rollout."))


if __name__ == "__main__":
    main()
