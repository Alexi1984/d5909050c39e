"""Estimate geodesic solver runtime from a uniform sample of affected training paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time
from f7vt25v5.resources import time_limit_seconds

import numpy as np

from .data import TrainingPairs
from .diagnostics import initialize_worker, save_npz, solve_batch
from .metric import SceneMetric
from .run import write_json
from .t2a import expand, load_layouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dirs", type=Path, required=True, nargs="+")
    parser.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 1) - 1)))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use launch_run.sh with GPU none")
    if not 1 <= args.workers <= (os.cpu_count() or 1) or args.threads < 1 or args.workers*args.threads+1 > max(2, os.cpu_count() or 1):
        raise ValueError("Worker budget exceeded")
    initialize_worker(1)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    first_config = json.loads((args.cache_dirs[0] / "config.json").read_text())
    pairs = expand(TrainingPairs.load(args.data_dir / "train_base_pairs.npz"), first_config)
    scenes = load_layouts(args.data_dir)["train"]
    reports = {}
    for cache_dir in args.cache_dirs:
        config = json.loads((cache_dir / "config.json").read_text())
        config["metric"]["max_iterations"] = 600
        summary = json.loads((cache_dir / "path_summary.json").read_text())
        form, kind = summary["form"], summary["barrier"]
        name = form + "-" + kind
        with np.load(cache_dir / "population_status.npz", allow_pickle=False) as archive:
            affected, fallback = np.flatnonzero(~archive["skipped"]), archive["fallback"]
        selected = np.sort(np.random.default_rng(62701).choice(affected, 640, replace=False))
        save_npz(output / f"{name}-selection.npz", indices=selected, sample_ids=pairs.sample_ids[selected])
        jobs = []
        for offset in range(0, len(selected), 64):
            indices = selected[offset:offset+64]
            metric = SceneMetric.from_pairs(pairs, indices, scenes)
            geometry = {key: getattr(metric, key).numpy() for key in ("positions", "circles", "present")}
            geometry["robot_radius"] = metric.robot_radius
            jobs.append((config, form, kind, geometry, pairs.a0[indices].numpy(), pairs.a1[indices].numpy(), fallback[indices]))
        start, path_seconds = time.monotonic(), []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker, initargs=(args.threads,)) as executor:
            for number, (points, velocities, evidence) in enumerate(executor.map(solve_batch, jobs)):
                save_npz(output / f"{name}-pilot-{number:02d}.npz", **evidence, points=points, velocities=velocities,
                         indices=selected[number*64:(number+1)*64])
                path_seconds.extend(evidence["seconds_per_path"])
                print(json.dumps(dict(group=name, completed=len(path_seconds), elapsed=time.monotonic()-start)), flush=True)
        work_estimate = float(np.mean(path_seconds) * len(affected) / args.workers)
        # Include startup, serialization, final Hermite checks, and I/O margin.
        estimate = 1.25 * work_estimate + 120
        reports[name] = dict(cache_dir=str(cache_dir), samples=len(selected), sampling_seed=62701,
            population="all affected training pair/noise IDs; uniform without replacement", affected=len(affected),
            iterations=600, workers=args.workers, threads_per_worker=args.threads, measured_wall_seconds=time.monotonic()-start,
            mean_worker_seconds_per_path=float(np.mean(path_seconds)), estimated_full_wall_seconds=estimate,
            work_only_full_seconds=work_estimate, exceeds_time_limit=estimate > time_limit_seconds(),
            estimation="mean measured worker-wall/path * affected/workers, +25% and 120 seconds; no training use")
        write_json(output / f"{name}-cost.json", reports[name])
        print(json.dumps(reports[name]), flush=True)
    write_json(output / "cost.json", reports)


if __name__ == "__main__":
    main()
