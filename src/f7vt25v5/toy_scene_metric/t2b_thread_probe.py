"""Compare one unchanged 600-iteration batch at four vs one CPU threads."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from .data import TrainingPairs
from .diagnostics import initialize_worker, save_npz, solve_batch
from .metric import SceneMetric
from .run import write_json
from .t2a import expand, load_layouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use launch_run.sh with GPU none")
    initialize_worker(4)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    costs = json.loads((args.cost_dir / "cost.json").read_text())
    config = json.loads((Path(next(iter(costs.values()))["cache_dir"]) / "config.json").read_text())
    config["metric"]["max_iterations"] = 600
    pairs = expand(TrainingPairs.load(args.data_dir / "train_base_pairs.npz"), config)
    scenes = load_layouts(args.data_dir)["train"]
    rows = []
    for name, cost in costs.items():
        form, kind = name.split("-")
        with np.load(args.cost_dir / f"{name}-pilot-04.npz", allow_pickle=False) as archive:
            indices, reference = archive["indices"], archive["points"]
            reference_seconds = float(archive["seconds_per_path"].sum())
        with np.load(Path(cost["cache_dir"]) / "population_status.npz", allow_pickle=False) as archive:
            fallback = archive["fallback"][indices]
        metric = SceneMetric.from_pairs(pairs, indices, scenes)
        geometry = {key: getattr(metric, key).numpy() for key in ("positions", "circles", "present")}
        geometry["robot_radius"] = metric.robot_radius
        job = (config, form, kind, geometry, pairs.a0[indices].numpy(), pairs.a1[indices].numpy(), fallback)
        start = time.monotonic()
        points, velocities, evidence = solve_batch(job)
        elapsed = time.monotonic()-start
        save_npz(output / f"{name}-four-threads.npz", indices=indices, points=points, velocities=velocities, **evidence)
        row = dict(group=name, samples=len(indices), threads=4, seconds=elapsed,
            one_thread_recorded_solver_seconds=reference_seconds,
            speedup=reference_seconds/elapsed, points_bitwise_equal=bool(np.array_equal(points, reference)),
            max_normalized_coordinate_error=float(np.abs((points.astype(float)-reference)/config["action_scale"]).max()))
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_json(output / "thread_probe.json", rows)


if __name__ == "__main__":
    main()
