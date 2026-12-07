"""Diagnose regrouping/padding effects without altering T2a solver arithmetic."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .data import TrainingPairs
from .diagnostics import initialize_worker, solve_batch
from .metric import SceneMetric
from .run import write_json
from .t2a import expand, load_layouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-dir", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use launch_run.sh with GPU none")
    initialize_worker(1)
    runtime = json.loads((args.sensitivity_dir / "runtime.json").read_text())
    config = json.loads((args.sensitivity_dir / "config.json").read_text())
    data = Path(runtime["data_dir"])
    pairs = expand(TrainingPairs.load(data / "train_base_pairs.npz"), config)
    scenes = load_layouts(data)["train"]
    rows = []
    for cache_dir in map(Path, runtime["cache_dirs"]):
        summary = json.loads((cache_dir / "path_summary.json").read_text())
        if summary["form"] != "conformal":
            continue
        name = summary["form"]+"-"+summary["barrier"]
        examples = []
        for filename in sorted(args.sensitivity_dir.glob(name+"-comparison-*.npz")):
            with np.load(filename, allow_pickle=False) as archive:
                examples.extend((float(error), int(index)) for error, index in zip(archive["cache_point_error"], archive["indices"]))
        selected = [index for error, index in sorted(examples, reverse=True)[:3]]
        for filename in sorted(cache_dir.glob("solver_status_*.npz")):
            with np.load(filename, allow_pickle=False) as archive:
                indices = archive["indices"]
                overlap = [index for index in selected if index in indices]
                if not overlap:
                    continue
                cached = archive["points"]
                fallback = archive["fallback"]
            metric = SceneMetric.from_pairs(pairs, indices, scenes)
            base_geometry = {key: getattr(metric, key).numpy() for key in ("positions", "circles", "present")}
            original_count = base_geometry["circles"].shape[1]
            for target in overlap:
                local = int(np.flatnonzero(indices == target)[0])
                for mode in ("single-original-padding", "single-three-slots", "original-batch"):
                    positions = np.arange(len(indices)) if mode == "original-batch" else np.array([local])
                    geometry = {key: value[positions] for key, value in base_geometry.items()}
                    if mode == "single-three-slots":
                        geometry["circles"] = np.pad(geometry["circles"], ((0, 0), (0, 3-original_count), (0, 0)))
                        geometry["present"] = np.pad(geometry["present"], ((0, 0), (0, 3-original_count)))
                    geometry["robot_radius"] = metric.robot_radius
                    job = (config, summary["form"], summary["barrier"], geometry,
                           pairs.a0[indices[positions]].numpy(), pairs.a1[indices[positions]].numpy(), fallback[positions])
                    points, velocity, evidence = solve_batch(job)
                    candidate = points[local if mode == "original-batch" else 0]
                    row = dict(group=name, sample_id=str(pairs.sample_ids[target]), index=target,
                        original_circle_slots=original_count, mode=mode,
                        normalized_max_coordinate_error=float(np.max(np.abs((candidate.astype(float)-cached[local])/config["action_scale"]))))
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs" / "reproduction.json", rows)


if __name__ == "__main__":
    main()
