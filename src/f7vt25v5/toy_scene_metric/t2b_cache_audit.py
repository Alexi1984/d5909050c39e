"""Verify new full path caches and independently summarize sensitivity shards."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .data import TrainingPairs
from .paths import SelectivePath
from .run import write_json
from .t2b_convergence import quantiles, sensitivity_decision


def sensitivity_recount(source):
    report = json.loads((source / "sensitivity.json").read_text())
    result = {}
    for name, expected in report["groups"].items():
        parts = []
        for file in sorted(source.glob(f"{name}-comparison-*.npz")):
            with np.load(file, allow_pickle=False) as data:
                parts.append({key: data[key] for key in ("points_160", "points_1000", "physical_minimum_gap_160",
                    "physical_minimum_gap_1000", "selected_energy_160", "selected_energy_1000", "indices")})
        data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        config = json.loads((source / "config.json").read_text())
        delta = (data["points_1000"].astype(float)-data["points_160"]) / config["action_scale"]
        movement = np.linalg.norm(delta.reshape(len(delta), delta.shape[1], -1), axis=-1).max(-1)
        decision = sensitivity_decision(movement, data["physical_minimum_gap_160"] <= 0, data["physical_minimum_gap_1000"] <= 0)
        for key, value in decision.items():
            if expected[key] != value:
                raise ValueError(f"Sensitivity recount differs: {name}, {key}")
        with np.load(source / f"{name}-selection.npz", allow_pickle=False) as selection:
            if not np.array_equal(selection["indices"], data["indices"]):
                raise ValueError("Sample identities differ from frozen selection")
        result[name] = dict(samples=len(delta), decision=decision,
            energy_relative_reduction=quantiles((data["selected_energy_160"]-data["selected_energy_1000"])/data["selected_energy_160"]))
    return result


def audit_cache(source, data_source, split):
    pairs = TrainingPairs.load(data_source / f"{split}_pairs.npz")
    summary = json.loads((source / "path_summary.json").read_text())
    path = SelectivePath.load(source / "paths.npz", pairs.a0, pairs.a1, pairs.sample_ids)
    with np.load(source / "population_status.npz", allow_pickle=False) as population:
        if not np.array_equal(population["sample_ids"], pairs.sample_ids):
            raise ValueError("Cache population IDs differ")
        expected = np.flatnonzero(~population["skipped"])
        fallback = population["fallback"].copy()
        endpoint_free = (population["source_gap"] > 0) & (population["target_gap"] > 0)
    if not np.array_equal(expected, path.stored_indices.numpy()):
        raise ValueError("Cache does not cover exactly all affected samples")
    offset, collision, converged, avoidable, hard_bad, failed = 0, 0, 0, 0, 0, 0
    for file in sorted(source.glob("solver_status_*.npz")):
        with np.load(file, allow_pickle=False) as data:
            count = len(data["indices"])
            if not np.array_equal(data["indices"], expected[offset:offset+count]):
                raise ValueError("Solver shard order differs")
            if not np.array_equal(data["sample_ids"], pairs.sample_ids[data["indices"]]):
                raise ValueError("Solver sample identities differ")
            if not np.array_equal(data["fallback"], fallback[data["indices"]]):
                raise ValueError("Solver fallback flags differ")
            for key, tensor in (("points", path.discrete.points), ("velocities", path.discrete.velocities)):
                if not np.array_equal(data[key], tensor[offset:offset+count].numpy()):
                    raise ValueError("Solver shard differs from final training cache")
            np.testing.assert_array_equal(data["selected_energy"], data["optimized_energy"].min(axis=1))
            status = data["status"][np.arange(count), data["winner"]]
            np.testing.assert_array_equal(data["converged"], (status == 0) | (status == 1))
            intersects = data["physical_minimum_gap"] <= 0
            collision += int(intersects.sum())
            avoidable += int((intersects & endpoint_free[data["indices"]]).sum())
            if summary["barrier"] == "hard":
                hard_bad += int(((data["minimum_gap"] <= 0) & ~data["fallback"]).sum())
            failed += int(data["hard_initialization_failed"].sum())
            converged += int(data["converged"].sum())
            offset += count
    if offset != len(expected):
        raise ValueError("Missing solver evidence")
    if len(expected) != summary["affected_population"] or converged != summary["statistics"]["converged"]["count"]:
        raise ValueError("Cache population/convergence summary differs from solver shards")
    if hard_bad or failed:
        raise ValueError("Cached hard path failed initialization or the final hard-domain check")
    return dict(path_dir=str(source), split=split, population=len(pairs.a0), stored=len(expected),
                skipped=len(pairs.a0)-len(expected), physical_intersecting=collision, converged=converged,
                physical_intersecting_with_free_endpoints=avoidable, hard_nonpositive=hard_bad,
                hard_initialization_failed=failed, fallback_population=int(fallback.sum()),
                endpoints_and_ids_valid=True, exact_shard_identity=True, exact_population_coverage=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-dir", type=Path)
    parser.add_argument("--cache-dirs", nargs="*", type=Path, default=[])
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use launch_run.sh with GPU none")
    torch.set_num_threads(1)
    results = {}
    if args.sensitivity_dir:
        results["sensitivity"] = sensitivity_recount(args.sensitivity_dir)
    results["caches"] = [audit_cache(source, args.data_dir,
        json.loads((source / "path_summary.json").read_text()).get("split", "train")) for source in args.cache_dirs]
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs" / "audit.json", results)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
