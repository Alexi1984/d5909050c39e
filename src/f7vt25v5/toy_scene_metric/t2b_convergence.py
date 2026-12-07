"""Compare solver convergence and Hermite-path clearance on the same endpoint pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import TrainingPairs
from .diagnostics import initialize_worker, solve_batch, save_npz
from .metric import SceneMetric
from .paths import SelectivePath
from .run import write_json
from .t2a import expand, load_layouts


def quantiles(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite sensitivity statistic")
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(np.max(values)))


def sensitivity_decision(displacement, old_collision, new_collision):
    q = quantiles(displacement)
    added = int(np.sum(~np.asarray(old_collision) & np.asarray(new_collision)))
    return dict(accept_existing_cache=q["median"] <= 0.05 and q["p95"] <= 0.2 and added == 0,
                normalized_max_node_displacement=q, new_collisions=added)


def compare_job(job):
    name, indices, payload, cached_points, cached_velocities, cached_energy = job
    results = []
    for iterations in (160, 1000):
        config = copy.deepcopy(payload[0])
        config["metric"]["max_iterations"] = iterations
        results.append(solve_batch((config, *payload[1:])))
    p0, v0, e0 = results[0]
    p1, v1, e1 = results[1]
    scale = payload[0]["action_scale"]
    movement = np.linalg.norm(((p1.astype(float) - p0) / scale).reshape(len(indices), p0.shape[1], -1), axis=-1).max(-1)
    evidence = dict(indices=indices, points_160=p0, velocities_160=v0, points_1000=p1,
        velocities_1000=v1, displacement=movement,
        cache_point_error=np.max(np.abs((p0.astype(float) - cached_points) / scale), axis=(1, 2, 3)),
        cache_velocity_error=np.max(np.abs((v0.astype(float) - cached_velocities) / scale), axis=(1, 2, 3)),
        cache_energy_relative_error=np.abs(e0["selected_energy"] - cached_energy) / np.maximum(np.abs(cached_energy), 1e-30))
    for label, status in (("160", e0), ("1000", e1)):
        evidence.update({f"{key}_{label}": value for key, value in status.items()})
    return name, evidence


def run(config, source, cache_dirs, output, workers, threads, count=1000, seed=62700, reuse_dir=None):
    pairs = expand(TrainingPairs.load(source / "train_base_pairs.npz"), config)
    scenes = load_layouts(source)["train"]
    circle_counts = {scene.layout_id: len(scene.circles) for scene in scenes}
    jobs, populations, collected = [], {}, {}
    previous = json.loads((reuse_dir / "sensitivity.json").read_text()) if reuse_dir else None
    if reuse_dir and json.loads((reuse_dir / "config.json").read_text()) != config:
        raise ValueError("Sensitivity reuse config mismatch")
    for cache_dir in cache_dirs:
        summary = json.loads((cache_dir / "path_summary.json").read_text())
        form, kind = summary["form"], summary["barrier"]
        name = f"{form}-{kind}"
        if name in populations or summary["pilot"]:
            raise ValueError("Expected unique full-population caches")
        cached_config = json.loads((cache_dir / "config.json").read_text())
        for key in ("scene", "planner", "splits", "noise", "horizon", "action_scale", "metric", "path"):
            if config[key] != cached_config[key]:
                raise ValueError(f"Cache/config mismatch: {name}: {key}")
        cache = SelectivePath.load(cache_dir / "paths.npz", pairs.a0, pairs.a1, pairs.sample_ids)
        status_parts = []
        for filename in sorted(cache_dir.glob("solver_status_*.npz")):
            with np.load(filename, allow_pickle=False) as archive:
                part = {key: archive[key] for key in ("indices", "converged", "selected_energy", "fallback")}
            # Preserve the original tensor shape, including masked circle slots.
            # Conformal reductions can change roundoff when zero slots are added;
            # nonsmooth L-BFGS trajectories can amplify those changes.
            slots = max(1, max(circle_counts[pairs.layout_ids[index]] for index in part["indices"]))
            part["circle_slots"] = np.full(len(part["indices"]), slots, dtype=np.int64)
            status_parts.append(part)
        status = {key: np.concatenate([part[key] for part in status_parts]) for key in status_parts[0]}
        if not np.array_equal(status["indices"], cache.stored_indices.numpy()):
            raise ValueError("Cache and solver-status order differ")
        eligible = np.flatnonzero(~status["converged"])
        if len(eligible) < count:
            raise ValueError(f"Only {len(eligible)} nonconverged samples in {name}")
        selected = np.sort(np.random.default_rng(seed).choice(eligible, count, replace=False))
        populations[name] = dict(cache_dir=str(cache_dir), eligible=len(eligible), affected=summary["affected_population"],
            old_wall_seconds=summary["seconds"], old_cpu_seconds=summary["cpu_seconds"])
        collected[name] = []
        reusable = previous and previous["groups"][name]["cache_reproduced"]
        if reusable:
            old = previous["groups"][name]
            if old["cache_dir"] != str(cache_dir) or old["samples"] != count or old["sampling_seed"] != seed:
                raise ValueError("Sensitivity reuse population mismatch")
            with np.load(reuse_dir / f"{name}-selection.npz", allow_pickle=False) as archive:
                if not np.array_equal(archive["indices"], status["indices"][selected]):
                    raise ValueError("Sensitivity reuse sample mismatch")
            for filename in sorted(reuse_dir.glob(f"{name}-comparison-*.npz")):
                with np.load(filename, allow_pickle=False) as archive:
                    collected[name].append({key: archive[key] for key in archive.files})
                (output / filename.name).symlink_to(filename.resolve(strict=True))
            populations[name]["reused_exactly_reproduced_comparisons"] = str(reuse_dir)
        else:
            selected = selected[np.argsort(status["circle_slots"][selected], kind="stable")]
        save_npz(output / f"{name}-selection.npz", indices=status["indices"][selected],
            sample_ids=pairs.sample_ids[status["indices"][selected]], cache_rows=selected,
            original_circle_slots=status["circle_slots"][selected])
        if reusable:
            continue
        batches = []
        for slots in np.unique(status["circle_slots"][selected]):
            bucket = selected[status["circle_slots"][selected] == slots]
            batches.extend(bucket[offset:offset+config["metric"]["batch_size"]]
                           for offset in range(0, len(bucket), config["metric"]["batch_size"]))
        for rows in batches:
            indices = status["indices"][rows]
            metric = SceneMetric.from_pairs(pairs, indices, scenes)
            geometry = {key: getattr(metric, key).numpy() for key in ("positions", "circles", "present")}
            padding = int(status["circle_slots"][rows[0]]) - geometry["circles"].shape[1]
            geometry["circles"] = np.pad(geometry["circles"], ((0, 0), (0, padding), (0, 0)))
            geometry["present"] = np.pad(geometry["present"], ((0, 0), (0, padding)))
            geometry["robot_radius"] = metric.robot_radius
            payload = (config, form, kind, geometry, pairs.a0[indices].numpy(), pairs.a1[indices].numpy(), status["fallback"][rows])
            jobs.append((name, indices, payload, cache.discrete.points[rows].numpy(),
                         cache.discrete.velocities[rows].numpy(), status["selected_energy"][rows]))
    if set(populations) != {f"{f}-{k}" for f in ("conformal", "directional") for k in ("soft", "hard")}:
        raise ValueError("All four metric groups required")
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker, initargs=(threads,)) as executor:
        for name, evidence in executor.map(compare_job, jobs):
            number = len(collected[name])
            save_npz(output / f"{name}-comparison-{number:03d}.npz", **evidence)
            collected[name].append(evidence)
            print(json.dumps(dict(group=name, completed=sum(len(e["indices"]) for e in collected[name]),
                                  seconds=time.monotonic() - start)), flush=True)
    reports = {}
    for name, parts in collected.items():
        e = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        before, after = e["physical_minimum_gap_160"] <= 0, e["physical_minimum_gap_1000"] <= 0
        relative_reduction = (e["selected_energy_160"] - e["selected_energy_1000"]) / e["selected_energy_160"]
        absolute_reduction = e["selected_energy_160"] - e["selected_energy_1000"]
        nonzero = e["max_deviation_160"] > 1e-12
        reproduced = bool((e["cache_point_error"] <= 1e-5).all() and
                          (e["cache_velocity_error"] <= 1e-4).all() and
                          (e["cache_energy_relative_error"] <= 1e-7).all())
        decision = sensitivity_decision(e["displacement"], before, after)
        # Conservative bound: all affected samples cost as much as the 1000-step
        # nonconverged sample. Do not scale down by 600/1000 or assume easier IDs.
        estimate = float(e["seconds_per_path_1000"].mean() * populations[name]["affected"] / workers * 1.25)
        reports[name] = dict(**populations[name], samples=count, sampling_seed=seed,
            cache_reproduced=reproduced, cache_point_error=quantiles(e["cache_point_error"]),
            cache_velocity_error=quantiles(e["cache_velocity_error"]),
            cache_energy_relative_error=quantiles(e["cache_energy_relative_error"]),
            energy_relative_reduction=quantiles(relative_reduction), energy_absolute_reduction=quantiles(absolute_reduction),
            displacement_to_straight_deviation_ratio=quantiles(e["displacement"][nonzero] / e["max_deviation_160"][nonzero]),
            ratio_undefined_zero_deviation=int((~nonzero).sum()),
            collision_before=int(before.sum()), collision_after=int(after.sum()),
            collision_removed=int((before & ~after).sum()),
            converged_1000=int(e["converged_1000"].sum()), convergence_fraction_1000=float(e["converged_1000"].mean()),
            hard_initialization_failures_1000=int(e["hard_initialization_failed_1000"].sum()),
            conservative_full_600_wall_seconds=estimate, estimate_workers=workers,
            estimate_explanation="1000-step cost on nonconverged samples applied to every affected ID, divided by workers, plus 25% margin",
            **decision)
        if not reproduced:
            reports[name]["accept_existing_cache"] = False
            reports[name]["blocked"] = "160-step cache reproduction failed; investigate before replacement"
    write_json(output / "sensitivity.json", dict(groups=reports, seconds=time.monotonic() - start,
        collision_definition="original circles, swept spatial segments, stored float32 Hermite curve at 16 subdivisions/interval",
        energy_definition="selected optimized discrete energy before g-arc reparameterization",
        decision_rule="median max-node displacement <= .05 AND p95 <= .2 AND no new physical collisions",
        workers=workers, threads_per_worker=threads))
    print(json.dumps(reports), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--cache-dirs", required=True, nargs=4, type=Path)
    parser.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 1) - 1)))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--reuse-dir", type=Path, help="Reuse only comparisons whose 160-step result already reproduced the cache")
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use snapshot launch_run.sh with GPU none")
    if not 1 <= args.workers <= (os.cpu_count() or 1) or args.threads < 1 or (args.workers + 1) * args.threads > max(2, os.cpu_count() or 1):
        raise ValueError("CPU/worker budget exceeded")
    initialize_worker(args.threads)
    config = json.loads(args.config.read_text())
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    write_json(output / "config.json", config)
    write_json(output / "runtime.json", dict(run_id=os.environ["AG_RUN_ID"], snapshot=os.environ["AG_SNAPSHOT"],
        data_dir=str(args.data_dir), cache_dirs=[str(p) for p in args.cache_dirs], workers=args.workers, threads=args.threads,
        reuse_dir=str(args.reuse_dir) if args.reuse_dir else None))
    run(config, args.data_dir, args.cache_dirs, output, args.workers, args.threads, reuse_dir=args.reuse_dir)


if __name__ == "__main__":
    main()
