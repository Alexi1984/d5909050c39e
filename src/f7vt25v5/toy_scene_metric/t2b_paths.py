"""Full train/validation path caches using the unchanged T2a solver."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .data import TrainingPairs
from .diagnostics import group_masks, initialize_worker, path_summary, process_cpu_seconds, save_npz, scan_pairs, solve_batch
from .metric import SceneMetric
from .paths import DiscretePath, SelectivePath, endpoint_digest
from .run import write_json
from .t2a import load_layouts


def build_cache(config, source, output, split, form, kind, workers, threads, scan_dir=None):
    pairs = TrainingPairs.load(source / f"{split}_pairs.npz")
    scenes = load_layouts(source)[split]
    if scan_dir is None:
        arrays = scan_pairs(pairs, scenes, config)
        save_npz(output / "scan.npz", **arrays, sample_ids=pairs.sample_ids,
                 endpoint_digest=endpoint_digest(pairs.a0, pairs.a1, pairs.sample_ids))
    else:
        filename = scan_dir / "scan.npz"
        if not filename.exists():
            filename = scan_dir / "scan_sigma05.npz"
        with np.load(filename, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if str(arrays["endpoint_digest"]) != endpoint_digest(pairs.a0, pairs.a1, pairs.sample_ids):
            raise ValueError("Scan endpoints differ from requested split")
    settings = config["metric"]
    skip, fallback = group_masks(arrays, settings, kind)
    if fallback.mean() > .1:
        raise RuntimeError("Hard-to-soft fallback exceeds configured 10% limit")
    selected = np.flatnonzero(~skip)
    save_npz(output / "population_status.npz", sample_ids=pairs.sample_ids, skipped=skip,
             fallback=fallback, selected_indices=selected, source_gap=arrays["source_gap"], target_gap=arrays["target_gap"])
    batches = [selected[start:start + settings["batch_size"]] for start in range(0, len(selected), settings["batch_size"])]

    def jobs():
        for indices in batches:
            metric = SceneMetric.from_pairs(pairs, indices, scenes)
            geometry = {key: getattr(metric, key).numpy() for key in ("positions", "circles", "present")}
            geometry["robot_radius"] = metric.robot_radius
            yield (config, form, kind, geometry, pairs.a0[indices].numpy(), pairs.a1[indices].numpy(), fallback[indices])

    start, cpu_start = time.monotonic(), process_cpu_seconds()
    points_parts, velocity_parts, status_parts = [], [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker, initargs=(threads,)) as executor:
        completed = 0
        for indices, (points, velocities, evidence) in zip(batches, executor.map(solve_batch, jobs())):
            evidence.update(indices=indices, sample_ids=pairs.sample_ids[indices], fallback=fallback[indices])
            save_npz(output / f"solver_status_{completed:07d}.npz", **evidence, points=points,
                     velocities=velocities, times=np.linspace(0, 1, config["path"]["knots"]))
            points_parts.append(points); velocity_parts.append(velocities); status_parts.append(evidence)
            completed += len(indices)
            print(json.dumps(dict(split=split, form=form, barrier=kind, completed=completed,
                                  total=len(selected), seconds=time.monotonic()-start)), flush=True)
    if not points_parts:
        raise ValueError("No affected samples; use linear path directly")
    evidence = {key: np.concatenate([part[key] for part in status_parts]) for key in status_parts[0]}
    discrete = DiscretePath(np.linspace(0, 1, config["path"]["knots"]), np.concatenate(points_parts),
                            np.concatenate(velocity_parts), pairs.sample_ids[selected])
    SelectivePath(pairs.a0, pairs.a1, pairs.sample_ids, discrete).save(output / "paths.npz")
    physical_endpoints_free = (arrays["source_gap"][selected] > 0) & (arrays["target_gap"][selected] > 0)
    newly_intersecting = physical_endpoints_free & (evidence["physical_minimum_gap"] <= 0)
    hard = ~fallback[selected] if kind == "hard" else np.zeros(len(selected), bool)
    report = dict(split=split, form=form, barrier=kind, beta=settings[f"beta_{kind}"],
        max_iterations=settings["max_iterations"], population=len(pairs.a0), affected_population=len(selected),
        skipped=int(skip.sum()), fallback=int(fallback.sum()), workers=workers, threads=threads,
        seconds=time.monotonic()-start, cpu_seconds=process_cpu_seconds()-cpu_start,
        hard_initialization_failed=int(evidence["hard_initialization_failed"].sum()),
        hard_domain_nonpositive=int(np.sum(hard & (evidence["minimum_gap"] <= 0))),
        physical_intersecting_with_free_endpoints=int(newly_intersecting.sum()),
        final_check="stored float32 Hermite curve, 16 subdivisions/interval, swept spatial segments; finite-grid measurement",
        statistics=path_summary(evidence, kind))
    write_json(output / "path_summary.json", report)
    if report["hard_initialization_failed"] or report["hard_domain_nonpositive"]:
        raise RuntimeError("Final hard-domain check failed; inspect path_summary.json")
    return report
