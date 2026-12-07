"""T2a full-population geometry scan, path precomputation and audited figures.

All outputs are exclusive-create. Pilot solves sample affected IDs uniformly;
their estimates are explicitly distinguished from full-population statistics.
No training, beta sweep or test-policy evaluation is performed here.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from .data import TrainingPairs
from .metric import SceneMetric
from .paths import DiscretePath, SelectivePath, endpoint_digest
from .run import validate_config, write_json
from .solver import solve
from .t2a import demonstration_statistics, distribution, expand, load_layouts


def save_npz(path, **values):
    with Path(path).open("xb") as handle:
        np.savez_compressed(handle, **values)


def fraction(mask):
    return dict(count=int(np.sum(mask)), fraction=float(np.mean(mask)), denominator=len(mask))


def finite_distribution(values):
    values = np.asarray(values).reshape(-1)
    finite = values[np.isfinite(values)]
    return dict(nonfinite=int(len(values) - len(finite)),
                finite=distribution(finite) if len(finite) else None)


def deviation_causes(scenes, demos, guard):
    """Association, not causal identification: both sides close to the route.

    Also count overlapping guard-inflated circles on opposite sides, a stronger
    obstruction of the protected corridor. Distinct longitudinal positions can
    give two close sides without closing the corridor.
    """
    deviations, bilateral, bridged, counts = [], [], [], []
    for scene, demo in zip(scenes, demos):
        tangent = scene.goal - scene.start
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        signed = (scene.circles[:, :2] - scene.start) @ normal
        gaps = np.abs(signed) - scene.circles[:, 2] - scene.robot_radius
        left, right = np.where((signed > 0) & (gaps < guard))[0], np.where((signed < 0) & (gaps < guard))[0]
        bilateral.append(bool(len(left) and len(right)))
        bridged.append(any(np.linalg.norm(scene.circles[i, :2] - scene.circles[j, :2])
                           < scene.circles[i, 2] + scene.circles[j, 2] + 2 * (scene.robot_radius + guard)
                           for i in left for j in right))
        deviations.append(float(np.abs((np.asarray(demo) - scene.start) @ normal).max()))
        counts.append(len(scene.circles))
    deviations, bilateral, bridged, counts = map(np.asarray, (deviations, bilateral, bridged, counts))
    result = dict(guard=guard, both_sides_within_guard=fraction(bilateral),
                  opposite_guard_discs_overlap=fraction(bridged),
                  interpretation="Measured association; overlap of inflated circles supports corridor obstruction, not a proof of planner causation")
    result["large_deviations"] = {}
    for threshold in (0.10, 0.20, 0.28):
        large = deviations > threshold
        result["large_deviations"][str(threshold)] = dict(
            all=fraction(large), both_sides_among_large=fraction(bilateral[large]) if large.any() else None,
            bridge_among_large=fraction(bridged[large]) if large.any() else None,
            large_given_both_sides=fraction(large[bilateral]) if bilateral.any() else None,
            large_without_both_sides=fraction(large[~bilateral]) if (~bilateral).any() else None)
    result["by_obstacle_count"] = {str(n): dict(layouts=int(np.sum(counts == n)),
        large_fraction=float(np.mean(deviations[counts == n] > 0.28)),
        deviation=distribution(deviations[counts == n])) for n in np.unique(counts)}
    return result


def scan_pairs(pairs, scenes, config, batch_size=256):
    """Sample 255 interior times plus exact endpoints; certify skip by Lipschitz.

    The same grid contains 16 subdivisions per each of 16 knot intervals.
    Interior collision counts are finite-grid measurements, not certificates.
    """
    settings, scale = config["metric"], config["action_scale"]
    intervals = (config["path"]["knots"] - 1) * settings["subdivisions"]
    times = torch.linspace(0, 1, intervals + 1, dtype=torch.float64)
    arrays = {key: [] for key in ("source_gap", "target_gap", "interior_gap", "grid_gap", "lower_bound")}
    start = time.monotonic()
    for offset in range(0, len(pairs.a0), batch_size):
        indices = np.arange(offset, min(offset + batch_size, len(pairs.a0)))
        metric = SceneMetric.from_pairs(pairs, indices, scenes, action_scale=scale, ell=settings["ell"])
        a0, a1 = pairs.a0[indices].double() / scale, pairs.a1[indices].double() / scale
        with torch.no_grad():
            points = a0[:, None] + times[None, :, None, None] * (a1 - a0)[:, None]
            gaps = metric.distances(points).amin((2, 3))
            speed = (scale * (a1 - a0).cumsum(-2)).norm(dim=-1).amax(-1)
            values = dict(source_gap=gaps[:, 0], target_gap=gaps[:, -1],
                interior_gap=gaps[:, 1:-1].amin(-1), grid_gap=gaps.amin(-1),
                lower_bound=gaps.amin(-1) - speed / (2 * intervals))
        for key, value in values.items():
            arrays[key].append(value.numpy())
        if offset % (batch_size * 100) == 0:
            print(json.dumps(dict(scan_completed=offset + len(indices), total=len(pairs.a0),
                                  seconds=time.monotonic() - start)), flush=True)
    return {key: np.concatenate(value) for key, value in arrays.items()}


def scan_summary(arrays, ell):
    endpoints = {}
    for delta in (0., 0.004, 0.008):
        source = arrays["source_gap"] + delta <= 0
        target = arrays["target_gap"] + delta <= 0
        endpoints[str(delta)] = dict(source=fraction(source), target=fraction(target),
                                     hard_to_soft=fraction(source | target))
    return dict(samples=len(arrays["interior_gap"]),
        interior_within_ell=fraction(arrays["interior_gap"] < ell),
        interior_collision=fraction(arrays["interior_gap"] <= 0),
        source_gap=finite_distribution(arrays["source_gap"]),
        target_gap=finite_distribution(arrays["target_gap"]), endpoints=endpoints)


def scan(config, source, output):
    scenes = load_layouts(source)
    demos = json.loads((source / "demonstrations.json").read_text())
    guard = config["planner"]["margin"] + config["planner"]["step_size"]
    write_json(output / "demonstration_statistics.json", {
        split: dict(statistics=demonstration_statistics(scenes[split], demos[split]),
                    deviation_causes=deviation_causes(scenes[split], demos[split], guard))
        for split in ("train", "validation", "test")})
    base = TrainingPairs.load(source / "train_base_pairs.npz")
    reports = {}
    for sigma in (0., 0.5):
        if sigma == 0:
            pairs = base
        else:
            settings = dict(config, noise=dict(config["noise"], sigma=sigma))
            pairs = expand(base, settings)
        arrays = scan_pairs(pairs, scenes["train"], config)
        if sigma == 0:
            arrays = {key: np.repeat(value, config["noise"]["count"]) for key, value in arrays.items()}
        else:
            save_npz(output / "scan_sigma05.npz", **arrays, sample_ids=pairs.sample_ids,
                     endpoint_digest=endpoint_digest(pairs.a0, pairs.a1, pairs.sample_ids))
        reports[str(sigma)] = scan_summary(arrays, config["metric"]["ell"])
        if sigma == 0:
            save_npz(output / "scan_sigma0.npz", **arrays)
    alerts = [dict(sigma=sigma, delta=delta, item=key, **value)
              for sigma, report in reports.items() for delta, record in report["endpoints"].items()
              for key, value in record.items() if value["fraction"] > 0.10]
    write_json(output / "scan_summary.json", dict(reports=reports, alerts_over_ten_percent=alerts,
        grid_intervals=(config["path"]["knots"] - 1) * config["metric"]["subdivisions"],
        sampling="Interior times exclude endpoints; all swept spatial segments checked; no walls",
        sigma0_population="Each unique base pair scanned once then repeated M times, exactly equivalent at sigma=0"))


def group_masks(arrays, settings, kind):
    fallback = ((arrays["source_gap"] + settings["shrink"] <= 0) |
                (arrays["target_gap"] + settings["shrink"] <= 0)) if kind == "hard" else np.zeros(len(arrays["grid_gap"]), bool)
    shrink = np.where(fallback, 0., settings["shrink"]) if kind == "hard" else 0.
    skip = arrays["lower_bound"] + shrink >= settings["ell"]
    return skip, fallback


def stored_minimum(metric, points, velocities, subdivisions):
    """Check physical float32 Hermite interpolation, exactly as training uses."""
    knots = points.shape[1]
    path = DiscretePath(np.linspace(0, 1, knots), points, velocities, np.arange(len(points)).astype(str))
    times = torch.linspace(0, 1, (knots - 1) * subdivisions + 1)
    blocks, _ = path.sample(torch.arange(len(points)).repeat_interleave(len(times)), times.repeat(len(points)))
    blocks = blocks.reshape(len(points), len(times), *points.shape[-2:]).double() / metric.action_scale
    return metric.distances(blocks).amin((1, 2, 3)).numpy()


def path_summary(evidence, kind):
    chosen = np.arange(len(evidence["winner"])), evidence["winner"]
    initial, final = evidence["initial_energy"][:, 0], evidence["selected_energy"]
    finite = np.isfinite(initial) & np.isfinite(final) & (initial > 0)
    hard = ~evidence["fallback"] if kind == "hard" else np.zeros(len(initial), bool)
    soft = ~hard
    return dict(solved=len(initial), converged=fraction(evidence["converged"]),
        selected_iterations=finite_distribution(evidence["iterations"][chosen]),
        all_initial_iterations=finite_distribution(evidence["iterations"]),
        restoration_iterations=finite_distribution(evidence["restoration_iterations"]),
        status_counts={str(k): int(np.sum(evidence["status"][chosen] == k)) for k in range(5)},
        winners={name: fraction(evidence["winner"] == i) for i, name in enumerate(("straight", "via_zero", "negative_gradient"))},
        straight_energy=finite_distribution(initial), optimized_energy=finite_distribution(final),
        energy_relative_reduction_on_finite_straight=finite_distribution((initial[finite] - final[finite]) / initial[finite]),
        energy_relative_reduction_denominator=int(finite.sum()),
        reparameterized_energy=finite_distribution(evidence["reparameterized_energy"]),
        normalized_max_deviation=finite_distribution(evidence["max_deviation"]),
        seconds_per_solved_path=finite_distribution(evidence["seconds_per_path"]),
        hard_initialization_failed=fraction(evidence["hard_initialization_failed"]),
        hard_domain_minimum_gap=finite_distribution(evidence["minimum_gap"][hard]),
        hard_path_nonpositive=fraction(evidence["minimum_gap"][hard] <= 0) if hard.any() else None,
        hard_physical_minimum_gap=finite_distribution(evidence["physical_minimum_gap"][hard]),
        soft_intersecting=fraction(evidence["physical_minimum_gap"][soft] <= 0) if soft.any() else None,
        fallback_solved=fraction(evidence["fallback"]))


def initialize_worker(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def process_cpu_seconds():
    return sum(value.ru_utime + value.ru_stime for value in
               (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)))


def solve_batch(job):
    """Independent CPU job. NumPy payloads avoid implicit shared-memory files."""
    config, form, kind, geometry, a0_array, a1_array, fallback = job
    settings, scale = config["metric"], config["action_scale"]
    a0, a1 = torch.from_numpy(a0_array).double() / scale, torch.from_numpy(a1_array).double() / scale
    count, knots, horizon = len(a0), config["path"]["knots"], config["horizon"]
    points, velocity = np.empty((count, knots, horizon, 2)), np.empty((count, knots, horizon, 2))
    root = SceneMetric(**geometry, action_scale=scale, ell=settings["ell"], form=form)
    evidence = {}
    for use_soft in (False, True) if kind == "hard" else (True,):
        local = np.where(fallback == use_soft)[0] if kind == "hard" else np.arange(count)
        if not len(local):
            continue
        effective_kind = "soft" if use_soft else "hard"
        # Fallback uses original physical circles and the soft group's beta.
        metric = root.select(local, beta=settings[f"beta_{effective_kind}"], kind=effective_kind,
                             shrink=0. if use_soft else settings["shrink"])
        p, v, info = solve(metric, a0[local], a1[local], knots=knots,
            max_iterations=settings["max_iterations"], gradient_tolerance=settings["gradient_tolerance"],
            relative_tolerance=settings["relative_tolerance"], subdivisions=settings["subdivisions"])
        physical_p, physical_v = (p * scale).astype(np.float32), (v * scale).astype(np.float32)
        physical_p[:, 0], physical_p[:, -1] = a0_array[local], a1_array[local]
        points[local], velocity[local] = physical_p, physical_v
        gap = stored_minimum(metric, physical_p, physical_v, settings["subdivisions"])
        info["minimum_gap"], info["physical_minimum_gap"] = gap, gap - metric.shrink
        for key, value in info.items():
            if key not in evidence:
                evidence[key] = np.empty((count, *value.shape[1:]), dtype=value.dtype)
            evidence[key][local] = value
    return points.astype(np.float32), velocity.astype(np.float32), evidence


def paths(config, source, scan_dir, output, form, kind, limit, workers=1, threads=2):
    base = TrainingPairs.load(source / "train_base_pairs.npz")
    pairs = expand(base, config)
    scenes = load_layouts(source)["train"]
    settings, scale = config["metric"], config["action_scale"]
    with np.load(scan_dir / "scan_sigma05.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if str(arrays["endpoint_digest"]) != endpoint_digest(pairs.a0, pairs.a1, pairs.sample_ids):
        raise ValueError("Full scan endpoints differ from this noise library")
    skip, fallback = group_masks(arrays, settings, kind)
    affected = np.where(~skip)[0]
    selected = affected
    if limit and len(selected) > limit:
        selected = np.sort(np.random.default_rng(1823).choice(selected, limit, replace=False))
    save_npz(output / "population_status.npz", sample_ids=pairs.sample_ids,
             skipped=skip, fallback=fallback, selected_indices=selected,
             source_gap=arrays["source_gap"], target_gap=arrays["target_gap"],
             straight_gap=arrays["grid_gap"], skip_lower_bound=arrays["lower_bound"])
    stored_points, stored_velocity, evidence_parts = [], [], []
    batches = [selected[offset:offset + settings["batch_size"]] for offset in range(0, len(selected), settings["batch_size"])]

    def jobs():
        for indices in batches:
            metric = SceneMetric.from_pairs(pairs, indices, scenes)
            geometry = {key: getattr(metric, key).numpy() for key in ("positions", "circles", "present")}
            geometry["robot_radius"] = metric.robot_radius
            yield (config, form, kind, geometry, pairs.a0[indices].numpy(), pairs.a1[indices].numpy(), fallback[indices])

    start, cpu_start = time.monotonic(), process_cpu_seconds()
    context = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_worker, initargs=(threads,)) if workers > 1 else nullcontext(None)
    with context as executor:
        results = executor.map(solve_batch, jobs()) if executor else map(solve_batch, jobs())
        completed = 0
        for indices, (points, velocity, evidence) in zip(batches, results):
            stored_points.append(points)
            stored_velocity.append(velocity)
            evidence.update(fallback=fallback[indices], indices=indices, sample_ids=pairs.sample_ids[indices])
            save_npz(output / f"solver_status_{completed:07d}.npz", **evidence,
                     points=points, velocities=velocity, times=np.linspace(0, 1, config["path"]["knots"]))
            evidence_parts.append(evidence)
            completed += len(indices)
            print(json.dumps(dict(form=form, barrier=kind, solved=completed, total=len(selected),
                                  seconds=time.monotonic() - start)), flush=True)
    evidence = {key: np.concatenate([part[key] for part in evidence_parts]) for key in evidence_parts[0]}
    discrete = DiscretePath(np.linspace(0, 1, config["path"]["knots"]), np.concatenate(stored_points),
                            np.concatenate(stored_velocity), pairs.sample_ids[selected])
    SelectivePath(pairs.a0, pairs.a1, pairs.sample_ids, discrete).save(output / "paths.npz")
    wall, cpu = time.monotonic() - start, process_cpu_seconds() - cpu_start
    multiplier = len(affected) / len(selected)
    summary = dict(form=form, barrier=kind, beta=settings[f"beta_{kind}"], ell=settings["ell"],
        shrink=settings["shrink"] if kind == "hard" else 0.,
        population=len(pairs.a0), skipped=fraction(skip), fallback_population=fraction(fallback),
        affected_population=len(affected), pilot=bool(limit), measured_paths=len(selected),
        selection="uniform without replacement among all affected IDs, RNG 1823" if limit else "all affected IDs",
        solver="independent L-BFGS memory 8, Armijo 22 backtracks, three initializations",
        convergence="gradient_inf <= 1e-4 OR relative energy and max-coordinate step <= 1e-7 for 3 accepted iterations",
        statuses={"0": "gradient tolerance", "1": "small step and energy", "2": "line search failure", "3": "iteration limit", "4": "no feasible hard initial guess"},
        beta_definition="beta*phi(ell/2)=10 per distance term; directional coefficient multiplies grad(d/ell) outer product, whose norm depends on segment geometry",
        continuous_check="16 subdivisions per Hermite interval, all swept spatial segments; finite-grid check, not a between-grid certificate",
        workers=workers, threads_per_worker=threads, seconds=wall, cpu_seconds=cpu,
        estimated_full_wall_seconds=wall * multiplier,
        estimated_full_cpu_seconds=cpu * multiplier, statistics=path_summary(evidence, kind))
    write_json(output / "path_summary.json", summary)


def figures(config, source, scan_dir, path_dirs, output):
    summaries = [json.loads((directory / "path_summary.json").read_text()) for directory in path_dirs]
    cost = dict(estimated_12_group_cpu_seconds=3 * sum(s["estimated_full_cpu_seconds"] for s in summaries),
        estimated_12_group_wall_seconds_serial=3 * sum(s["estimated_full_wall_seconds"] for s in summaries),
        extrapolation="Three betas per form/barrier assumed to cost as much as the single default beta; not measured at other betas")
    write_json(output / "cost_extrapolation.json", cost)
    if importlib.util.find_spec("matplotlib") is None:
        write_json(output / "figures.json", dict(skipped="matplotlib unavailable; no installation"))
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    pairs = expand(TrainingPairs.load(source / "train_base_pairs.npz"), config)
    scenes = {s.layout_id: s for s in load_layouts(source)["train"]}
    paths_by_name = {}
    for directory, summary in zip(path_dirs, summaries):
        if summary["pilot"]:
            raise ValueError("Full comparison figures require full precomputation")
        name = summary["form"] + "_" + summary["barrier"]
        paths_by_name[name] = SelectivePath.load(directory / "paths.npz", pairs.a0, pairs.a1, pairs.sample_ids)
    if len(paths_by_name) != 4:
        raise ValueError("Expected four metric groups")
    with np.load(scan_dir / "scan_sigma05.npz", allow_pickle=False) as archive:
        affected = np.where(archive["interior_gap"] < config["metric"]["ell"])[0]
    indices = np.sort(np.random.default_rng(781).choice(affected, min(10, len(affected)), replace=False))
    from .paths import LinearPath
    paths_by_name = dict(straight=LinearPath(pairs.a0, pairs.a1), **paths_by_name)
    times = [0., 0.25, 0.5, 0.75, 1.]
    for index in indices:
        scene, position = scenes[pairs.layout_ids[index]], pairs.positions[index]
        fig, axes = plt.subplots(5, 5, figsize=(14, 14), sharex=True, sharey=True)
        for row, (name, path) in enumerate(paths_by_name.items()):
            blocks, _ = path.sample([index] * 5, times)
            for col, (s, block) in enumerate(zip(times, blocks.numpy())):
                ax = axes[row, col]
                for cx, cy, radius in scene.circles:
                    ax.add_patch(Circle((cx, cy), radius, color="0.55"))
                    ax.add_patch(Circle((cx, cy), radius + scene.robot_radius, fill=False, linestyle="--", color="0.3"))
                vertices = np.vstack((position, position + block.cumsum(0)))
                ax.plot(vertices[:, 0], vertices[:, 1], "o-", markersize=2)
                ax.plot(*position, "ks", markersize=4)
                ax.plot(*scene.goal, "r*", markersize=7)
                ax.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), aspect="equal")
                if row == 0:
                    ax.set_title(f"s={s:g}")
                if col == 0:
                    ax.set_ylabel(name)
        fig.suptitle(str(pairs.sample_ids[index]))
        fig.tight_layout()
        with (output / f"sample_{index:07d}.png").open("xb") as handle:
            fig.savefig(handle, format="png", dpi=120)
        plt.close(fig)
    write_json(output / "figures.json", dict(sample_ids=pairs.sample_ids[indices].tolist(), count=len(indices)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("scan", "paths", "figures"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--scan-dir", type=Path)
    parser.add_argument("--path-dirs", nargs="*", type=Path)
    parser.add_argument("--form", choices=("conformal", "directional"))
    parser.add_argument("--barrier", choices=("soft", "hard"))
    parser.add_argument("--limit", type=int, default=0, help="pilot affected-sample count; zero means full population")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1, help="independent path batches; parent uses one extra thread budget")
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use snapshot launch_run.sh with GPU none")
    if not 1 <= args.threads <= 48 or args.limit < 0 or args.workers < 1 or (args.workers + 1) * args.threads > 48:
        raise ValueError("Invalid resource or pilot setting")
    config = json.loads(Path(args.config).read_text())
    original = json.loads((args.data_dir / "config.json").read_text())
    for key in ("scene", "planner", "splits", "shifted", "horizon", "action_scale"):
        if config[key] != original[key]:
            raise ValueError(f"Data/config mismatch: {key}")
    validate_config(config)
    if config["noise"]["sigma"] != 0.5 or config["noise"]["mode"] != "library":
        raise ValueError("Diagnostics require the shared sigma=0.5 library")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    write_json(output / "config.json", config)
    write_json(output / "runtime.json", dict(stage=args.stage, threads=args.threads, workers=args.workers, data_dir=str(args.data_dir),
        snapshot=os.environ["AG_SNAPSHOT"], run_id=os.environ["AG_RUN_ID"],
        scan_dir=str(args.scan_dir), path_dirs=[str(p) for p in args.path_dirs or []],
        form=args.form, barrier=args.barrier, limit=args.limit))
    start = time.monotonic()
    if args.stage == "scan":
        scan(config, args.data_dir, output)
    elif args.stage == "paths":
        if args.scan_dir is None or args.form is None or args.barrier is None:
            raise ValueError("Paths require scan-dir, form and barrier")
        paths(config, args.data_dir, args.scan_dir, output, args.form, args.barrier, args.limit, args.workers, args.threads)
    else:
        figures(config, args.data_dir, args.scan_dir, args.path_dirs, output)
    write_json(output / "completion.json", dict(seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
