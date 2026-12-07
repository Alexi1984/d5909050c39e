"""Recount validation episodes and export loss curves without new packages."""

import argparse
import csv
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path

import numpy as np

from .run import write_json
from .t2a import distribution, load_layouts


def loss_svg(rows, destination, title, selected_step):
    """Dependency-free SVG of the actual logged train/validation curves."""
    values = [r[key] for r in rows for key in ("normalized_train_mse", "normalized_val_mse")]
    if min(values) <= 0 or not np.isfinite(values).all():
        raise ValueError("Log loss plot requires finite positive MSE")
    lo, hi = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
    hi = max(hi, lo + 1)
    last = rows[-1]["step"]
    x = lambda step: 75 + 610 * step / last
    y = lambda value: 340 - 275 * (math.log10(value) - lo) / (hi - lo)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="740" height="410" viewBox="0 0 740 410">',
        '<rect width="740" height="410" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#222">',
        f'<text x="370" y="22" text-anchor="middle">{escape(title)}</text>',
        '<text x="370" y="395" text-anchor="middle">Training steps</text>',
        '<text transform="translate(18 210) rotate(-90)" text-anchor="middle">Normalized FM MSE (log scale)</text>']
    for exponent in range(lo, hi + 1):
        value, pos = 10 ** exponent, y(10 ** exponent)
        parts += [f'<path d="M75 {pos:.2f} H685" stroke="#ddd"/>',
                  f'<text x="67" y="{pos + 4:.2f}" text-anchor="end">{value:g}</text>']
    for step in np.linspace(0, last, 6):
        pos = x(step)
        parts += [f'<path d="M{pos:.2f} 65 V340" stroke="#eee"/>',
                  f'<text x="{pos:.2f}" y="360" text-anchor="middle">{step / 1000:g}k</text>']
    for key, color, label, legend in (("normalized_train_mse", "#2463bc", "train", 250),
                                      ("normalized_val_mse", "#cf4c29", "validation", 370)):
        points = " ".join(f'{x(r["step"]):.2f},{y(r[key]):.2f}' for r in rows)
        parts += [f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.4"/>',
                  f'<text x="{legend}" y="46" fill="{color}">{label}</text>']
    parts += [f'<path d="M{x(selected_step):.2f} 65 V340" stroke="#555" stroke-dasharray="4 4"/>',
              '<path d="M75 65 V340 H685" fill="none" stroke="#222"/>', '</g></svg>']
    with destination.open("x") as handle:
        handle.write("\n".join(parts))


def audit_baseline(source, layouts, demos, output):
    config = json.loads((source / "config.json").read_text())
    metrics = json.loads((source / "metrics.json").read_text())
    episodes = [json.loads(line) for line in (source / "episodes.jsonl").read_text().splitlines()]
    if any(row["group"] != "validation" and not row["group"].startswith("shifted_validation_") for row in episodes):
        raise ValueError("Unexpected non-validation policy evaluation")
    rows = []
    for row in metrics["rows"]:
        matching = [r for r in episodes if r["group"] == row["group"] and r["euler_steps"] == row["euler_steps"]]
        if len({r["layout_id"] for r in matching}) != len(matching):
            raise ValueError("Duplicate episode ID")
        collision, reached = sum(r["collision"] for r in matching), sum(r["reached"] for r in matching)
        if (len(matching), collision, reached) != (row["episodes"], row["collision_episodes"], row["reached_episodes"]):
            raise ValueError("Reported metrics disagree with episode recount")
        rows.append(dict(group=row["group"], euler_steps=row["euler_steps"], n=len(matching),
                         collision=collision, reached=reached, collision_rate=collision / len(matching),
                         reach_rate=reached / len(matching)))
    iid = {r["layout_id"]: r for r in episodes if r["group"] == "validation" and r["euler_steps"] == 10}
    deviations = {}
    for scene, demo in zip(layouts["validation"], demos["validation"]):
        tangent = scene.goal - scene.start
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        deviations[scene.layout_id] = float(np.abs((np.asarray(demo) - scene.start) @ normal).max())
    strata = {}
    for name, chosen in [(f"obstacles_{n}", [s for s in layouts["validation"] if len(s.circles) == n]) for n in (1, 2, 3)] + [
            ("demo_deviation_gt_028", [s for s in layouts["validation"] if deviations[s.layout_id] > 0.28]),
            ("demo_deviation_le_028", [s for s in layouts["validation"] if deviations[s.layout_id] <= 0.28])]:
        strata[name] = dict(n=len(chosen), collision=sum(iid[s.layout_id]["collision"] for s in chosen),
                            reached=sum(iid[s.layout_id]["reached"] for s in chosen))
    log = [json.loads(line) for line in (source / "training.jsonl").read_text().splitlines()]
    curve = source.parent.name + "-loss.svg"
    loss_svg(log, output / curve, source.parent.name, metrics["training"]["selected_step"])
    landmarks = [log[0], *[r for r in log if r["step"] in (10000, 50000, 100000, 150000, 200000)], log[-1]]
    return dict(run_id=source.parent.name, source=str(source), config=config, rows=rows, iid_euler10_strata=strata,
        training=metrics["training"], evaluation_seconds=metrics["evaluation_seconds"],
        completion=json.loads((source / "completion.json").read_text()),
        curve=curve, curve_points=len(log), loss_landmarks=landmarks, episode_recount_matches=True), iid


def audit_paths(directories, data_source):
    """Reload the training API, verify complete coverage and recount raw states."""
    import torch
    from .data import TrainingPairs
    from .paths import SelectivePath
    from .t2a import expand
    torch.set_num_threads(2)
    config = json.loads((directories[0] / "config.json").read_text())
    pairs = expand(TrainingPairs.load(data_source / "train_base_pairs.npz"), config)
    reports = []
    for source in directories:
        summary = json.loads((source / "path_summary.json").read_text())
        if summary["pilot"]:
            raise ValueError("Full audit cannot accept pilot caches")
        with np.load(source / "population_status.npz", allow_pickle=False) as archive:
            population = {key: archive[key] for key in archive.files}
        np.testing.assert_array_equal(population["sample_ids"], pairs.sample_ids)
        selected = np.where(~population["skipped"])[0]
        path = SelectivePath.load(source / "paths.npz", pairs.a0, pairs.a1, pairs.sample_ids)
        np.testing.assert_array_equal(path.stored_indices.numpy(), selected)
        np.testing.assert_array_equal(path.discrete.points[:, 0].numpy(), pairs.a0[selected].numpy())
        np.testing.assert_array_equal(path.discrete.points[:, -1].numpy(), pairs.a1[selected].numpy())
        offset, converged, collision, avoidable, hard_bad, failed = 0, 0, 0, 0, 0, 0
        energies = {key: [] for key in ("straight", "optimized", "reparameterized", "minimum_gap", "fallback")}
        for shard in sorted(source.glob("solver_status_*.npz")):
            with np.load(shard, allow_pickle=False) as a:
                indices = a["indices"]
                following = offset + len(indices)
                np.testing.assert_array_equal(indices, selected[offset:following])
                np.testing.assert_array_equal(a["sample_ids"], pairs.sample_ids[indices])
                np.testing.assert_array_equal(a["points"], path.discrete.points[offset:following].numpy())
                np.testing.assert_array_equal(a["velocities"], path.discrete.velocities[offset:following].numpy())
                np.testing.assert_array_equal(a["selected_energy"], a["optimized_energy"].min(axis=1))
                chosen_status = a["status"][np.arange(len(indices)), a["winner"]]
                np.testing.assert_array_equal(a["converged"], (chosen_status == 0) | (chosen_status == 1))
                intersects = a["physical_minimum_gap"] <= 0
                endpoint_free = (population["source_gap"][indices] > 0) & (population["target_gap"][indices] > 0)
                collision += int(intersects.sum())
                avoidable += int((intersects & endpoint_free).sum())
                converged += int(a["converged"].sum())
                hard_bad += int(((a["minimum_gap"] <= 0) & ~a["fallback"]).sum()) if summary["barrier"] == "hard" else 0
                failed += int(a["hard_initialization_failed"].sum())
                for key, values in (("straight", a["initial_energy"][:, 0]),
                                    ("optimized", a["selected_energy"]),
                                    ("reparameterized", a["reparameterized_energy"]),
                                    ("minimum_gap", a["minimum_gap"]), ("fallback", a["fallback"])):
                    energies[key].append(values.copy())
                offset = following
        if offset != len(selected) or converged != summary["statistics"]["converged"]["count"]:
            raise ValueError("Incomplete shards or inconsistent convergence summary")
        energies = {key: np.concatenate(value) for key, value in energies.items()}
        before, after = energies["optimized"], energies["reparameterized"]
        finite = np.isfinite(before) & np.isfinite(after) & (before > 0)
        straight_finite = np.isfinite(energies["straight"]) & np.isfinite(after)
        ratio = after[finite] / before[finite]
        worst = np.argsort(after)[-10:][::-1]
        energy_audit = dict(
            scope="Simpson discrete energy before and after g-arc resampling; this changes parameterization and discretization",
            finite_ratio_samples=int(finite.sum()), nonfinite_after=int((~np.isfinite(after)).sum()),
            ratio=distribution(ratio),
            ratio_exceeds={str(level): int(np.sum(ratio > level)) for level in (1., 2., 10., 100.)},
            finite_straight_samples=int(straight_finite.sum()),
            above_original_straight=int(np.sum(after[straight_finite] > energies["straight"][straight_finite])),
            largest_reparameterized_energy=[dict(sample_id=str(pairs.sample_ids[selected[i]]),
                optimized=float(before[i]), reparameterized=float(after[i]),
                source_physical_gap=float(population["source_gap"][selected[i]]),
                minimum_domain_gap=float(energies["minimum_gap"][i]), fallback=bool(energies["fallback"][i]))
                for i in worst])
        digest = hashlib.sha256()
        with (source / "paths.npz").open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        reports.append(dict(run_id=source.parent.name, population=len(pairs.a0), stored=offset,
            skipped=int(population["skipped"].sum()), archive_sha256=digest.hexdigest(),
            noisy_endpoints_exact=True, shard_cache_identity_exact=True, all_samples_accounted_for=True,
            converged_solved=converged, hard_initialization_failed=failed, hard_domain_nonpositive=hard_bad,
            physical_intersecting=collision, physical_intersecting_fraction=collision / len(pairs.a0),
            intersecting_with_both_physical_endpoints_free=avoidable, reparameterization_energy=energy_audit))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--baseline-dirs", required=True, nargs="+", type=Path)
    parser.add_argument("--path-dirs", nargs="*", type=Path)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use snapshot launch_run.sh with GPU none")
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    layouts = load_layouts(args.data_dir)
    demos = json.loads((args.data_dir / "demonstrations.json").read_text())
    reports, records = [], []
    for source in args.baseline_dirs:
        report, iid = audit_baseline(source, layouts, demos, output)
        reports.append(report)
        records.append(iid)
    paired = []
    for i, left in enumerate(records):
        for j in range(i + 1, len(records)):
            right = records[j]
            if left.keys() != right.keys():
                raise ValueError("Validation IDs differ between runs")
            paired.append(dict(left=reports[i]["run_id"], right=reports[j]["run_id"], n=len(left),
                right_only_success=sum(not left[k]["reached"] and right[k]["reached"] for k in left),
                left_only_success=sum(left[k]["reached"] and not right[k]["reached"] for k in left)))
    write_json(output / "baseline_audit.json", dict(runs=reports, paired_euler10_iid=paired,
               uncertainty="Single model seed, one episode noise stream per layout; no across-seed method claim"))
    if args.path_dirs:
        write_json(output / "path_audit.json", dict(groups=audit_paths(args.path_dirs, args.data_dir)))
    with (output / "validation_results.csv").open("x") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run_id", "group", "euler_steps", "n", "collision", "reached", "collision_rate", "reach_rate"])
        writer.writeheader()
        for report in reports:
            writer.writerows(dict(run_id=report["run_id"], **row) for row in report["rows"])
    print(json.dumps(dict(runs=len(reports), all_episode_counts_match=True, svg_curves=len(reports))), flush=True)


if __name__ == "__main__":
    main()
