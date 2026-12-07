"""Audit all 36 formal cells, paired seed summaries, and the frozen toy gate."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from .run import write_json
from .evaluation import aggregate
from .t2a import load_layouts
from .t2b_statistics import METRIC_ARMS, binomial_se, summarize, toy_gate
from .t2b_curves import export_training_curves


ARMS = ("straight", "same-information", *METRIC_ARMS)
SCALARS = ("episode_collision_rate", "reach_rate", "mean_min_clearance", "worst_min_clearance", "mean_steps_to_goal",
           "endpoint_block_collision_rate", "executed_prefix_collision_rate", "mean_executed_steps")


def report(run_dirs, selection_dir, output):
    selection = json.loads((selection_dir / "selection.json").read_text())
    cells, provenance, cohort_ids, noise_by_seed = {}, [], {}, {}
    for directory in run_dirs:
        runtime = json.loads((directory / "runtime.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        if not metrics["test_policy_evaluated"]:
            raise ValueError("Formal results must include tests")
        if not (directory / "completion.json").exists():
            raise ValueError(f"Incomplete run: {directory}")
        config = json.loads((directory / "config.json").read_text())
        if config["training"]["steps"] != 200000 or metrics["noise_seed"] != config["evaluation"]["seed"] + runtime["seed"]:
            raise ValueError("Formal training budget or common-noise seed differs")
        if noise_by_seed.setdefault(runtime["seed"], metrics["noise_seed"]) != metrics["noise_seed"]:
            raise ValueError("Paired arms do not share the same evaluation noise seed")
        layouts = load_layouts(Path(runtime["data_dir"]))
        key = runtime["generator"], runtime["arm"], runtime["seed"]
        if key in cells:
            raise ValueError(f"Duplicate formal model: {key}")
        if runtime["setting"] != selection["selection"][runtime["arm"]]["selected"]["setting"]:
            raise ValueError(f"Formal run differs from validation-selected setting: {key}")
        model_path = Path(runtime["checkpoint"]) if runtime["mode"] == "evaluate" else directory / "model.pt"
        cells[key] = {(r["group"], r["sampling_steps"]): r for r in metrics["rows"]}
        provenance.append(dict(run_dir=str(directory), run_id=runtime["run_id"], snapshot=runtime["snapshot"],
            commit=(directory.parent / "COMMIT").read_text().strip(), generator=key[0], arm=key[1], seed=key[2],
            checkpoint=str(model_path), setting=runtime["setting"]))
        episodes = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
        for row in metrics["rows"]:
            group = row["group"]
            matching = [r for r in episodes if r["sampling_steps"] == row["sampling_steps"] and
                        (r["group"].startswith(group[:-6]) if group.endswith("_pooled") else r["group"] == group)]
            if len({r["layout_id"] for r in matching}) != len(matching):
                raise ValueError("Duplicate episode IDs")
            expected_ids = {scene.layout_id for name, scenes in layouts.items()
                            if (name.startswith(group[:-6]) if group.endswith("_pooled") else name == group)
                            for scene in scenes}
            if {r["layout_id"] for r in matching} != expected_ids:
                raise ValueError("Evaluation does not cover exactly the saved layouts")
            if cohort_ids.setdefault(group, expected_ids) != expected_ids:
                raise ValueError("Paired arms do not share the same evaluation layouts")
            if any((r["generator"], r["arm"], r["seed"]) != key for r in matching):
                raise ValueError("Episode arm/generator/seed differs from run identity")
            probes = [float(s) for s in row["intermediate_block_collision_rate"]]
            recounted = aggregate(matching, probes)
            for field, value in recounted.items():
                if row[field] != value:
                    raise ValueError(f"Episode recount mismatch: {key}, {group}, {field}")
            joint = {str(s): sum(r["endpoint_collision_intermediate_safe_count"][str(s)] for r in matching)
                     / row["generated_blocks"] for s in probes}
            if "endpoint_collision_intermediate_safe_rate" in row and row["endpoint_collision_intermediate_safe_rate"] != joint:
                raise ValueError("Joint endpoint/intermediate block recount mismatch")
            row["endpoint_collision_intermediate_safe_rate"] = joint
    required = {(g, a, s) for g in ("euler", "flow-map") for a in ARMS for s in (0, 1, 2)}
    if set(cells) != required:
        raise ValueError(f"Formal cell mismatch; missing={required-set(cells)}, extra={set(cells)-required}")
    expected_groups = {"validation", "test", "shifted_validation_pooled", "shifted_test_pooled"} | {
        f"shifted_{split}_{level}r" for split in ("validation", "test") for level in ("0.0", "0.5", "1.0", "2.0")}
    expected_keys = {(g, n) for g in expected_groups for n in (1, 2, 5, 10)}
    if any(set(rows) != expected_keys for rows in cells.values()):
        raise ValueError("Missing formal split or sampling count")
    summary_rows, block_rows, gates = [], [], {}
    for generator in ("euler", "flow-map"):
        for arm in ARMS:
            for group, steps in sorted(expected_keys):
                rows = [cells[generator, arm, seed][group, steps] for seed in range(3)]
                base = [cells[generator, "straight", seed][group, steps] for seed in range(3)]
                for metric in SCALARS:
                    values, reference = [r[metric] for r in rows], [r[metric] for r in base]
                    if any(v is None for v in (*values, *reference)):
                        result = dict(mean=None, sd=None, seed_se=None, by_seed=values,
                                      paired_difference_from_straight=None, reason="No reached episodes for at least one seed")
                    else:
                        result = summarize(values, reference)
                    result.update(generator=generator, arm=arm, group=group, sampling_steps=steps, metric=metric)
                    if metric in ("episode_collision_rate", "reach_rate"):
                        result["binomial_se_by_seed"] = [binomial_se(r[metric], r["episodes"]) for r in rows]
                        result["binomial_se_pooled_reference"] = binomial_se(float(np.mean(values)), sum(r["episodes"] for r in rows))
                        result["binomial_caveat"] = "Reference only: shared layouts and four paired severity levels are not independent observations"
                    summary_rows.append(result)
                for probe in rows[0]["intermediate_block_collision_rate"]:
                    values = [r["intermediate_block_collision_rate"][probe] for r in rows]
                    reference = [r["endpoint_block_collision_rate"] for r in rows]
                    block_rows.append(dict(generator=generator, arm=arm, group=group, sampling_steps=steps,
                        probe_time=float(probe), intermediate=summarize(values, [b["intermediate_block_collision_rate"][probe] for b in base]),
                        endpoint=summarize(reference, [b["endpoint_block_collision_rate"] for b in base]),
                        endpoint_minus_intermediate=summarize(np.asarray(reference)-values, np.zeros(3)),
                        endpoint_collision_intermediate_safe=summarize(
                            [r["endpoint_collision_intermediate_safe_rate"][probe] for r in rows],
                            [b["endpoint_collision_intermediate_safe_rate"][probe] for b in base])))
        validation = {a: [cells[generator, a, s]["shifted_validation_pooled", 10]["episode_collision_rate"] for s in range(3)] for a in METRIC_ARMS}
        test = {a: dict(collision=[cells[generator, a, s]["shifted_test_pooled", 10]["episode_collision_rate"] for s in range(3)],
                       reach=[cells[generator, a, s]["shifted_test_pooled", 10]["reach_rate"] for s in range(3)]) for a in ARMS}
        gates[generator] = toy_gate(validation, test)
    write_json(output / "summary.json", dict(rows=summary_rows, block_comparison=block_rows, gates=gates,
        selection=selection, formal_runs=provenance, binomial_note="Binomial SE is descriptive; the gate uses three paired network seeds",
        metric_notes=dict(mean_min_clearance="Mean of each episode's minimum executed swept-segment gap, in scene coordinates",
                          worst_min_clearance="Worst episode gap within each seed; summary is the mean of three seed minima",
                          mean_steps_to_goal="Mean executed action count conditional on reaching the goal")))
    columns = ("generator", "arm", "group", "sampling_steps", "metric", "mean", "sd", "seed_se", "paired_difference", "paired_se", "seed0", "seed1", "seed2", "binomial_se_pooled")
    with (output / "summary.csv").open("x") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in summary_rows:
            difference = row["paired_difference_from_straight"] or {}
            record = {key: row[key] for key in columns[:8]}
            record.update(paired_difference=difference.get("mean"), paired_se=difference.get("se"),
                          binomial_se_pooled=row.get("binomial_se_pooled_reference"),
                          **{f"seed{i}": row["by_seed"][i] for i in range(3)})
            writer.writerow(record)
    with (output / "block_comparison.csv").open("x") as handle:
        columns = ("generator", "arm", "group", "sampling_steps", "probe_time", "intermediate_mean",
                   "endpoint_mean", "endpoint_minus_intermediate_mean", "endpoint_minus_intermediate_se",
                   "endpoint_collision_intermediate_safe_mean", "endpoint_collision_intermediate_safe_seed_se")
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in block_rows:
            record = {key: row[key] for key in columns[:5]}
            record.update(intermediate_mean=row["intermediate"]["mean"], endpoint_mean=row["endpoint"]["mean"],
                endpoint_minus_intermediate_mean=row["endpoint_minus_intermediate"]["mean"],
                endpoint_minus_intermediate_se=row["endpoint_minus_intermediate"]["seed_se"],
                endpoint_collision_intermediate_safe_mean=row["endpoint_collision_intermediate_safe"]["mean"],
                endpoint_collision_intermediate_safe_seed_se=row["endpoint_collision_intermediate_safe"]["seed_se"])
            writer.writerow(record)
    # Compact delivery table retains all splits, severities, generators and NFEs.
    with (output / "results.md").open("x") as handle:
        handle.write("# T2b 正式运行\n\n数值为 3 种子均值。括号为相对直线组差值的配对 SE；碰撞率和到达率用百分数。\n\n")
        handle.write("| 生成器 | 路径 | 步数 | 数据集 | 碰撞率（配对 SE） | 到达率（配对 SE） |\n|---|---|---:|---|---:|---:|\n")
        indexed = {(r["generator"], r["arm"], r["sampling_steps"], r["group"], r["metric"]): r for r in summary_rows}
        for generator in ("euler", "flow-map"):
            for arm in ARMS:
                for steps in (1, 2, 5, 10):
                    for group in ("test", "shifted_test_0.0r", "shifted_test_0.5r", "shifted_test_1.0r", "shifted_test_2.0r", "shifted_test_pooled"):
                        c, r = (indexed[generator, arm, steps, group, m] for m in ("episode_collision_rate", "reach_rate"))
                        handle.write(f"| {generator} | {arm} | {steps} | {group} | {100*c['mean']:.3f} ({100*c['paired_difference_from_straight']['se']:.3f}) | {100*r['mean']:.3f} ({100*r['paired_difference_from_straight']['se']:.3f}) |\n")
        handle.write("\n## 玩具关\n\n```json\n"+json.dumps(gates, ensure_ascii=False, indent=2)+"\n```\n")
    with (output / "results_compact.md").open("x") as handle:
        handle.write("数值为百分数；每格依次为碰撞率±配对 SE / 到达率±配对 SE。配对对象为相同生成器、相同步数的直线组，故直线自身的配对 SE 为 0；其种子间 SE 另见 summary.csv。\n\n")
        handle.write("| 生成器 | 路径 | 步数 | 0R | 0.5R | 1R | 2R | 合并 | 同分布 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for generator in ("euler", "flow-map"):
            for arm in ARMS:
                for steps in (1, 2, 5, 10):
                    cells_text = []
                    for group in ("shifted_test_0.0r", "shifted_test_0.5r", "shifted_test_1.0r", "shifted_test_2.0r", "shifted_test_pooled", "test"):
                        values = [indexed[generator, arm, steps, group, metric] for metric in ("episode_collision_rate", "reach_rate")]
                        cells_text.append(" / ".join(f"{100*v['mean']:.2f}±{100*v['paired_difference_from_straight']['se']:.2f}" for v in values))
                    handle.write(f"| {generator} | {arm} | {steps} | "+" | ".join(cells_text)+" |\n")
    print(json.dumps(gates), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--selection-dir", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use launch_run.sh with GPU none")
    run = Path(os.environ["AG_RUN_DIR"])
    output = run / "outputs"
    report(args.run_dirs, args.selection_dir, output)
    summary = json.loads((output / "summary.json").read_text())
    curves = export_training_curves(summary["formal_runs"], output)
    inventory = []
    for source in sorted(run.parent.glob("*-toy-t2b-*")):
        if source == run or not (source / "COMMIT").exists():
            continue
        exit_file = source / "logs/exit_code"
        code = int(exit_file.read_text()) if exit_file.exists() else None
        entry = dict(run_id=source.name, commit=(source / "COMMIT").read_text().strip(),
            snapshot=(source / "SNAPSHOT_ID").read_text().strip(), exit_code=code,
            command=(source / "command.txt").read_text().strip())
        if code not in (None, 0):
            entry["failure_output"] = "\n".join((source / "logs/run.log").read_text().splitlines()[-120:])
        inventory.append(entry)
    write_json(output / "all_runs.json", dict(runs=inventory, report_run=run.name,
        report_commit=(run / "COMMIT").read_text().strip(), report_snapshot=(run / "SNAPSHOT_ID").read_text().strip()))
    with (output / "all_runs.tsv").open("x") as handle:
        writer = csv.writer(handle, delimiter="\t")
        columns = ("run_id", "commit", "snapshot", "exit_code")
        writer.writerow(columns)
        writer.writerows([[entry[column] for column in columns] for entry in inventory])
    write_json(output / "completion.json", dict(formal_cells=36, episode_recounts_match=True,
        training_curve_models=len(curves), run_inventory_entries=len(inventory)))


if __name__ == "__main__":
    main()
