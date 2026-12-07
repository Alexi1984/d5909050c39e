"""Audit and gather L1c outputs, with compact tables for the final handoff."""
import argparse
import json
from pathlib import Path

import numpy as np

from common import OUT, SUITES, summary, write_json


def read(path):
    with Path(path).open() as handle:
        return json.load(handle)


def q(value, multiplier=1):
    return "/".join(f"{value['quantiles'][p] * multiplier:.5g}" for p in ("0.5", "0.95", "0.99", "1"))


def percentages(value, thresholds):
    return "/".join(f"{100 * value[str(t)]['fraction']:.3f}" for t in thresholds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, action="append", required=True)
    parser.add_argument("--scale", type=Path, required=True)
    parser.add_argument("--short", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    args = parser.parse_args()
    result = {"analysis": {}, "task_geometry": {}, "scale_run": str(args.scale), "short_run": str(args.short),
              "structure_run": str(args.structure), "validation": {}}
    all_c_p, all_c_r = [], []
    for run in args.analysis:
        assert (run / "logs/exit_code").read_text().strip() == "0", run
        data = read(run / "outputs/summary.json")
        for suite, stats in data["suites"].items():
            assert suite not in result["analysis"]
            assert stats["tasks"] == 10 and stats["demos"] == (500 if suite == "libero_spatial" else 50)
            result["analysis"][suite] = {"run": str(run), "statistics": stats}
            result["task_geometry"][suite] = {}
            frames = pairs = full = 0
            for npz in sorted((run / "outputs" / suite).glob("*/*.npz")):
                record = read(npz.with_suffix(".json"))
                result["task_geometry"][suite][record["task"]] = record["metadata"]
                with np.load(npz, allow_pickle=False) as arrays:
                    n = len(arrays["eef_position"])
                    assert arrays["pair_distance_m"].shape == (n - 1, 11, 8, 2)
                    assert np.isfinite(arrays["pair_distance_m"]).all()
                    assert np.isfinite(arrays["object_position_quaternion_wxyz"]).all()
                    np.testing.assert_array_equal(arrays["full_window_mask"], (np.arange(n - 1) >= 7) & (np.arange(n - 1) + 8 < n))
                    frames += n
                    pairs += n - 1
                    full += arrays["full_window_mask"].sum()
                    all_c_p.append(arrays["position_error_m"])
                    all_c_r.append(arrays["orientation_error_rad"])
            assert (frames, pairs, full) == (stats["frames"], stats["pairs"], stats["full_window_pairs"])
            result["validation"][suite] = {"frames": frames, "pairs": pairs, "full_window_pairs": full,
                "maximum_brute_and_identity_error_m": stats["maximum_brute_and_identity_error_m"]}
    assert set(result["analysis"]) == set(SUITES)
    result["c_pooled_analyzed_demos"] = {
        "scope": "650 analyzed demos, spatial all and other suites 5/task; descriptive pooled sample, not a population estimate",
        "position_error_m_by_step": [summary(v[np.isfinite(v)]) for v in np.concatenate(all_c_p).T],
        "orientation_error_rad_by_step": [summary(v[np.isfinite(v)]) for v in np.concatenate(all_c_r).T]}
    for run in (args.scale, args.short):
        assert (run / "logs/exit_code").read_text().strip() == "0", run
    scale = read(args.scale / "outputs/scale_summary.json")
    short = read(args.short / "outputs/short_replay_summary.json")
    assert len(scale["records"]) == 40 and sum(r["demos"] for r in scale["records"]) == 2000
    assert len(short["records"]) == 80
    assert max(r["state_restore_max_abs"] for r in scale["records"]) == 0
    result["scale"], result["short_replay"] = scale, short
    result["run_provenance"] = {str(run): {"commit": (run / "COMMIT").read_text().strip(),
        "snapshot": (run / "SNAPSHOT_ID").read_text().strip()} for run in args.analysis + [args.scale, args.short]}
    worst = {}
    windows = 0
    for file in sorted((args.short / "outputs").glob("*.npz")):
        with np.load(file, allow_pickle=False) as arrays:
            windows += len(arrays["starts"])
            for name in ("position_error_m", "orientation_error_rad"):
                values = arrays[name][1]  # with_reset
                index = np.unravel_index(np.argmax(values), values.shape)
                value = float(values[index])
                if name not in worst or value > worst[name]["value"]:
                    worst[name] = {"value": value, "file": str(file), "t": int(arrays["starts"][index[0]]), "k": int(index[1]) + 1}
    assert windows == short["all_suites"]["windows"]
    result["short_with_reset_worst"] = worst
    structure = read(args.structure / "outputs/structure.json")
    result["four_suite_precompute_estimates"] = {}
    for flow_points in (9, 11, 21, 51):
        per_suite = {}
        for suite in SUITES:
            pairs = structure["suites"][suite]["a2a_pairs_with_edge_padding"]
            query_time = result["analysis"][suite]["statistics"]["d_pair_timing"]["seconds_per_query"]
            queries = pairs * 8 * flow_points
            per_suite[suite] = {"pairs": pairs, "pose_queries": queries, "single_worker_hours": queries * query_time / 3600,
                                "minimum_distance_bytes_two_float32_channels": queries * 8}
        hours = sum(v["single_worker_hours"] for v in per_suite.values())
        result["four_suite_precompute_estimates"][str(flow_points)] = {"suites": per_suite,
            "pose_queries": sum(v["pose_queries"] for v in per_suite.values()), "single_worker_hours": hours,
            "ideal_ten_worker_hours": hours / 10,
            "note": "Extrapolation of paired-channel distance queries only, excludes path solving, setup, integration, IO and parallel overhead"}
    write_json(OUT / "l1c_report.json", result)

    lines = ["L1c: all values measured except labelled compute extrapolations.",
             "Quantile order: p50/p95/p99/max. Distances/positions mm; rotations rad. Threshold comparisons strict <.",
             "a: suite channel frames q(frame minimum) fractions at <0/<1cm/<2cm/<5cm (%)"]
    for suite in SUITES:
        s = result["analysis"][suite]["statistics"]
        for channel, stats in s["metrics"].items():
            lines.append(f"{suite} {channel} {s['frames']} {q(stats['a_frame_minimum_m'], 1000)} "
                         + percentages(stats["a_frame_thresholds_m"], (0., .01, .02, .05)))
            lines.append("  a_min_p01_p05_mm " + "/".join(f"{1000 * stats['a_frame_minimum_m']['quantiles'][p]:.5g}" for p in ("0", "0.01", "0.05")))
    lines.append("b/e: suite channel scope count start/end/either endpoint/middle fractions <0/<1mm/<2mm/<5mm/<1cm/<2cm/<5cm (%)")
    for suite in SUITES:
        s = result["analysis"][suite]["statistics"]
        for channel, stats in s["metrics"].items():
            for scope, values, count in (("all", stats, s["pairs"]), ("full", stats["full_window_only"], s["full_window_pairs"])):
                lines.append(f"{suite} {channel} {scope} {count}")
                for name in ("b_start_thresholds_m", "b_end_thresholds_m", "b_either_endpoint_thresholds_m", "e_middle_thresholds_m"):
                    lines.append("  " + name + " " + percentages(values[name], (0., .001, .002, .005, .01, .02, .05)))
    lines.append("c: suite k position mm / rotation rad (each p50/p95/p99/max)")
    for suite in SUITES:
        stats = result["analysis"][suite]["statistics"]
        for k in range(8):
            lines.append(f"{suite} {k+1} {q(stats['c_position_error_m_by_step'][k], 1000)} | {q(stats['c_orientation_error_rad_by_step'][k])}")
    stats = result["c_pooled_analyzed_demos"]
    for k in range(8):
        lines.append(f"ALL {k+1} {q(stats['position_error_m_by_step'][k], 1000)} | {q(stats['orientation_error_rad_by_step'][k])}")
    lines.append("d: suite paired-channel query microseconds / native-call loop microseconds")
    for suite in SUITES:
        stats = result["analysis"][suite]["statistics"]
        lines.append(f"{suite} {1e6*stats['d_pair_timing']['seconds_per_query']:.4f} / {1e6*stats['d_timing']['native_loop_seconds_per_call']:.4f}")
    lines.append(json.dumps(result["four_suite_precompute_estimates"]))
    lines.append("scale: suite component epsilon valid_count excluded_count p50/p95/p99/max")
    for suite, values in list(scale["suites"].items()) + [("ALL", scale["all_suites"])]:
        for component, stats in values.items():
            for key, values in stats.items():
                if key.startswith("nominal_gt_"):
                    lines.append(f"{suite} {component} {key} {values['valid_count']} {values['excluded_count']} {q(values['ratio'])}")
    lines.append("f and paired c/L1b: suite variant k position mm | rotation rad (p50/p95/p99/max)")
    lines.append("WORST " + json.dumps(worst))
    for suite, stats in list(short["suites"].items()) + [("ALL", short["all_suites"])]:
        for variant, values in stats["variants"].items():
            for k in range(8):
                lines.append(f"{suite} {variant} {k+1} {q(values['position_error_m_by_step'][k], 1000)} | {q(values['orientation_error_rad_by_step'][k])}")
    for suite, tasks in result["task_geometry"].items():
        lines.append("GEOMETRY " + suite)
        for task, metadata in tasks.items():
            lines.append(json.dumps({"task": task, "excluded": metadata["excluded_movable_targets"],
                "fixtures": metadata["fixtures_retained_even_if_targets"], "obstacle_groups": metadata["obstacle_groups"]}))
    with (OUT / "handoff.txt").open("x") as handle:
        handle.write("\n".join(lines) + "\n")
    print("L1C_REPORT_OK", json.dumps(result["validation"], default=int), flush=True)


if __name__ == "__main__":
    main()
