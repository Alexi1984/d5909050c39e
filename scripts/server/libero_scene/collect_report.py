"""Collect immutable L1 run evidence; never infer unmeasured a--e results."""
import argparse
import json
from pathlib import Path
from common import OUT, ROOT, SUITES, write_json


def read(path):
    with Path(path).open() as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, action="append", default=[])
    args = parser.parse_args()
    source = read(ROOT / "SOURCE.json")
    structure = read(args.structure / "outputs/structure.json")
    replay = read(args.replay / "outputs/replay_summary.json")
    assert len(replay["records"]) == 80
    result = {"download": {k: source[k] for k in ("repo_id", "revision", "total_bytes", "license_metadata",
                                                  "lfs_sha256_checked", "lfs_sha256_mismatches", "free_before", "free_after")},
              "dataset_root": str(ROOT), "structure_run": str(args.structure), "replay_run": str(args.replay),
              "structure": structure["suites"], "replay": {}, "analyses": {}}
    result["structure_example"] = {"root_keys": structure["files"][0]["root_keys"],
                                    "data_attributes": list(structure["files"][0]["data_attrs"]),
                                    "demo": structure["files"][0]["demos"][0]}
    # XML and numeric init_state remain in structure.json, keeping this report small.
    result["structure_example"]["demo"]["attrs"] = list(result["structure_example"]["demo"]["attrs"])
    for suite in SUITES:
        records = [r for r in replay["records"] if r["suite"] == suite]
        assert len(records) == 20
        result["replay"][suite] = {"demos": len(records), "frames": sum(r["frames"] for r in records)}
        for key in ("state_restore_max_abs", "action_rollout_flat_max_abs", "action_rollout_qpos_max_abs",
                    "action_rollout_qvel_max_abs", "action_rollout_time_max_abs", "obs_previous_robot_joint_max_abs",
                    "obs_previous_gripper_joint_max_abs"):
            result["replay"][suite][key] = max(r[key] for r in records)
        for key in ("action_rollout_state_l2", "action_rollout_eef_position_m", "obs_previous_index_position_m",
                    "obs_previous_index_rotation_rad"):
            worst = max(records, key=lambda r: r[key]["quantiles"]["1"])
            result["replay"][suite][key + "_maximum"] = {"value": worst[key]["quantiles"]["1"],
                                                           "task": worst["task"], "demo": worst["demo"]}
    for run in args.analysis:
        analysis = read(run / "outputs/summary.json")
        for suite, stats in analysis["suites"].items():
            assert suite not in result["analyses"]
            result["analyses"][suite] = {"run": str(run), "statistics": stats}
    if len(result["analyses"]) == 4:
        estimates = {}
        for flow_points in (9, 11, 21, 51):
            per_suite = {}
            for suite in SUITES:
                pairs = structure["suites"][suite]["a2a_pairs_with_edge_padding"]
                query_time = result["analyses"][suite]["statistics"]["d_timing"]["seconds_per_query"]
                queries = pairs * 8 * flow_points
                per_suite[suite] = {"pairs": pairs, "pose_queries": queries,
                                    "estimated_single_process_hours": queries * query_time / 3600,
                                    "minimum_distance_float32_bytes_one_channel": queries * 4}
            estimates[str(flow_points)] = {"suites": per_suite,
                "total_pose_queries": sum(v["pose_queries"] for v in per_suite.values()),
                "estimated_single_process_hours": sum(v["estimated_single_process_hours"] for v in per_suite.values()),
                "note": "Extrapolation from measured distance-query loops; excludes state loading, XML setup, path solving and I/O"}
        result["d_four_suite_precompute_estimates"] = estimates
    else:
        result["a_to_e_status"] = "NOT_MEASURED: downstream scene statistics require the replay gate decision"
    write_json(OUT / "report.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
