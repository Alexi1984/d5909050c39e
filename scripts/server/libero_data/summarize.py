"""Read existing L3 evidence; write a new concise machine-readable summary."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.server.libero_data.format import write_json


def distribution(x):
    x = np.asarray(x, float)
    return {"n": int(x.size), "mean": float(x.mean()), "min": float(x.min()),
            "p50": float(np.quantile(x, .5)), "p95": float(np.quantile(x, .95)), "max": float(x.max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--old-comparison", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--throughput", type=Path)
    p.add_argument("--smoke", type=Path, action="append", default=[])
    args = p.parse_args()
    manifest = json.loads((args.dataset / "meta/scene_index.json").read_text())
    records = manifest["episodes"]
    result = {"dataset": str(args.dataset), "bytes": sum(p.stat().st_size for p in args.dataset.rglob("*") if p.is_file()),
        "ready": json.loads((args.dataset / "meta/READY.json").read_text()), "episodes": len(records),
        "frames": sum(e["length"] for e in records), "drop_counts": {
            k: distribution([e[k] for e in records]) for k in ("dropped_training_pairs", "other_dropped_frames")},
        "recovery": {k: distribution([e[k] for e in records]) for k in ("state_restore_max_abs", "free_object_qpos_pose_max_abs", "eef_position_max_m", "eef_rotation_max_rad")},
        "suites": {s: {"episodes": sum(e["suite"] == s for e in records), "frames": sum(e["length"] for e in records if e["suite"] == s)} for s in sorted({e["suite"] for e in records})}}
    align = json.loads(args.alignment.read_text())
    result["alignment"] = {"passed": align["passed"], "run_id": align["run_id"], "seconds": align["seconds"],
        "frames": sum(e["frames_checked"] for e in align["records"]),
        "image_mae": distribution([p["candidates"][p["best"]]["mae"] for e in align["records"] for p in e["pixel_samples"]]),
        "best_direction_counts": {k: sum(p["best"] == k for e in align["records"] for p in e["pixel_samples"]) for k in ("identity", "flip_ud", "flip_lr", "rotate_180")},
        "obs_field_sets": sorted({tuple(e["obs_fields"]) for e in align["records"]}),
        "rgb_better_than_bgr_samples": sum(p["candidates"][p["best"]]["mae"] < p["best_bgr_mae"] for e in align["records"] for p in e["pixel_samples"])}
    if args.old_comparison:
        pairs = json.loads(args.old_comparison.read_text())["records"]
        result["old_pairs"] = {}
        for suite in sorted({e["suite"] for e in pairs}):
            rows = [e for e in pairs if e["suite"] == suite]
            result["old_pairs"][suite] = {"episodes": len(rows), "action_max_abs": max(e["action_max_abs_all_channels"] for e in rows),
                "position_error_m": distribution([x for e in rows for x in e["sampled_position_error_m"]]),
                "rotation_error_rad": distribution([x for e in rows for x in e["sampled_rotation_error_rad"]]),
                "gripper_abs": distribution([x for e in rows for x in e["sampled_gripper_abs"]]),
                "pixel_mae": distribution([x["mae"] for e in rows for x in e["pixel_comparison"]]),
                "official_removed_rows": sum(len(e["skipped_official_actions"]) for e in rows)}
    for key in ("audit", "throughput"):
        path = getattr(args, key)
        if path:
            result[key] = json.loads(path.read_text())
    result["smokes"] = []
    for run in args.smoke:
        files = list((run / "outputs").rglob("logs.json.txt"))
        assert len(files) == 1
        rows = [json.loads(line) for line in files[0].read_text().splitlines()]
        assert len(rows) == 20 and [r["global_step"] for r in rows] == list(range(20))
        assert all(np.isfinite(r["train_loss"]) for r in rows)
        result["smokes"].append({"run_id": run.name, "loss": distribution([r["train_loss"] for r in rows]),
                                 "steps": len(rows), "exit_code": (run / "logs/exit_code").read_text().strip()})
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
