"""Independent post-hoc recomputation from saved per-frame traces."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def check_trace(trace, summary):
    hits, alternate, pair_hits, maximum = [], [], {}, 0.
    for row in trace:
        eligible = [p for p in row["pairs"] if p["exempt_reason"] is None]
        depths = [p["depth_m"] for p in eligible]
        maximum = max([maximum] + depths)
        hits.append(any(v > .002 for v in depths))
        alternate.append(any((p["nonsupport_depth_m"] if p["actor_kind"] == "held" else p["depth_m"]) > .002 for p in eligible))
        for p in eligible:
            if p["depth_m"] > .002:
                pair_hits.setdefault((p["actor_kind"], p["actor"], p["obstacle"]), []).append(row["step"])
    expected = []
    for key, steps in pair_hits.items():
        cuts = np.r_[0, np.flatnonzero(np.diff(steps) != 1) + 1, len(steps)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            expected.append((*key, steps[a], steps[b-1], int(b-a)))
    actual = [(e["actor_kind"], e["actor"], e["obstacle"], e["start_step"], e["end_step"], e["steps"]) for e in summary["events"]]
    assert sorted(expected) == sorted(actual)
    assert bool(any(hits)) == summary["collided"]
    assert bool(any(alternate)) == summary["collided_exempt_held_support"]
    assert sum(hits) == summary["collision_steps"]
    assert maximum == summary["max_penetration_m"]
    assert len(trace) == summary["sampled_steps"]
    return len(trace)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--safe", action="store_true")
    args = p.parse_args()
    data = json.loads(args.input.read_text())
    n = frames = native_checks = 0
    if args.safe:
        records = [(r["contacts"], r) for r in data["rows"]]
    else:
        records = [(r, None) for t in data["tasks"] for r in t["demos"]]
    for contacts, row in records:
        trace = [json.loads(s) for s in Path(contacts["trace_path"]).read_text().splitlines()]
        frames += check_trace(trace, contacts)
        n += 1
        if row:
            reference = np.array(row["native"]["initial_position"])
            samples = [t for t in trace if "native_obstacle_position" in t]
            values = np.linalg.norm(np.array([t["native_obstacle_position"] for t in samples]) - reference, ord=1, axis=1)
            assert bool(np.any(values > .001)) == row["native"]["collided"]
            assert float(np.max(values)) == row["native"]["max_l1_displacement_m"]
            indices = np.flatnonzero(values > .001)
            assert (samples[indices[0]]["step"] if len(indices) else None) == row["native"]["first_step"]
            native_checks += len(samples)
    result = dict(input=str(args.input), source_run_id=data["run_id"], episodes=n, frames=frames,
                  native_checks=native_checks, all_passed=True, verification_run_id=os.environ["AG_RUN_ID"])
    with (Path(os.environ["AG_RUN_DIR"]) / "outputs/verification.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
