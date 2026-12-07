"""Verify the first post-grasp gripper intervention against B's exact recorded controls."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from compare_stage_replays import episodes, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("pairs", nargs="+", help="noise-series:base-B-run:gripper-intervention-run")
    args = parser.parse_args()
    cases = {(c["suite"], c["level"], c["task_id"]): c for c in read(args.audit)["scenarios"]}
    scenario = ("safelibero_goal", "II", 1)
    root = Path(os.environ["AG_RUNS"])
    results = {}
    for spec in args.pairs:
        series, base_id, test_id = spec.split(":")
        assert series not in results
        for name in (base_id, test_id):
            assert read(root / name / "outputs/evaluation.json")["isolated_trials"]
        base, test = (episodes(root, name, cases, False, scenario, int(series), {}) for name in (base_id, test_id))
        events = defaultdict(list)
        for line in (root / test_id / "outputs/gripper_override.jsonl").read_bytes().splitlines():
            event = json.loads(line)
            events[event["trial"]].append(event)
        assert set(events).issubset(test)
        rows = []
        for trial in sorted(base):
            before, after = base[trial], test[trial]
            ob, b_noise, actions, positions = before
            ot, t_noise, new_actions, new_positions = after
            for x, y in zip(b_noise, t_noise):
                assert x["seed"] == y["seed"] and x["noise_hash"] == y["noise_hash"]
            assert b_noise[0]["start_hash"] == t_noise[0]["start_hash"]
            assert ob["grasp_step"] == ot["grasp_step"]
            start = 8 * (ot["grasp_step"] // 8 + 1) if ot["grasp_step"] is not None else len(new_actions)
            end = min(start + 8, len(new_actions))
            seen = events[trial]
            assert [e["step"] for e in seen] == list(range(start, end))
            changed = [e["step"] for e in seen if e["raw_open"]]
            n = changed[0] if changed else len(actions)
            np.testing.assert_array_equal(actions[:n], new_actions[:n])
            np.testing.assert_array_equal(positions[:n], new_positions[:n])
            if changed:
                assert len(actions) >= end
                np.testing.assert_array_equal(actions[start:end, :6], new_actions[start:end, :6])
                np.testing.assert_array_equal(new_actions[start:end, 6], np.abs(actions[start:end, 6]))
                assert [e["raw_open"] for e in seen] == (actions[start:end, 6] < 0.).tolist()
            else:
                assert len(actions) == len(new_actions) and ob["success"] == ot["success"]
            rows.append(dict(trial=trial, first_grasp_step=ot["grasp_step"], altered_steps=changed,
                             base_success=ob["success"], test_success=ot["success"],
                             base_collision=ob["collision"], test_collision=ot["collision"]))
        results[series] = dict(base=base_id, intervention=test_id, rows=rows)
        print(series, "changed episodes", sum(bool(r["altered_steps"]) for r in rows),
              "successes", sum(r["base_success"] for r in rows), sum(r["test_success"] for r in rows))
    with (Path(os.environ["AG_RUN_DIR"]) / "outputs/gripper_comparison.json").open("x") as stream:
        json.dump(results, stream)


if __name__ == "__main__":
    main()
