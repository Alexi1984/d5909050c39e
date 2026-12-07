"""Pair two formal SafeLIBERO arms by audited scenario and official initial-state index."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path


def load_arm(queue, arm, cases):
    rows = {}
    with (queue / "outputs/children.tsv").open() as stream:
        shards = [row for row in csv.reader(stream, delimiter="\t") if row[0] == arm]
    if len(shards) != 8 or len({(suite, level) for _, suite, level, _ in shards}) != 8:
        raise ValueError(f"{arm}: expected four suites at each of two levels")
    for _, suite, level, run_id in shards:
        run = queue.parent / run_id
        if (run / "logs/exit_code").read_text().strip() != "0":
            raise ValueError(f"{run}: evaluation did not finish")
        protocol = json.loads((run / "outputs/protocol.json").read_text())
        for case in protocol["scenarios"]:
            key = (case["suite"], case["level"], case["task_id"])
            if any(case[k] != cases[key][k] for k in ("task", "bddl_sha256", "init_sha256", "trials")):
                raise ValueError(f"{run_id}: differs from audited initial states or task for {key}")
        evaluation = json.loads((run / "outputs/evaluation.json").read_text())
        if evaluation["resolution"] != 128 or evaluation["run_id"] != run_id:
            raise ValueError(f"{run_id}: wrong camera resolution or run identity")
        for row in evaluation["rows"]:
            case = cases[(suite, level, row["task_id"])]
            key = (suite, level, row["task_id"], row["trial"])
            if key in rows or row["suite"] != suite or row["level"] != level or row["task"] != case["task"]:
                raise ValueError(f"{run_id}: duplicate or mismatched episode {key}")
            if row["smoke_only"] or row["policy"] != "openwam" or not row["rendering"]:
                raise ValueError(f"{run_id}: expected a rendered policy rollout")
            if row["total_steps"] != row["policy_steps"] + case["wait_steps"]:
                raise ValueError(f"{run_id}: inconsistent episode length {key}")
            if not row["success"] and row["policy_steps"] != case["policy_step_limit"]:
                raise ValueError(f"{run_id}: incomplete episode {key}")
            hit = row["contacts"]["collided"]
            native = row["native"]["collided"]
            success = row["success"]
            if row["contacts"]["success_without_collision"] != (success and not hit):
                raise ValueError(f"{run_id}: inconsistent contact outcome {key}")
            rows[key] = dict(success=success, collision=hit, success_without_collision=success and not hit,
                             native_collision=native)
    expected = {(*key, trial) for key, case in cases.items() for trial in case["trials"]}
    if set(rows) != expected or len(expected) != 1600:
        raise ValueError(f"{arm}: incomplete or unexpected initial-state indices")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audit", type=Path)
    p.add_argument("left_queue", type=Path)
    p.add_argument("left_arm")
    p.add_argument("right_queue", type=Path)
    p.add_argument("right_arm")
    args = p.parse_args()
    audit = json.loads(args.audit.read_text())
    cases = {(c["suite"], c["level"], c["task_id"]): c for c in audit["scenarios"]}
    a = load_arm(args.left_queue, args.left_arm, cases)
    b = load_arm(args.right_queue, args.right_arm, cases)
    result = {}
    for group in ("overall", "I", "II"):
        keys = [key for key in a if group == "overall" or key[1] == group]
        metrics = {}
        for metric in next(iter(a.values())):
            counts = Counter((a[key][metric], b[key][metric]) for key in keys)
            left = counts[True, False] + counts[True, True]
            right = counts[False, True] + counts[True, True]
            metrics[metric] = dict(left=left, right=right, left_only=counts[True, False],
                                   right_only=counts[False, True], right_minus_left=(right-left)/len(keys))
        result[group] = dict(n=len(keys), metrics=metrics)
    output = dict(left=args.left_arm, right=args.right_arm, results=result)
    with (Path(os.environ["AG_RUN_DIR"]) / "outputs/paired.json").open("x") as stream:
        json.dump(output, stream, indent=2)
    print(json.dumps(output))


if __name__ == "__main__":
    main()
