"""Use scheduler-selected result paths only: retries are never double counted."""
import argparse
import csv
import json
from pathlib import Path


def tables(summary):
    groups = {}
    for task in summary["task_results"]:
        if not task["complete"] or len(task["result_paths"]) != 1:
            raise ValueError("Refuse to report partial or ambiguous evaluation")
        data = json.loads(Path(task["result_paths"][0]).read_text())
        if len(data["trials"]) != task["trials"]:
            raise ValueError("Trial count mismatch")
        for row in data["trials"]:
            if "contacts" not in row:
                raise ValueError("Contact counting was disabled for a selected result")
        groups.setdefault(task["suite"], []).extend(data["trials"])
    groups["overall"] = [r for rows in list(groups.values()) for r in rows]
    successes, collisions = [], []
    for name, rows in groups.items():
        n = len(rows)
        if not n:
            raise ValueError("Empty evaluation")
        success = sum(bool(r["success"]) for r in rows)
        hits = sum(r["contacts"]["collided"] for r in rows)
        safe = sum(bool(r["success"] and not r["contacts"]["collided"]) for r in rows)
        successes.append(dict(suite=name, episodes=n, successes=success, success_rate=success/n,
                              success_without_collision=safe, success_without_collision_rate=safe/n))
        collisions.append(dict(suite=name, episodes=n, collided=hits, collision_rate=hits/n,
            collided_exempt_held_support=sum(r["contacts"]["collided_exempt_held_support"] for r in rows),
            collision_events=sum(r["contacts"]["event_count"] for r in rows)))
    return successes, collisions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    args = p.parse_args()
    success, collision = tables(json.loads(args.summary.read_text()))
    for name, rows in (("contact_success", success), ("contact_collisions", collision)):
        with args.summary.with_name(name + ".csv").open("x") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
