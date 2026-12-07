"""Read completed policy traces and locate target grasps and the first classified contact."""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_arms import load_arm


def read(path):
    return json.loads(path.read_bytes())


def task_targets(meta):
    # SafeLIBERO's 16 tasks move the objects of interest other than the basket and destination plates.
    excluded = set(meta["excluded_movable_targets"])
    targets = {x for x in excluded if x != "basket_1" and not x.startswith("plate_")}
    if not 1 <= len(targets) <= 2:
        raise ValueError(f"Unresolved task objects {excluded}")
    return targets


def episode_stages(inputs):
    run, ep = inputs
    contacts = ep["contacts"]
    path = Path(contacts["trace_path"])
    if not path.is_relative_to(run / "outputs"):
        raise ValueError(f"Trace from a different run: {path}")
    targets = task_targets(contacts["geometry"])
    seen = set()
    target_frames = 0
    first_grasp = None
    first_collision = None
    first_obstacle = None
    peak_native = 0.
    depth = 0.
    count = 0
    first_hit_steps = {}
    with path.open("rb") as stream:
        for line in stream:
            f = json.loads(line)
            step = f["step"]
            if step != count:
                raise ValueError(f"Missing control step at {path}:{count}")
            count += 1
            current = targets.intersection(f["held"])
            phase = "settle" if f["phase"] == "settle" else "holding_target" if current else "after_grasp" if seen else "before_grasp"
            if phase != "settle" and current:
                seen.update(current)
                target_frames += 1
                if first_grasp is None:
                    first_grasp = step
            peak_native = max(peak_native, f.get("native_l1_m", 0.))
            depth = max(depth, f["max_depth_m"])
            if f["max_depth_m"] <= .002:
                continue
            if first_collision is None:
                first_collision = phase
            for p in f["pairs"]:
                if p["exempt_reason"] is None and p["depth_m"] > .002:
                    first_hit_steps.setdefault(p["obstacle"], step)
                    if p["obstacle"] == ep["native"]["obstacle"] and first_obstacle is None:
                        first_obstacle = phase

    assert count == contacts["sampled_steps"] == ep["total_steps"]
    assert depth == contacts["max_penetration_m"] and (first_collision is not None) == contacts["collided"]
    assert peak_native == ep["native"]["max_l1_displacement_m"] and (peak_native > .001) == ep["native"]["collided"]
    assert bool(first_hit_steps) == contacts["collided"]
    return dict(suite=ep["suite"], level=ep["level"], task_id=ep["task_id"], trial=ep["trial"],
                task=ep["task"], success=ep["success"], collision=contacts["collided"], native=ep["native"]["collided"],
                targets=sorted(targets), held=sorted(seen), grasped=bool(seen), grasped_all=(seen == targets),
                first_grasp=first_grasp, target_frames=target_frames, first_collision=first_collision,
                first_obstacle=first_obstacle, hit_objects=first_hit_steps, policy_steps=ep["policy_steps"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue", type=Path)
    p.add_argument("audit", type=Path)
    args = p.parse_args()
    cases = {(r["suite"], r["level"], r["task_id"]): r for r in read(args.audit)["scenarios"]}
    children = list(csv.reader((args.queue / "outputs/children.tsv").read_text().splitlines(), delimiter="\t"))
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    for arm in ("a", "b"):
        official = load_arm(args.queue, arm, cases)
        got = set()
        with (out / f"{arm}.jsonl").open("x") as result, ThreadPoolExecutor(max_workers=4) as readers:
            for group, suite, level, name in children:
                if group != arm:
                    continue
                run = args.queue.parent / name
                episodes = read(run / "outputs/evaluation.json")["rows"]
                for row in readers.map(episode_stages, ((run, e) for e in episodes)):
                    key = (suite, level, row["task_id"], row["trial"])
                    assert key not in got and row["success"] == official[key]["success"] and row["collision"] == official[key]["collision"]
                    got.add(key)
                    result.write(json.dumps(row) + "\n")
        if got != set(official):
            raise ValueError("Incomplete scenario keys")
        print(arm, len(got), flush=True)


if __name__ == "__main__":
    main()
