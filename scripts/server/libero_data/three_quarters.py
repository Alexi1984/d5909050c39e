"""Build the common episode-stratified LIBERO training subset, preserving the original holdout."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.server.libero_data.format import write_json


def select(episodes, seed):
    # The history reader reserves the last episode. Allocate training episodes
    # by largest remainder so no task is further than one demo from its quota.
    groups = defaultdict(list)
    for ep in episodes[:-1]:
        groups[ep["task_index"]].append(ep)

    def rank(*parts):
        return hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()

    counts = {task: 3 * len(group) // 4 for task, group in groups.items()}
    remaining = (3 * (len(episodes) - 1) + 2) // 4 - sum(counts.values())
    ordered = sorted(groups, key=lambda t: (-(3 * len(groups[t]) % 4), rank("quota", t)))
    for task in ordered[:remaining]:
        counts[task] += 1
    keep, rows = set(), []
    for task, group in sorted(groups.items()):
        chosen = sorted(group, key=lambda ep: rank("demo", task, ep["demo"]))[:counts[task]]
        ids = sorted(ep["episode_index"] for ep in chosen)
        keep.update(ids)
        rows.append(dict(task_index=task, task=group[0]["task"], available=len(group),
                         kept=len(ids), source_episode_indices=ids))
    return keep, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    episodes = json.loads((args.source / "meta/scene_index.json").read_bytes())["episodes"]
    keep, rows = select(episodes, args.seed)
    excluded = [ep["episode_index"] for ep in episodes[:-1] if ep["episode_index"] not in keep]
    options = [opt for eid in excluded for opt in ("--exclude", str(eid))]
    subprocess.run([sys.executable, "-m", "scripts.server.libero_data.finalize", str(args.destination),
                    "--source", str(args.source), *options], check=True)
    subset = json.loads((args.destination / "meta/scene_index.json").read_bytes())["episodes"]
    expected = [ep for ep in episodes[:-1] if ep["episode_index"] in keep] + [episodes[-1]]
    for field in ("task_index", "official_hdf5", "demo", "length", "sidecar", "image_file_index"):
        assert [ep[field] for ep in subset] == [ep[field] for ep in expected]
    ready = json.loads((args.destination / "meta/READY.json").read_bytes())
    assert ready["train_windows"] == sum(ep["length"] - 1 for ep in expected[:-1])
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/selection.json",
               dict(seed=args.seed, source=str(args.source), dataset=str(args.destination), tasks=rows,
                    train_episodes=len(keep), source_train_episodes=len(episodes)-1,
                    validation_source_episode=episodes[-1]["episode_index"], **ready))


if __name__ == "__main__":
    main()
