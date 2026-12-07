"""Schedule a dependency graph within the resource limits in its manifest."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .run import write_json


def dependencies(job):
    result = set(job.get("depends_on", []))
    for argument in job["args"]:
        if isinstance(argument, dict):
            if set(argument) != {"outputs_of"}:
                raise ValueError("Only a completed job's output directory may be referenced")
            result.add(argument["outputs_of"])
    return result


def validate_jobs(settings):
    jobs = settings["jobs"]
    names = {j["name"] for j in jobs}
    if len(names) != len(jobs):
        raise ValueError("Duplicate job names")
    time_limit = settings.get("time_limit_seconds", math.inf)
    if settings["worker_cap"] < 1 or settings["thread_cap"] < 1 or not time_limit > 0:
        raise ValueError("Resource and time limits must be positive")
    graph = {job["name"]: dependencies(job) for job in jobs}
    for job in jobs:
        if (job["workers"] < 1 or job["workers"] > settings["worker_cap"] or job["threads"] < 1
                or job["threads"] > settings["thread_cap"] or not 0 < job["estimated_seconds"] <= time_limit):
            raise ValueError("Job exceeds a resource or time limit")
        if not graph[job["name"]] <= names:
            raise ValueError("Unknown job dependency")
        args = job["args"]
        def option(name, default):
            return args[args.index(name)+1] if name in args else default
        if args[0] == "paths":
            workers, threads = int(option("--workers", min(4, max(1, (os.cpu_count() or 1) - 1)))), int(option("--threads", 1))
            needed_workers, needed_threads = workers, 1+workers*threads
        elif args[0] in ("train", "calibrate"):
            config = json.loads(Path(option("--config", "configs/toy_scene_metric/t2b_b3.json")).read_text())
            needed_workers, needed_threads = 1, config["cpu_threads"]
        elif args[0] in ("evaluate", "data", "select", "report", "audit"):
            needed_workers, needed_threads = 1, 1
        else:
            raise ValueError("Unsupported queued command")
        if job["workers"] < needed_workers or job["threads"] < needed_threads:
            raise ValueError("Declared resources undercount actual command")
    # Independent formal models may share the queue without pretending that
    # their wall times add serially. Every batch of k jobs fits, even if all k
    # have the largest declared resource needs and the longest estimated time.
    # Dependency graphs retain the more conservative serial bound.
    if any(graph.values()):
        bound = sum(j["estimated_seconds"] for j in jobs)
        method, parallel = "sum of all dependent job estimates", 1
    else:
        parallel = min(settings["worker_cap"] // max(j["workers"] for j in jobs),
                       settings["thread_cap"] // max(j["threads"] for j in jobs))
        bound = math.ceil(len(jobs) / parallel) * max(j["estimated_seconds"] for j in jobs)
        method = "worst-case waves of independent jobs"
    bound += 60 + 10 * len(jobs)  # Coordinator, serial launches and polling.
    if bound > time_limit:
        raise ValueError("Queue estimate exceeds the time limit")
    resolved = set()
    while resolved != names:
        ready = {name for name in names-resolved if graph[name] <= resolved}
        if not ready:
            raise ValueError("Cyclic job dependencies")
        resolved.update(ready)
    return dict(estimated_seconds=bound, method=method, guaranteed_parallel_jobs=parallel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use launch_run.sh with GPU none")
    settings = json.loads(args.jobs.read_text())
    jobs = settings["jobs"]
    budget = validate_jobs(settings)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    write_json(output / "jobs.json", settings)
    write_json(output / "resource_budget.json", budget)
    launcher = Path(__file__).resolve().parents[3] / "scripts/server/launch_run.sh"
    root = Path(os.environ["AG_RUN_DIR"]).parent
    pending, active, completed = jobs.copy(), [], []
    start, last_update = time.monotonic(), 0.
    with (output / "events.jsonl").open("x") as events:
        def emit(record):
            events.write(json.dumps(record) + "\n")
            events.flush()
            print(json.dumps(record), flush=True)
        while pending or active:
            for entry in active.copy():
                exit_file = root / entry["run_id"] / "logs/exit_code"
                if exit_file.exists():
                    exit_code = int(exit_file.read_text())
                    entry.update(exit_code=exit_code, seconds=time.monotonic()-entry["started"])
                    emit(dict(event="finished", **entry))
                    active.remove(entry); completed.append(entry)
                    if exit_code:
                        write_json(output / "failed.json", dict(completed=completed, active=active, pending=pending))
                        raise RuntimeError(f"Child failed: {entry['run_id']}; inspect its saved output. Other children are not killed.")
            for job in pending.copy():
                finished = {entry["name"]: entry for entry in completed}
                if not dependencies(job) <= set(finished):
                    continue
                if (sum(e["workers"] for e in active)+job["workers"] > settings["worker_cap"] or
                        sum(e["threads"] for e in active)+job["threads"] > settings["thread_cap"]):
                    continue
                arguments = [str(root / finished[a["outputs_of"]]["run_id"] / "outputs")
                             if isinstance(a, dict) else a for a in job["args"]]
                command = [str(launcher), job["name"], "none", "--", "timeout", "43080",
                           "bash", "scripts/server/toy_scene_metric_t2b.sh", *arguments]
                launched = subprocess.run(command, check=True, text=True, capture_output=True)
                run_id = launched.stdout.strip().splitlines()[-1]
                if not (root / run_id / "COMMIT").exists():
                    raise RuntimeError("launch_run did not return a registered run")
                entry = dict(name=job["name"], run_id=run_id, workers=job["workers"], threads=job["threads"],
                             estimated_seconds=job["estimated_seconds"], started=time.monotonic())
                active.append(entry); pending.remove(job)
                emit(dict(event="launched", **entry))
            if time.monotonic()-last_update >= 30:
                emit(dict(event="progress", completed=len(completed), pending=len(pending),
                          active=[e["run_id"] for e in active], seconds=time.monotonic()-start))
                last_update = time.monotonic()
            if pending or active:
                time.sleep(5)
    write_json(output / "completion.json", dict(completed=completed, seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
