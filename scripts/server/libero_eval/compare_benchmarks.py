"""Compare final RQ2 checkpoints on the same standard and SafeLIBERO initial states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex

import yaml


STANDARD_LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
METRICS = ("success", "collision", "no_contact_success", "native", "no_native_success")


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def finished(run):
    require((run / "logs/exit_code").read_text().strip() == "0", f"Unfinished evaluation: {run}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def outcome(row, rule_hash, safe=False):
    success = row["success"]
    contact = row["contacts"]
    hit = contact["max_penetration_m"] > 0.002
    require(contact["rule_sha256"] == rule_hash and contact["collided"] == hit, "Contact rule or flag mismatch")
    require(contact["success_without_collision"] == (success and not hit), "Contact-free success mismatch")
    metrics = (success, hit, success and not hit)
    if safe:
        native = row["native"]
        moved = native["max_l1_displacement_m"] > 0.001
        require(native["collided"] == moved and native["success_without_collision"] == (success and not moved),
                "SafeLIBERO displacement flag or intersection mismatch")
        metrics += (moved, success and not moved)
    return metrics


def counts(episodes):
    totals = {name: sum(values) for name, values in zip(METRICS, zip(*episodes.values()))}
    return {"n": len(episodes), **totals}


def selected_standard_run(run):
    if not run.name.endswith("-standard-queue"):
        return run
    finished(run)
    lines = (run / "logs/run.log").read_text().splitlines()
    child, = [line.split(" -> ")[1] for line in lines if " -> " in line]
    return run.parent / child


def standard_results(run, checkpoint, rule_hash):
    finished(run)
    directory = run / "outputs/libero"
    manifest = read(directory / "manifest.json")
    require(Path(manifest["checkpoint"]) == checkpoint, run)
    require(manifest["protocol"] == "ode_policy" and manifest["effective_seed"] == 42
            and manifest["inference_mode"] == "sync" and manifest["inference_horizon"] == 8
            and Path(manifest["policy_config"]).name == "policy_config_official128.yml"
            and manifest["resume_signature"]["contact_rules_sha256"] == rule_hash, f"Standard protocol: {run}")
    summary = read(directory / "summary.json")
    require(not summary["missing_runs"] and len(summary["task_results"]) == 40, run)
    episodes = {}
    for task in summary["task_results"]:
        require(task["complete"] and task["trials"] == 20, task["task_name"])
        result_file, = task["result_paths"]
        data = read(Path(result_file))
        suite, task_id = task["suite"], task["task_id"]
        require(data["suite"] == suite and data["task_id"] == task_id and data["task"] == task["task_name"]
                and data["max_steps"] == STANDARD_LIMITS[suite] and data["settle_steps"] == 10
                and data["seed"] == 42 and {r["trial"] for r in data["trials"]} == set(range(20)), result_file)
        for row in data["trials"]:
            key = (suite, task_id, data["task"], row["trial"])
            require(key not in episodes, key)
            episodes[key] = outcome(row, rule_hash)
    expected = {(s, t, i) for s in STANDARD_LIMITS for t in range(10) for i in range(20)}
    require({(s, t, i) for s, t, _, i in episodes} == expected and len(episodes) == 800, run)
    return episodes


def safe_results(queue, arm, checkpoint, rule_hash):
    finished(queue)
    children = [line.split("\t") for line in (queue / "outputs/children.tsv").read_text().splitlines()]
    children = [(suite, level, run) for name, suite, level, run in children if name == arm]
    suites = ("safelibero_object", "safelibero_spatial", "safelibero_goal", "safelibero_long")
    require(len(children) == 8 and {(s, l) for s, l, _ in children} == {(s, l) for s in suites for l in ("I", "II")}, queue)
    episodes, per_run = {}, {}
    for suite, level, run_id in children:
        run = queue.parent / run_id
        finished(run)
        args = shlex.split((run / "command.txt").read_text())
        start = args.index("scripts/server/safelibero/eval_checkpoint.py") + 1
        require(args[start:-1] == [str(checkpoint), suite, level], f"SafeLIBERO checkpoint or flags: {run}")
        out = run / "outputs"
        protocol = read(out / "protocol.json")
        cases = [c for c in protocol["scenarios"] if (c["suite"], c["level"]) == (suite, level)]
        require(len(cases) == 4 and {c["task_id"] for c in cases} == set(range(4)), run)
        evaluation = read(out / "evaluation.json")
        require(evaluation["run_id"] == run_id and evaluation["resolution"] == 128
                and not evaluation.get("isolated_trials", False) and len(evaluation["rows"]) == 200, run)
        shard = {}
        for case in cases:
            task_id = case["task_id"]
            require(case["trials"] == list(range(50)), case["task"])
            for trial in case["trials"]:
                path = out / f"{level}_{suite}_{task_id}_{trial}.json"
                row = read(path)
                require((row["suite"], row["level"], row["task_id"], row["trial"], row["task"])
                        == (suite, level, task_id, trial, case["task"]), path)
                require(row["rendering"] and row["policy"] == "openwam" and not row["smoke_only"]
                        and row["total_steps"] == row["policy_steps"] + case["wait_steps"]
                        and (row["success"] or row["policy_steps"] == case["policy_step_limit"]), path)
                key = (suite, level, task_id, trial, case["init_sha256"], case["bddl_sha256"])
                shard[key] = outcome(row, rule_hash, safe=True)
        per_run[run_id] = counts(shard)
        episodes.update(shard)
    require(len(episodes) == 1600, queue)
    return episodes, per_run


def paired(left, right):
    require(left.keys() == right.keys(), "Initial states or task assets differ")
    result = {}
    names = METRICS[:len(next(iter(left.values())))]
    for index, name in enumerate(names):
        left_only = sum(value[index] and not right[key][index] for key, value in left.items())
        right_only = sum(value[index] and not left[key][index] for key, value in right.items())
        result[name] = dict(left_only=left_only, right_only=right_only, difference=right_only - left_only)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=7, action="append", required=True,
                        metavar=("LABEL", "TRAIN", "STEP", "ACTION_STEPS", "STANDARD_RUN", "SAFE_QUEUE", "ARM"))
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    root = Path(os.environ["AG_RUNS"])
    rule_hash = sha256(Path(__file__).with_name("rules.json"))
    data, models, per_run = {}, {}, {}
    for label, train, step, budget, standard, queue, arm in args.model:
        require(label not in models, f"Duplicate model: {label}")
        checkpoint, = (root / train / "outputs/checkpoints").glob(f"*/checkpoint_step_{step}.safetensors")
        config = yaml.safe_load((checkpoint.parent / "config.yaml").read_text())
        arch = config["model"]["architecture"]
        require(arch["num_sampling_steps"] == arch["consistency_train_steps"] == int(budget)
                and arch["solver"] in (None, "euler") and arch["use_ema"], checkpoint)
        run = selected_standard_run(root / standard)
        std = standard_results(run, checkpoint, rule_hash)
        safe, shards = safe_results(root / queue, arm, checkpoint, rule_hash)
        first_half = arch.get("sample_first_half", False)
        source_run = train
        if first_half:
            require(int(budget) == 2 and arch["flow_geometry"] == "so3", checkpoint)
            view = read(checkpoint.parent / "sampling_view.json")
            source = Path(view["source_directory"])
            require(checkpoint.samefile(source / checkpoint.name)
                    and (checkpoint.parent / "normalization_stats.npy").samefile(source / "normalization_stats.npy"), checkpoint)
            source_run = source.relative_to(root).parts[0]
        executed_steps = 1 if first_half else int(budget)
        if data:
            reference = next(iter(data.values()))
            require(std.keys() == reference["standard"].keys() and safe.keys() == reference["safe"].keys(),
                    f"Initial states differ for {label}")
        data[label] = dict(standard=std, safe=safe)
        per_run.update(shards)
        per_run[run.name] = counts(std)
        models[label] = dict(training=source_run, checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                             normalization_sha256=sha256(checkpoint.parent / "normalization_stats.npy"),
                             action_steps=executed_steps, sampling_grid_steps=int(budget),
                             generation_end=executed_steps / int(budget),
                             standard_run=run.name, safe_queue=queue, safe_runs=list(shards),
                             standard=per_run[run.name], safe=counts(safe))
        print(label, models[label]["standard"], models[label]["safe"], flush=True)
    contrasts = [dict(left=a, right=b, **{bench: paired(data[a][bench], data[b][bench]) for bench in ("standard", "safe")})
                 for a, b in args.pair]
    result = dict(rule_sha256=rule_hash, models=models, paired=contrasts, per_run=per_run)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs/results.json"
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
