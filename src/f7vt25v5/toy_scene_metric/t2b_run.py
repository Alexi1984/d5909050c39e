"""T2b CPU experiment entry points; no overwrite, test-free tuning by default."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import TrainingPairs, identity_rng
from .diagnostics import initialize_worker
from .evaluation import aggregate, model_policy, rollout
from .run import validate_config, write_json
from .scenes import assert_disjoint, make_shifted
from .t2a import load_layouts
from .t2b_model import flow_map_sample
from .t2b_paths import build_cache
from .t2b_statistics import METRIC_ARMS, choose_setting
from .t2b_training import calibrate, load_model, load_path, train


def prepare(config, source, output):
    original = json.loads((source / "config.json").read_text())
    for key in ("scene", "planner", "splits", "noise", "action_scale", "horizon"):
        if config[key] != original[key]:
            raise ValueError(f"Frozen data mismatch: {key}")
    partitions = load_layouts(source)
    settings = config["shifted"]["validation"]
    groups, references, rejected = make_shifted("shifted_validation", settings["seed"], settings["count"],
        config["shifted"]["levels"], config["scene"], config["planner"])
    for level, scenes in groups.items():
        key = f"shifted_validation_{level}r"
        old = partitions[key]
        if [s.fingerprint() for s in scenes[:len(old)]] != [s.fingerprint() for s in old]:
            raise ValueError("Original 64 validation families were not preserved")
        partitions[key] = scenes
    unique = assert_disjoint(partitions)
    write_json(output / "layouts.json", dict(partitions={key: [s.to_dict() for s in scenes] for key, scenes in partitions.items()},
        fingerprints={key: [s.fingerprint() for s in scenes] for key, scenes in partitions.items()},
        unique_layouts=unique, shifted_validation_references=references, rejected_shifted_validation=rejected))
    # New names point to immutable T2a artifacts. No data or path is regenerated.
    for name in ("train_base_pairs.npz", "validation_base_pairs.npz", "train_pairs.npz", "validation_pairs.npz", "demonstrations.json"):
        (output / name).symlink_to((source / name).resolve(strict=True))
    report = dict(parent_data=str(source), all_splits_disjoint=True, unique_layouts=unique,
        validation_layouts=len(partitions["validation"]), shifted_validation_families=settings["count"],
        test_policy_evaluated=False, unchanged="train, IID validation, IID test, shifted test; pair-noise library is linked from T2a")
    write_json(output / "data_checks.json", report)
    return report


def map_policy(model, steps, sigma, seed, layout_id):
    rng = identity_rng(seed, layout_id)
    def policy(history, condition):
        source = history + sigma * model.action_scale * rng.standard_normal(history.shape).astype(np.float32)
        policy.last_source = source.copy()
        endpoint, probes = flow_map_sample(model, torch.from_numpy(source[None]), torch.from_numpy(condition[None]), steps)
        return endpoint[0].numpy(), {s: value[0].numpy() for s, value in probes.items()}
    return policy


def evaluate(model, config, source, output, generator, arm, include_test=False, steps=None):
    partitions = load_layouts(source)
    groups = {key: value for key, value in partitions.items()
              if key == "validation" or key.startswith("shifted_validation_") or
              (include_test and (key == "test" or key.startswith("shifted_test_")))}
    evaluation, rows = config["evaluation"], []
    steps = evaluation["euler_steps"] if steps is None else steps
    noise_seed = evaluation["seed"] + config["seed"]
    torch.set_num_threads(1)
    start = time.monotonic()
    with (output / "episodes.jsonl").open("x") as stream:
        for count in steps:
            probes = evaluation["probe_times"] if generator == "euler" else [(i+.5)/count for i in range(count)]
            pooling = {}
            for group, scenes in groups.items():
                records = []
                for scene in scenes:
                    policy = model_policy(model, count, probes, config["noise"]["sigma"], noise_seed, scene.layout_id) if generator == "euler" else map_policy(model, count, config["noise"]["sigma"], noise_seed, scene.layout_id)
                    record, trace = rollout(scene, policy, config["horizon"], config["scene"]["max_obstacles"],
                        evaluation["execute_steps"], evaluation["max_steps"], evaluation["goal_tolerance"], probes)
                    # Joint block counts detect the exact early-stop mechanism;
                    # marginal rates alone cannot establish it.
                    record["endpoint_collision_intermediate_safe_count"] = {
                        str(s): sum(b["endpoint_collision"] and not b["intermediate_collision"][str(s)] for b in trace["blocks"])
                        for s in probes}
                    record.update(group=group, sampling_steps=count, generator=generator, arm=arm, seed=config["seed"])
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    records.append(record)
                pooling[group] = records
                row = dict(group=group, sampling_steps=count, generator=generator, arm=arm,
                           seed=config["seed"], **aggregate(records, probes))
                rows.append(row)
                stream.flush()
                print(json.dumps(row), flush=True)
            for split in ("validation", "test"):
                pooled = [record for group, values in pooling.items() if group.startswith(f"shifted_{split}_") for record in values]
                if pooled:
                    row = dict(group=f"shifted_{split}_pooled", sampling_steps=count, generator=generator, arm=arm,
                               seed=config["seed"], **aggregate(pooled, probes))
                    row["endpoint_collision_intermediate_safe_rate"] = {str(s):
                        sum(r["endpoint_collision_intermediate_safe_count"][str(s)] for r in pooled) / row["generated_blocks"] for s in probes}
                    rows.append(row)
    report = dict(rows=rows, seconds=time.monotonic()-start, noise_seed=noise_seed,
        test_policy_evaluated=include_test, common_random_numbers="same seed and layout ID gives same sequence indexed by replanning call",
        flow_map_midpoint="linear dense point halfway along each predicted jump, no extra calls",
        collision_definition="swept-disc geometry including walls; gap <= 1e-10; execution stops on collision or goal")
    write_json(output / "metrics.json", report)
    return report


def select_settings(run_dirs, output):
    groups = {}
    for directory in run_dirs:
        metrics = json.loads((directory / "metrics.json").read_text())
        runtime = json.loads((directory / "runtime.json").read_text())
        if metrics["test_policy_evaluated"]:
            raise ValueError("Tuning refuses any run that evaluated tests")
        by_group = {r["group"]: r for r in metrics["rows"] if r["sampling_steps"] == 10}
        iid, shifted = by_group["validation"], by_group["shifted_validation_pooled"]
        if iid["generator"] != "euler" or iid["seed"] != 0:
            raise ValueError("Tuning is Euler seed 0 only")
        groups.setdefault(iid["arm"], []).append(dict(setting=runtime["setting"], run_dir=str(directory),
            iid_reach=iid["reach_rate"], iid_collision=iid["episode_collision_rate"],
            shift_collision=shifted["episode_collision_rate"], shift_reach=shifted["reach_rate"]))
    if set(groups) != {"straight", "same-information", *METRIC_ARMS}:
        raise ValueError("Six path arms required")
    if len(groups["straight"]) != 1 or any(len(v) != 3 for k, v in groups.items() if k != "straight"):
        raise ValueError("Expected one straight setting and three per other arm")
    baseline = groups["straight"][0]["iid_reach"]
    selection = {arm: choose_setting(rows, baseline) for arm, rows in groups.items()}
    result = dict(candidates=groups, selection=selection, test_policy_evaluated=False,
                  tie_break="higher IID validation reach, then stable setting ID")
    write_json(output / "selection.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("data", "paths", "calibrate", "train", "evaluate", "select"))
    parser.add_argument("--config", default="configs/toy_scene_metric/t2b_b3.json", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--train-path", type=Path)
    parser.add_argument("--validation-path", type=Path)
    parser.add_argument("--scan-dir", type=Path)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--form", choices=("conformal", "directional"))
    parser.add_argument("--barrier", choices=("soft", "hard"))
    parser.add_argument("--beta", type=float)
    parser.add_argument("--iterations", type=int, choices=(160, 600), default=160)
    parser.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 1) - 1)))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--generator", choices=("euler", "flow-map"), default="euler")
    parser.add_argument("--arm", choices=("straight", "same-information", *METRIC_ARMS), default="straight")
    parser.add_argument("--penalty-weight", type=float, default=0.)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--training-steps", type=int, help="smoke/timing only, never a formal model")
    parser.add_argument("--run-dirs", nargs="+", type=Path)
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use snapshot launch_run.sh with GPU none")
    if args.workers < 1 or args.workers > (os.cpu_count() or 1) or args.threads < 1 or (args.workers+1)*args.threads > max(2, os.cpu_count() or 1):
        raise ValueError("CPU worker/thread budget exceeded")
    config = json.loads(args.config.read_text())
    config["seed"] = args.seed
    if args.mode == "train" and args.arm in METRIC_ARMS:
        config["path"]["source"] = "precomputed"
    config["metric"]["max_iterations"] = args.iterations
    if args.beta is not None:
        if args.barrier is None:
            raise ValueError("Beta requires barrier type")
        config["metric"][f"beta_{args.barrier}"] = args.beta
    if args.training_steps:
        config["training"]["steps"] = args.training_steps
    validate_config(config)
    initialize_worker(config["cpu_threads"] if args.mode in ("train", "calibrate") else 1)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    write_json(output / "config.json", config)
    runtime = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "run_dirs"}
    runtime.update(run_id=os.environ["AG_RUN_ID"], snapshot=os.environ["AG_SNAPSHOT"],
                   setting=args.penalty_weight if args.arm == "same-information" else args.beta)
    write_json(output / "runtime.json", runtime)
    start = time.monotonic()
    if args.mode == "data":
        prepare(config, args.data_dir, output)
    elif args.mode == "paths":
        if args.form is None or args.barrier is None or args.beta is None:
            raise ValueError("Paths require form, barrier and beta")
        build_cache(config, args.data_dir, output, args.split, args.form, args.barrier, args.workers, args.threads, args.scan_dir)
    elif args.mode == "calibrate":
        calibrate(config, TrainingPairs.load(args.data_dir / "train_pairs.npz"), load_layouts(args.data_dir)["train"], args.checkpoint, output)
    elif args.mode == "train":
        if args.arm in METRIC_ARMS and (args.train_path is None or args.validation_path is None):
            raise ValueError("Metric training requires both train and validation caches")
        if (args.arm == "same-information") != (args.penalty_weight > 0):
            raise ValueError("Positive penalty belongs only to same-information control")
        if args.arm in METRIC_ARMS:
            for cache_dir, split in ((args.train_path, "train"), (args.validation_path, "validation")):
                summary = json.loads((cache_dir / "path_summary.json").read_text())
                if (summary["form"]+"-"+summary["barrier"] != args.arm or summary["beta"] != args.beta
                        or summary.get("split", "train") != split):
                    raise ValueError("Path cache arm, beta or split mismatch")
                cache_config = json.loads((cache_dir / "config.json").read_text())
                for key in ("horizon", "action_scale", "noise", "scene", "planner"):
                    if cache_config[key] != config[key]:
                        raise ValueError(f"Path cache settings mismatch: {key}")
        pairs = {name: TrainingPairs.load(args.data_dir / f"{name}_pairs.npz") for name in ("train", "validation")}
        paths = {name: load_path(pairs[name], getattr(args, name+"_path")) for name in pairs}
        model, _ = train(config, pairs, paths, load_layouts(args.data_dir), args.generator, args.penalty_weight, output)
        if not args.training_steps:
            evaluate(model, config, args.data_dir, output, args.generator, args.arm, args.test, args.steps)
    elif args.mode == "evaluate":
        model, checkpoint = load_model(args.checkpoint)
        if checkpoint["config"]["seed"] != args.seed or checkpoint.get("generator", "euler") != args.generator:
            raise ValueError("Checkpoint generator/seed mismatch")
        for key in ("training", "model", "noise", "action_scale", "horizon", "scene", "planner", "splits"):
            if config[key] != checkpoint["config"][key]:
                raise ValueError(f"Checkpoint shared setting mismatch: {key}")
        evaluate(model, config, args.data_dir, output, args.generator, args.arm, args.test, args.steps)
    else:
        select_settings(args.run_dirs, output)
    write_json(output / "completion.json", dict(seconds=time.monotonic()-start, mode=args.mode))


if __name__ == "__main__":
    main()
