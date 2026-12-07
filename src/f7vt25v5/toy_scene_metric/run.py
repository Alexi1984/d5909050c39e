"""Reproducible CPU smoke runner; outputs are exclusive-create, never replaced.

Stage two: use --path-source precomputed --train-path-file TRAIN.npz
--validation-path-file VAL.npz. Archives follow paths.DiscretePath and must match
the saved pair IDs and physical endpoints. Everything else (network, seeds,
training budget, sampling, and metrics) stays on this same pipeline.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import time
import traceback

import numpy as np
import torch

from .data import build_pairs
from .evaluation import affected_training_pairs, aggregate, model_policy, reference_path_diagnostics, rollout
from .geometry import trajectory_clearance
from .paths import DiscretePath, LinearPath
from .scenes import assert_disjoint, make_shifted, make_split
from .training import train


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def validate_config(config):
    if config["horizon"] != 8:
        raise ValueError("T1 uses horizon and history length H=8")
    seeds = [entry["seed"] for entry in config["splits"].values()]
    seeds.extend(config["shifted"][split]["seed"] for split in ("validation", "test"))
    if len(seeds) != len(set(seeds)):
        raise ValueError("Layout partitions must use different random seeds")
    levels = config["shifted"]["levels"]
    if not levels or len(set(levels)) != len(levels) or min(levels) < 0:
        raise ValueError("Invalid obstacle distance levels")
    if config["scene"]["min_obstacles"] < 0 or config["scene"]["max_obstacles"] < config["scene"]["min_obstacles"]:
        raise ValueError("Invalid obstacle counts")
    for entry in config["splits"].values():
        if entry["count"] < 1:
            raise ValueError("Each layout partition must be nonempty")
    evaluation = config["evaluation"]
    if not 1 <= evaluation["execute_steps"] <= config["horizon"]:
        raise ValueError("execute_steps must be in [1,H]")
    if config["training"]["steps"] < 1 or config["cpu_threads"] < 1:
        raise ValueError("Training steps and CPU threads must be positive")
    if config["path"]["source"] not in ("linear", "precomputed") or config["path"]["knots"] < 2:
        raise ValueError("Expected linear/precomputed path source and at least two knots")


def linear_parity(pairs, discrete):
    generator = torch.Generator().manual_seed(765)
    indices = torch.randperm(len(pairs.a0), generator=generator)[:1024]
    s = torch.rand(len(indices), generator=generator)
    direct = LinearPath(pairs.a0, pairs.a1).sample(indices, s)
    cached = discrete.sample(indices, s)
    errors = [float((left - right).abs().max()) for left, right in zip(direct, cached)]
    if not all(torch.allclose(left, right, atol=2e-6, rtol=2e-5) for left, right in zip(direct, cached)):
        raise AssertionError(f"Linear path parity failed: {errors}")
    return dict(pairs=len(indices), max_point_error=errors[0], max_velocity_error=errors[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--path-source", choices=("linear", "precomputed"))
    parser.add_argument("--train-path-file")
    parser.add_argument("--validation-path-file")
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT"):
        raise RuntimeError("Use the server snapshot's launch_run.sh")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only runner requires CUDA_VISIBLE_DEVICES='' (launch GPU none)")
    output_dir = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    output_dir.mkdir(exist_ok=True)
    with Path(args.config).open() as handle:
        config = json.load(handle)
    if args.path_source:
        config["path"]["source"] = args.path_source
    validate_config(config)
    if bool(args.train_path_file) != bool(args.validation_path_file):
        raise ValueError("Supply both training and validation precomputed paths")
    if args.train_path_file and config["path"]["source"] != "precomputed":
        raise ValueError("External paths require --path-source precomputed")
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "runtime.json", dict(python=platform.python_version(), torch=torch.__version__,
               numpy=np.__version__, device="cpu", cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
               cpu_threads=torch.get_num_threads(), run_id=os.environ.get("AG_RUN_ID"),
               snapshot=os.environ["AG_SNAPSHOT"],
               commit=(Path(os.environ["AG_SNAPSHOT"]) / "COMMIT").read_text().strip(),
               train_path_file=args.train_path_file, validation_path_file=args.validation_path_file))
    partitions, demos, rejections = {}, {}, {}
    for name, settings in config["splits"].items():
        partitions[name], demos[name], rejections[name] = make_split(
            name, settings["seed"], settings["count"], config["scene"], config["planner"])
        print(f"Generated {name}: {len(partitions[name])} layouts; rejected {rejections[name]}", flush=True)
    shifted_references = {}
    for split in ("validation", "test"):
        settings = config["shifted"][split]
        groups, references, rejected = make_shifted(
            f"shifted_{split}", settings["seed"], settings["count"], config["shifted"]["levels"],
            config["scene"], config["planner"])
        for level, scenes in groups.items():
            partitions[f"shifted_{split}_{level}r"] = scenes
        shifted_references[split] = references
        rejections[f"shifted_{split}"] = rejected
        print(f"Generated shifted {split}: {len(references)} paired families; rejected {rejected}", flush=True)
    unique_count = assert_disjoint(partitions)
    write_json(output_dir / "layouts.json", dict(partitions={key: [s.to_dict() for s in scenes]
                 for key, scenes in partitions.items()}, fingerprints={key: [s.fingerprint() for s in scenes]
                 for key, scenes in partitions.items()}, unique_layouts=unique_count,
                 rejected_candidates=rejections, shifted_references=shifted_references))
    write_json(output_dir / "demonstrations.json", {name: [positions.tolist() for positions in trajectories]
                                                  for name, trajectories in demos.items()})
    pair_sets = {name: build_pairs(partitions[name], demos[name], config["horizon"], config["scene"]["max_obstacles"])
                 for name in ("train", "validation")}
    paths, parity = {}, {}
    for name, pairs in pair_sets.items():
        pairs.save(output_dir / f"{name}_pairs.npz")
        linear_cache = DiscretePath.from_linear(pairs.a0, pairs.a1, pairs.sample_ids, config["path"]["knots"])
        parity[name] = linear_parity(pairs, linear_cache)
        external = args.train_path_file if name == "train" else args.validation_path_file
        if external:
            paths[name] = DiscretePath.load(external, pairs.a0, pairs.a1, pairs.sample_ids)
            paths[name].save(output_dir / f"{name}_paths.npz")
        else:
            paths[name] = linear_cache if config["path"]["source"] == "precomputed" else LinearPath(pairs.a0, pairs.a1)
            linear_cache.save(output_dir / f"{name}_paths.npz")
    write_json(output_dir / "path_parity.json", parity)
    demonstration_gaps = {name: [trajectory_clearance(scene, positions[0], np.diff(positions, axis=0))
                                for scene, positions in zip(partitions[name], demos[name])]
                          for name in demos}
    write_json(output_dir / "data_checks.json", dict(unique_layouts=unique_count,
               pair_counts={key: len(pairs.a0) for key, pairs in pair_sets.items()},
               demonstration_min_clearance={key: min(gaps) for key, gaps in demonstration_gaps.items()},
               demonstration_collision_count={key: int(np.sum(np.asarray(gaps) <= 1e-10))
                                              for key, gaps in demonstration_gaps.items()},
               all_splits_disjoint=True))
    evaluation = config["evaluation"]
    write_json(output_dir / "reference_path_diagnostics.json", reference_path_diagnostics(
        pair_sets["train"], partitions["train"], paths["train"], evaluation["reference_diagnostic_pairs"]))
    affected, evidence = affected_training_pairs(pair_sets["train"], partitions["train"],
                                                 evaluation["affected_pair_probe_times"])
    write_json(output_dir / "affected_training_pairs.json", affected)
    with (output_dir / "affected_training_pairs.npz").open("xb") as handle:
        np.savez_compressed(handle, **evidence)
    print(json.dumps(affected, allow_nan=False), flush=True)
    model, training_report = train(pair_sets["train"], pair_sets["validation"], paths["train"],
                                   paths["validation"], config, output_dir)
    write_json(output_dir / "training_summary.json", training_report)
    groups = {"train": partitions["train"][:evaluation["train_layouts"]],
              "validation": partitions["validation"][:evaluation["validation_layouts"]],
              "test_iid": partitions["test"]}
    groups.update({key: value for key, value in partitions.items() if key.startswith("shifted_test_")})
    summaries = []
    with (output_dir / "episodes.jsonl").open("x") as episode_file, (output_dir / "trajectories.jsonl").open("x") as trace_file:
        for nfe in evaluation["euler_steps"]:
            policy = model_policy(model, nfe, evaluation["probe_times"])
            for group, scenes in groups.items():
                records = []
                for scene in scenes:
                    record, trace = rollout(scene, policy, config["horizon"], config["scene"]["max_obstacles"],
                                            evaluation["execute_steps"], evaluation["max_steps"],
                                            evaluation["goal_tolerance"], evaluation["probe_times"])
                    record.update(group=group, euler_steps=nfe)
                    trace.update(group=group, euler_steps=nfe)
                    episode_file.write(json.dumps(record, allow_nan=False) + "\n")
                    trace_file.write(json.dumps(trace, allow_nan=False) + "\n")
                    records.append(record)
                summary = dict(group=group, euler_steps=nfe, **aggregate(records, evaluation["probe_times"]))
                summaries.append(summary)
                episode_file.flush()
                trace_file.flush()
                print(json.dumps(summary, allow_nan=False), flush=True)
    write_json(output_dir / "metrics.json", dict(seed=config["seed"], path_source=config["path"]["source"],
               metric_version="t1-v2", training=training_report, rows=summaries,
               affected_training_pairs=affected,
               elapsed_seconds=time.monotonic() - start,
               interpretation="Single-seed infrastructure smoke; not the three-seed toy gate.",
               definitions=dict(collision="Any continuous executed segment touches an expanded circle or wall",
                    reach="Endpoint within goal tolerance before collision; collision ends the episode",
                    min_clearance="Minimum signed disc-surface gap to circles and walls, including initial point",
                    endpoint_block="All H displacements at s=1, before truncating execution",
                    executed_prefix="Actually attempted prefix, stopped at first collision or goal",
                    intermediate="Euler dense-output block at s, integrated spatially from current position",
                    block_rates="Collision counts divided by generated blocks, pooled across episodes",
                    mean_steps_to_goal="Successful episodes only; null if none",
                    distance_level=config["shifted"]["distance_definition"])))
    print(f"Finished: outputs={output_dir}; seconds={time.monotonic() - start:.1f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        failure = traceback.format_exc()
        run_dir = os.environ.get("AG_RUN_DIR")
        if run_dir:
            destination = Path(run_dir) / "outputs" / "failure.json"
            if destination.parent.exists() and not destination.exists():
                write_json(destination, dict(traceback=failure))
        raise
