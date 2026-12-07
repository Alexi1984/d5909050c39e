"""T2a data and validation-only baseline runs. Never evaluates test policies."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .data import TrainingPairs, build_pairs, noise_library
from .evaluation import aggregate, model_policy, rollout
from .geometry import Scene, trajectory_clearance
from .paths import LinearPath
from .run import validate_config, write_json
from .scenes import assert_disjoint, make_shifted, make_split
from .training import train


def distribution(values):
    values = np.asarray(values)
    return dict(count=len(values), min=float(values.min()), mean=float(values.mean()),
                **{f"p{q}": float(np.percentile(values, q)) for q in (5, 25, 50, 75, 95, 99)},
                max=float(values.max()))


def demonstration_statistics(scenes, demos):
    deviations, gaps, route_gaps = [], [], []
    for scene, positions in zip(scenes, demos):
        tangent = scene.goal - scene.start
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        deviations.append(np.abs((positions - scene.start) @ normal).max())
        gaps.append(trajectory_clearance(scene, positions[0], np.diff(positions, axis=0), include_walls=False))
        route_gaps.append(trajectory_clearance(scene, scene.start, [scene.goal - scene.start], include_walls=False))
    return dict(layouts=len(scenes), deviation_threshold=1e-3,
                deviating_count=int(np.sum(np.asarray(deviations) > 1e-3)),
                deviating_fraction=float(np.mean(np.asarray(deviations) > 1e-3)),
                maximum_lateral_deviation=distribution(deviations),
                demonstration_obstacle_gap=distribution(gaps),
                habitual_straight_route_gap=distribution(route_gaps))


def prepare(config, output):
    partitions, demos, rejections = {}, {}, {}
    for name, settings in config["splits"].items():
        partitions[name], demos[name], rejections[name] = make_split(
            name, settings["seed"], settings["count"], config["scene"], config["planner"])
        print(f"Generated {name}: {len(partitions[name])}; rejected={rejections[name]}", flush=True)
    references = {}
    for split in ("validation", "test"):
        settings = config["shifted"][split]
        groups, references[split], rejections[f"shifted_{split}"] = make_shifted(
            f"shifted_{split}", settings["seed"], settings["count"], config["shifted"]["levels"],
            config["scene"], config["planner"])
        partitions.update({f"shifted_{split}_{level}r": scenes for level, scenes in groups.items()})
        print(f"Generated shifted {split}: {settings['count']} families", flush=True)
    unique = assert_disjoint(partitions)
    write_json(output / "layouts.json", dict(partitions={k: [s.to_dict() for s in v] for k, v in partitions.items()},
               fingerprints={k: [s.fingerprint() for s in v] for k, v in partitions.items()},
               unique_layouts=unique, rejected_candidates=rejections, shifted_references=references))
    write_json(output / "demonstrations.json", {k: [p.tolist() for p in v] for k, v in demos.items()})
    checks = {name: demonstration_statistics(partitions[name], demos[name]) for name in demos}
    for name in ("train", "validation"):
        pairs = build_pairs(partitions[name], demos[name], config["horizon"], config["scene"]["max_obstacles"])
        pairs.save(output / f"{name}_base_pairs.npz")
        expanded = expand(pairs, config)
        expanded.save(output / f"{name}_pairs.npz")
        checks[name]["base_pairs"] = len(pairs.a0)
        checks[name]["pair_noise_samples"] = len(expanded.a0)
    write_json(output / "data_checks.json", dict(all_splits_disjoint=True, unique_layouts=unique, splits=checks))
    print(json.dumps(checks), flush=True)


def expand(pairs, config):
    noise = config["noise"]
    return noise_library(pairs, config["action_scale"], noise["sigma"], noise["count"], noise["seed"])


def load_layouts(source):
    content = json.loads((Path(source) / "layouts.json").read_text())
    return {key: [Scene(**s) for s in values] for key, values in content["partitions"].items()}


def plot_losses(output):
    if importlib.util.find_spec("matplotlib") is None:
        return "matplotlib unavailable; JSONL curve retained; no installation"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ("train", "val"):
        ax.semilogy([r["step"] for r in rows], [r[f"normalized_{name}_mse"] for r in rows], label=name)
    ax.set(xlabel="Training step", ylabel="Normalized FM MSE")
    ax.legend()
    fig.tight_layout()
    with (output / "loss_curve.png").open("xb") as handle:
        fig.savefig(handle, format="png", dpi=140)
    plt.close(fig)
    return "loss_curve.png"


def baseline(config, source, output):
    source = Path(source)
    original = json.loads((source / "config.json").read_text())
    for key in ("scene", "planner", "splits", "shifted", "action_scale", "horizon"):
        if config[key] != original[key]:
            raise ValueError(f"Data/config mismatch: {key}")
    pairs = {name: expand(TrainingPairs.load(source / f"{name}_base_pairs.npz"), config)
             for name in ("train", "validation")}
    paths = {name: LinearPath(value.a0, value.a1) for name, value in pairs.items()}
    model, report = train(pairs["train"], pairs["validation"], paths["train"], paths["validation"], config, output)
    write_json(output / "training_summary.json", report)
    partitions = load_layouts(source)
    groups = {key: value for key, value in partitions.items()
              if key == "validation" or key.startswith("shifted_validation_")}
    evaluation, rows = config["evaluation"], []
    start = time.monotonic()
    # Small one-episode matrix multiplies run faster without intra-op threads.
    torch.set_num_threads(1)
    with (output / "episodes.jsonl").open("x") as episodes, (output / "trajectories.jsonl").open("x") as traces:
        for nfe in evaluation["euler_steps"]:
            for group, scenes in groups.items():
                records = []
                for scene in scenes:
                    policy = model_policy(model, nfe, evaluation["probe_times"], config["noise"]["sigma"],
                                          evaluation["seed"], scene.layout_id)
                    record, trace = rollout(scene, policy, config["horizon"], config["scene"]["max_obstacles"],
                        evaluation["execute_steps"], evaluation["max_steps"], evaluation["goal_tolerance"],
                        evaluation["probe_times"])
                    record.update(group=group, euler_steps=nfe)
                    trace.update(group=group, euler_steps=nfe)
                    episodes.write(json.dumps(record, allow_nan=False) + "\n")
                    traces.write(json.dumps(trace, allow_nan=False) + "\n")
                    records.append(record)
                row = dict(group=group, euler_steps=nfe, **aggregate(records, evaluation["probe_times"]))
                rows.append(row)
                episodes.flush()
                traces.flush()
                print(json.dumps(row), flush=True)
    write_json(output / "metrics.json", dict(rows=rows, training=report, noise=config["noise"],
        evaluation_seconds=time.monotonic() - start, test_policy_evaluated=False, loss_curve=plot_losses(output),
        selection="Shared settings: maximize IID validation reach at Euler 10; target >= 0.90",
        uncertainty="Single network seed and one evaluation noise stream per layout; not a method comparison"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("data", "baseline"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--noise-mode", choices=("library", "fresh"))
    args = parser.parse_args()
    if not os.environ.get("AG_RUN_DIR") or not os.environ.get("AG_SNAPSHOT"):
        raise RuntimeError("Use snapshot launch_run.sh")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only: launch GPU none")
    config = json.loads(Path(args.config).read_text())
    if args.sigma is not None:
        config["noise"]["sigma"] = args.sigma
    if args.noise_mode:
        config["noise"]["mode"] = args.noise_mode
    validate_config(config)
    if not 1 <= config["cpu_threads"] <= 48:
        raise ValueError("CPU thread budget exceeded")
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    write_json(output / "config.json", config)
    write_json(output / "runtime.json", dict(run_id=os.environ["AG_RUN_ID"], snapshot=os.environ["AG_SNAPSHOT"],
        torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
        cpu_threads=config["cpu_threads"], cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], data_dir=args.data_dir))
    start = time.monotonic()
    if args.mode == "data":
        prepare(config, output)
    else:
        if args.data_dir is None:
            raise ValueError("Baseline requires prepared data")
        baseline(config, args.data_dir, output)
    write_json(output / "completion.json", dict(seconds=time.monotonic() - start, mode=args.mode))


if __name__ == "__main__":
    main()
