"""Separate action prediction bias from variation over noise draws for a fixed observation."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from omegaconf import OmegaConf
import torch

sys.path.insert(0, os.environ["OPENWAM_CODE"])

from openwam.dataloader import build_dataset  # noqa: E402
from openwam.deploy.model_loader import load_from_checkpoint_dir  # noqa: E402
from scripts.action_policy.sampling_diagnostics import geodesic_angle, parse_settings  # noqa: E402

POSITION, ROTATION, GRIPPER = slice(0, 3), slice(3, 9), 9


def reseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect(model, samples, batch_size, num_noises, solver, steps, seed):
    """返回 (窗口数, 噪声数, 执行行数, 动作维度) 的归一化动作，以及目标动作。"""
    model.solver, model.num_sampling_steps = solver, steps
    reseed(seed)
    predictions, targets = [], []
    for offset in range(0, len(samples), batch_size):
        batch = model.prepare_inputs(samples[offset:offset + batch_size])
        inputs = {key: batch[key] for key in ("obs_images", "obs_state", "text_emb", "history")}
        inputs = {key: None if value is None else value.repeat_interleave(num_noises, dim=0)
                  for key, value in inputs.items()}
        actions = model.infer_actions(**inputs)
        predictions.append(actions.reshape(-1, num_noises, *actions.shape[1:]).cpu().double())
        start = model.n_obs_steps - 1
        targets.append(batch["actions"][:, start:start + model.n_action_steps].cpu().double())
    return torch.cat(predictions), torch.cat(targets)


def decompose(x, y):
    """x: (..., K, 行, 维)；y: (..., 行, 维)。返回总 RMSE、偏差 RMSE、离散度（标准差）。"""
    num_noises = x.shape[1]
    mean, variance = x.mean(1), x.var(1).mean().item()
    total = (x - y[:, None]).square().mean().item()
    bias_squared = (mean - y).square().mean().item() - variance / num_noises
    if abs(total - bias_squared - variance) > 1e-9 + 1e-9 * total:
        raise RuntimeError(f"误差分解不成立：{total} {bias_squared} {variance}")
    return {"rmse": total ** .5, "bias": max(bias_squared, 0.) ** .5, "std": variance ** .5}


def rotation_stats(x, y):
    mean = x[..., ROTATION].mean(1)
    target = y[:, None][..., ROTATION].expand_as(x[..., ROTATION])
    return {"to_target_rad": geodesic_angle(x[..., ROTATION], target).mean().item(),
            "mean_to_target_rad": geodesic_angle(mean, y[..., ROTATION]).mean().item(),
            "spread_rad": geodesic_angle(x[..., ROTATION], mean[:, None].expand_as(x[..., ROTATION])).mean().item()}


def jitter(x):
    return (x[..., 2:, POSITION] - 2 * x[..., 1:-1, POSITION] + x[..., :-2, POSITION]).square().mean().sqrt().item()


def summarize(x, y):
    return {"position": decompose(x[..., POSITION], y[..., POSITION]),
            "first_row_position_std": x[:, :, 0][..., POSITION].var(1).mean().sqrt().item(),
            "gripper": decompose(x[..., [GRIPPER]], y[..., [GRIPPER]]),
            "gripper_sign_mismatch": (torch.sign(x[..., GRIPPER]) != torch.sign(y[:, None][..., GRIPPER])).double().mean().item(),
            "rotation": rotation_stats(x, y),
            "position_jitter_rms": jitter(x),
            "target_position_jitter_rms": jitter(y)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--ckpt-dir", "--ckpt-name", "--dataset-dir", "--history-stats", "--settings", "--output"):
        parser.add_argument(name, required=True)
    parser.add_argument("--num-windows", type=int, default=512)
    parser.add_argument("--num-noises", type=int, default=8)
    parser.add_argument("--window-seed", type=int, default=0)
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    started = time.perf_counter()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    source = Path(args.ckpt_dir).resolve(strict=True)
    settings = parse_settings(args.settings, None, None)
    if ("euler", 1) not in settings or args.num_noises < 2:
        raise ValueError("settings 须含 euler:1，num_noises 至少 2")
    cfg, model = load_from_checkpoint_dir(str(source), device=args.device, ckpt_name=args.ckpt_name)
    if model.variant != "fm_dit" or not model.use_ema or model.action_dim != 10:
        raise ValueError("只用于带 EMA、10 维动作的 fm_dit")
    data_cfg = deepcopy(cfg)
    data_cfg.dataloader.dataset_dir = str(Path(args.dataset_dir).resolve(strict=True))
    data_cfg.dataloader.history_stats_path = str(Path(args.history_stats).resolve(strict=True))
    dataset = build_dataset(data_cfg.dataloader, split="train")
    indices = np.random.default_rng(args.window_seed).choice(len(dataset), args.num_windows, replace=False)
    samples = [dataset[int(index)] for index in indices]
    model._encode_text(list(dict.fromkeys(sample["prompt"] for sample in samples)))

    predictions, target = {}, None
    for solver, steps in settings:
        begun = time.perf_counter()
        predictions[(solver, steps)], current = collect(
            model, samples, args.batch_size, args.num_noises, solver, steps, args.noise_seed)
        if target is not None and not torch.equal(target, current):
            raise RuntimeError("各设置的目标动作不同")
        target = current
        print(f"{solver}:{steps} {time.perf_counter() - begun:.1f}s", flush=True)

    grip = target[..., GRIPPER]
    transition = (grip.max(1).values - grip.min(1).values) > .5
    reference = predictions[("midpoint", max(s for k, s in settings if k == "midpoint"))]
    euler1 = predictions[("euler", 1)]
    results = []
    for (solver, steps), x in predictions.items():
        entry = {"solver": solver, "num_sampling_steps": steps, "all_windows": summarize(x, target),
                 "gripper_transition_windows": summarize(x[transition], target[transition]),
                 "other_windows": summarize(x[~transition], target[~transition]),
                 "position_rms_to_finest_midpoint_same_noise": (x - reference)[..., POSITION].square().mean().sqrt().item(),
                 "position_rms_mean_to_euler1_mean": (x.mean(1) - euler1.mean(1))[..., POSITION].square().mean().sqrt().item()}
        results.append(entry)
        a = entry["all_windows"]
        print(f"{solver:8s}{steps:3d} pos rmse {a['position']['rmse']:.4f} bias {a['position']['bias']:.4f} "
              f"std {a['position']['std']:.4f} | rot err {a['rotation']['to_target_rad']:.4f} "
              f"spread {a['rotation']['spread_rad']:.4f} | jitter {a['position_jitter_rms']:.4f} | "
              f"to-finest {entry['position_rms_to_finest_midpoint_same_noise']:.4f} "
              f"mean-to-eul1 {entry['position_rms_mean_to_euler1_mean']:.4f}", flush=True)

    report = {"checkpoint": str(source / args.ckpt_name), "config": OmegaConf.to_container(cfg.model.architecture, resolve=False),
              "num_windows": args.num_windows, "num_noises": args.num_noises, "window_seed": args.window_seed,
              "noise_seed": args.noise_seed, "num_gripper_transition_windows": int(transition.sum()),
              "window_indices": indices.tolist(), "results": results, "elapsed_seconds": time.perf_counter() - started}
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("SPREAD_DONE", flush=True)


if __name__ == "__main__":
    main()
