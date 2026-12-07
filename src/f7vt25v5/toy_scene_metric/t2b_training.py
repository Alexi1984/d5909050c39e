"""Fixed B3 optimization, held-out checkpoint selection and lambda calibration."""

import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .diagnostics import save_npz
from .audit import loss_svg
from .metric import SceneMetric
from .model import VelocityMLP
from .paths import LinearPath, SelectivePath
from .run import write_json
from .t2b_model import FlowMapMLP, endpoint_penalty, flow_map_losses, phi


def make_model(config, condition_dim, generator):
    cls = VelocityMLP if generator == "euler" else FlowMapMLP
    return cls(condition_dim, horizon=config["horizon"], action_scale=config["action_scale"], **config["model"]).cpu()


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    generator = checkpoint.get("generator", "euler")
    condition_dim = 4 + 4 * config["scene"]["max_obstacles"]
    model = make_model(config, condition_dim, generator)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def load_path(pairs, path_dir):
    if path_dir is None:
        return LinearPath(pairs.a0, pairs.a1)
    return SelectivePath.load(Path(path_dir) / "paths.npz", pairs.a0, pairs.a1, pairs.sample_ids)


def objective(model, generator, action, target, s, r, condition, penalty_metric=None, weight=0.):
    if generator == "euler":
        prediction = model(action, s, condition)
        anchor = ((prediction - target) / model.action_scale).square().mean()
        consistency = anchor.new_zeros(())
        endpoint = action + (1-s)[:, None, None] * prediction if weight else None
    else:
        anchor, consistency = flow_map_losses(model, action, s, r, condition, target)
        endpoint = phi(model, action, s, torch.ones_like(s), condition) if weight else None
    penalty = endpoint_penalty(endpoint, penalty_metric) if weight else anchor.new_zeros(())
    return anchor + consistency + weight * penalty, (anchor, consistency, penalty)


def geometry_for_pairs(pairs, scenes, config):
    return SceneMetric.from_pairs(pairs, np.arange(len(pairs.a0)), scenes,
        action_scale=config["action_scale"], ell=.05, kind="soft", shrink=0.)


def train(config, pairs, paths, scenes, generator, weight, output):
    torch.manual_seed(config["seed"])
    model = make_model(config, pairs["train"].condition.shape[1], generator)
    settings = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    rng = torch.Generator().manual_seed(config["seed"] + 101)
    interval_rng = torch.Generator().manual_seed(config["seed"] + config["t2b"]["consistency_seed_offset"])
    val_rng = torch.Generator().manual_seed(settings["validation_seed"])
    val_indices = torch.randperm(len(pairs["validation"].a0), generator=val_rng)[:settings["validation_pairs"]]
    val_s = torch.rand(len(val_indices), generator=val_rng)
    val_r = val_s + (1-val_s) * torch.rand(len(val_indices), generator=val_rng)
    val_actions, val_target = paths["validation"].sample(val_indices, val_s)
    val_condition = pairs["validation"].condition[val_indices]
    save_npz(output / "validation_queries.npz", indices=val_indices.numpy(), s=val_s.numpy(), r=val_r.numpy(),
             sample_ids=pairs["validation"].sample_ids[val_indices.numpy()])
    train_metric = geometry_for_pairs(pairs["train"], scenes["train"], config) if weight else None
    val_metric = geometry_for_pairs(pairs["validation"], scenes["validation"], config).select(val_indices) if weight else None
    best_loss, best_state, best_step = math.inf, None, None
    start = time.monotonic()
    with (output / "training.jsonl").open("x") as log:
        for step in range(1, settings["steps"] + 1):
            model.train()
            indices = torch.randint(len(pairs["train"].a0), (settings["batch_size"],), generator=rng)
            s = torch.rand(settings["batch_size"], generator=rng)
            r = s + (1-s) * torch.rand(len(s), generator=interval_rng) if generator == "flow-map" else s
            action, target = paths["train"].sample(indices, s)
            metric = train_metric.select(indices) if weight else None
            loss, terms = objective(model, generator, action, target, s, r, pairs["train"].condition[indices], metric, weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            ratio = (1 + math.cos(math.pi * step / settings["steps"])) / 2
            optimizer.param_groups[0]["lr"] = settings["learning_rate"] * (.1 + .9 * ratio)
            if step == 1 or step % settings["log_every"] == 0 or step == settings["steps"]:
                model.eval()
                with torch.no_grad():
                    val_loss, val_terms = objective(model, generator, val_actions, val_target, val_s, val_r, val_condition, val_metric, weight)
                val_value = val_loss.item()
                if not math.isfinite(val_value):
                    raise FloatingPointError("Nonfinite validation objective")
                if val_value < best_loss:
                    best_loss, best_step = val_value, step
                    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                row = dict(step=step, train_objective=loss.item(), validation_objective=val_value,
                    train_anchor=terms[0].item(), train_consistency=terms[1].item(), train_penalty=terms[2].item(),
                    validation_anchor=val_terms[0].item(), validation_consistency=val_terms[1].item(), validation_penalty=val_terms[2].item(),
                    elapsed_seconds=time.monotonic()-start)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with (output / "model.pt").open("xb") as handle:
        torch.save(dict(state_dict=best_state, config=config, selected_step=best_step, generator=generator,
                        penalty_weight=weight, selection=config["t2b"]["checkpoint_selection"]), handle)
    report = dict(selected_step=best_step, validation_objective=best_loss, seconds=time.monotonic()-start,
        parameter_count=sum(p.numel() for p in model.parameters()), device="cpu", generator=generator, penalty_weight=weight)
    write_json(output / "training_summary.json", report)
    curve_rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
    loss_svg([dict(step=row["step"], normalized_train_mse=row["train_anchor"],
                   normalized_val_mse=row["validation_anchor"]) for row in curve_rows],
             output / "anchor_loss.svg", f"{generator}: normalized anchor loss", best_step)
    return model, report


def calibrate(config, pairs, scenes, checkpoint_path, output):
    model, checkpoint = load_model(checkpoint_path)
    for key in ("training", "model", "noise", "action_scale", "horizon", "seed"):
        if config[key] != checkpoint["config"][key]:
            raise ValueError(f"B3 calibration checkpoint mismatch: {key}")
    rng = torch.Generator().manual_seed(config["t2b"]["calibration_seed"])
    geometry = geometry_for_pairs(pairs, scenes, config)
    path = LinearPath(pairs.a0, pairs.a1)
    rows = []
    with torch.no_grad():
        for batch in range(config["t2b"]["calibration_batches"]):
            indices = torch.randint(len(pairs.a0), (config["training"]["batch_size"],), generator=rng)
            s = torch.rand(len(indices), generator=rng)
            action, target = path.sample(indices, s)
            prediction = model(action, s, pairs.condition[indices])
            fm = ((prediction-target)/model.action_scale).square().mean().item()
            endpoint = action + (1-s)[:, None, None] * prediction
            penalty = endpoint_penalty(endpoint, geometry.select(indices)).item()
            rows.append(dict(batch=batch, fm=fm, penalty=penalty))
    fm, penalty = np.mean([[row["fm"], row["penalty"]] for row in rows], axis=0)
    if penalty <= 0 or not math.isfinite(penalty):
        raise ValueError("Cannot calibrate lambda from zero/nonfinite penalty")
    lambda0 = float(fm/penalty)
    report = dict(checkpoint=str(checkpoint_path), selected_step=checkpoint["selected_step"],
        seed=config["t2b"]["calibration_seed"], batches=len(rows), batch_size=config["training"]["batch_size"],
        mean_fm=float(fm), mean_penalty=float(penalty), lambda0=lambda0,
        grid=[factor*lambda0 for factor in (.3, 1., 3.)], batch_values=rows,
        definition="mean per-coordinate normalized FM squared error divided by mean per-sample sum of circle soft barriers; original radii, ell=.05")
    write_json(output / "calibration.json", report)
    print(json.dumps(report), flush=True)
    return report
