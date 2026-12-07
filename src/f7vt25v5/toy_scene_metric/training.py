"""Fixed-budget CPU training; selection uses only held-out validation pairs."""

import json
import math
import time

import torch

from .model import VelocityMLP


def train(train_pairs, val_pairs, train_path, val_path, config, output_dir):
    torch.manual_seed(config["seed"])
    model = VelocityMLP(train_pairs.condition.shape[1], horizon=config["horizon"],
                        action_scale=config.get("action_scale", config["planner"]["step_size"]), **config["model"]).cpu()
    settings = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    rng = torch.Generator().manual_seed(config["seed"] + 101)
    val_rng = torch.Generator().manual_seed(settings.get("validation_seed", config["seed"] + 202))
    noise_rng = torch.Generator().manual_seed(config.get("noise", {}).get("seed", 6174) + 1)
    val_indices = torch.randperm(len(val_pairs.a0), generator=val_rng)[:settings["validation_pairs"]]
    val_times = torch.rand(len(val_indices), generator=val_rng)
    val_actions, val_velocities = val_path.sample(val_indices, val_times)
    best_loss, best_state, best_step = math.inf, None, None
    start = time.monotonic()
    with (output_dir / "training.jsonl").open("x") as log:
        for step in range(1, settings["steps"] + 1):
            model.train()
            indices = torch.randint(len(train_pairs.a0), (settings["batch_size"],), generator=rng)
            s = torch.rand(settings["batch_size"], generator=rng)
            if config.get("noise", {}).get("mode", "library") == "fresh":
                if train_pairs.history is None:
                    raise ValueError("Fresh noise control needs saved histories")
                source = train_pairs.history[indices] + config["noise"]["sigma"] * model.action_scale * torch.randn(
                    (len(indices), config["horizon"], 2), generator=noise_rng)
                target = train_pairs.a1[indices] - source
                actions = source + s[:, None, None] * target
            else:
                actions, target = train_path.sample(indices, s)
            prediction = model(actions, s, train_pairs.condition[indices])
            loss = ((prediction - target) / model.action_scale).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            ratio = (1 + math.cos(math.pi * step / settings["steps"])) / 2
            optimizer.param_groups[0]["lr"] = settings["learning_rate"] * (0.1 + 0.9 * ratio)
            if step == 1 or step % settings["log_every"] == 0 or step == settings["steps"]:
                model.eval()
                with torch.no_grad():
                    val_prediction = model(val_actions, val_times, val_pairs.condition[val_indices])
                    val_loss = ((val_prediction - val_velocities) / model.action_scale).square().mean().item()
                if not math.isfinite(val_loss):
                    raise FloatingPointError("Nonfinite validation loss")
                if val_loss < best_loss:
                    best_loss, best_step = val_loss, step
                    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                record = dict(step=step, normalized_train_mse=loss.item(), normalized_val_mse=val_loss,
                              elapsed_seconds=time.monotonic() - start)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with (output_dir / "model.pt").open("xb") as handle:
        torch.save(dict(state_dict=best_state, config=config, selected_step=best_step,
                        selection="minimum fixed validation-pair flow loss"), handle)
    return model, dict(selected_step=best_step, normalized_val_mse=best_loss,
                       parameter_count=sum(p.numel() for p in model.parameters()),
                       seconds=time.monotonic() - start, device=str(next(model.parameters()).device))
