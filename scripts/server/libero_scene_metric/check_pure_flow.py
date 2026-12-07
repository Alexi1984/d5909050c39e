"""Verify the pure A and arm-B training losses and gradients on matched official windows."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from f7vt25v5.libero_scene_metric.labels import decode_points
from f7vt25v5.libero_scene_metric.manifold import to_eef10, unpack
from f7vt25v5.libero_scene_metric.paths import DiscretePath, NetworkPath, arc_velocity
from openwam.dataloader.registry import build_dataset
from openwam.model import build_architecture, resolve_architecture_config
from openwam.model.action_flow import rfmp


def matched_windows(ds_a, ds_b):
    labels = ds_b._labels.paths
    rng = np.random.default_rng(42)
    samples, keys = [[], []], []
    counts = [0, 0]
    for window in rng.permutation(len(ds_b)):
        draw = int(rng.integers(labels.draws))
        active = labels.row(int(window), draw) >= 0
        if counts[int(active)] == 4:
            continue
        ds_a.set_epoch(draw)
        ds_b.set_epoch(draw)
        a, b = ds_a[int(window)], ds_b[int(window)]
        assert set(b) - set(a) == {"path_points", "path_active"}
        assert bool(b["path_active"]) == active
        for name in a:
            if torch.is_tensor(a[name]):
                assert torch.equal(a[name], b[name]), (window, draw, name)
            elif name == "prompt":
                assert a[name] == b[name]
        samples[0].append(a)
        samples[1].append(b)
        keys.append([int(window), draw, bool(active)])
        counts[int(active)] += 1
        if counts == [4, 4]:
            return samples, keys
    raise RuntimeError("Expected four active and four inactive windows")


def reference_loss(curve, mask, xt, time, output):
    """Differentiate reconstructed states and fit the two column derivatives by least squares."""
    rows = torch.arange(len(time))
    t = time.detach().double()
    h = 1e-5
    center = curve.sample_state(rows, t)[0]
    x_error = (to_eef10(center) - xt.double()).abs().max().item()
    assert x_error < 2e-6, x_error
    left = curve.sample_state(rows, t - h)[0]
    right = curve.sample_state(rows, t + h)[0]
    dp, dr, dg = unpack((right - left) / (2 * h))
    rotation = unpack(center)[1]
    skew = rotation.mT @ dr
    skew = (skew - skew.mT) / 2
    angular = torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1)
    axes = torch.eye(3, dtype=torch.double)
    jacobian = torch.cat([rotation @ torch.linalg.cross(axes, axis.expand_as(axes)).T for axis in axes[:2]], dim=-2)
    projected = (torch.linalg.pinv(jacobian) @ output[..., 3:9, None].double()).squeeze(-1)
    predicted = torch.cat((output[..., :3], projected, output[..., 9:]), dim=-1)
    target = torch.cat((dp, angular, dg), dim=-1)
    return (predicted - target)[mask].square().mean(), x_error


def check_arm(cfg, dataset, samples, knots, scene_active):
    torch.manual_seed(cfg.project.seed)
    spec = resolve_architecture_config(cfg.model)
    model = build_architecture(spec.registry_name, spec.params)
    model.configure_training_dataset(dataset)
    model.train()
    assert (model.consistency_weight, model.endpoint_penalty_weight) == (0, 0)
    assert (model.solver, model.num_sampling_steps) == ("euler", 2)
    inputs = model.prepare_inputs(samples)
    block = slice(model.n_obs_steps - 1, model.n_obs_steps - 1 + model.n_action_steps)
    target, mask = inputs["actions"][:, block], inputs["action_mask"][:, block]
    assert torch.equal(mask, mask[..., :1].expand_as(mask))
    start = rfmp.unpack_state(inputs["start_state"], target.dtype)
    curve = NetworkPath(DiscretePath(knots, arc_velocity(knots)[0]), start, target, ~scene_active)
    params = [p for p in model.policy_net.parameters() if p.requires_grad]
    captures = []
    handle = model.register_forward_hook(lambda module, args, out: captures.append((args[0], args[1], out)))
    with patch.object(rfmp, "integrate", side_effect=AssertionError("Training called the ODE solver")), \
         patch.object(model, "_endpoint_penalty_of", side_effect=AssertionError("Training called the endpoint penalty")):
        for steps in (2, 1, 7):
            model.num_sampling_steps = model.consistency_train_steps = steps
            torch.manual_seed(621)
            captures.clear()
            loss = model.compute_loss(**inputs)["loss"]
            assert len(captures) == 1
            grads = torch.autograd.grad(loss, params, retain_graph=steps == 2)
            if steps == 2:
                expected, x_error = reference_loss(curve, mask[..., 0], *captures[0])
                ref_grads = torch.autograd.grad(expected, params)
                norm = sum(g.double().square().sum() for g in ref_grads).sqrt().item()
                error = sum((g.double() - r.double()).square().sum() for g, r in zip(grads, ref_grads)).sqrt().item()
                assert norm > 0 and error / norm < 2e-5, (error, norm)
                assert abs(loss.item() - expected.item()) < 2e-6
                first, baseline = loss.item(), grads
            else:
                assert loss.item() == first and all(torch.equal(g, old) for g, old in zip(grads, baseline))
    handle.remove()
    return dict(loss=first, finite_difference_loss=expected.item(), maximum_state_error=x_error,
                gradient_relative_error=error/norm, gradient_norm=norm, parameter_tensors=len(params),
                valid_action_rows=int(mask[..., 0].sum()), step_counts_with_identical_gradients=[2, 1, 7])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    configs = [OmegaConf.load(run / "outputs/hydra/.hydra/config.yaml") for run in (args.run_a, args.run_b)]
    datasets = [build_dataset(cfg.dataloader) for cfg in configs]
    samples, keys = matched_windows(*datasets)
    knots = decode_points(torch.stack([s["path_points"] for s in samples[1]]))
    active = torch.stack([s["path_active"] for s in samples[1]])
    result = {"window_draw_active": keys}
    for arm, cfg, ds, batch, flags in zip(("A", "B-arm"), configs, datasets, samples, (torch.zeros_like(active), active)):
        result[arm] = check_arm(cfg, ds, batch, knots, flags)
    output = json.dumps(result, indent=2, allow_nan=False)
    (Path(os.environ["AG_RUN_DIR"]) / "outputs/pure_flow.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
