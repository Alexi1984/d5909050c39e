"""Differentiate the paired endpoint L1 at each Euler call and along a parameter direction."""
import argparse
import math
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf

from openwam.dataloader.registry import build_dataset
from openwam.deploy.model_loader import load_from_checkpoint_dir
from scripts.server.libero_data.format import write_json
from scripts.server.libero_scene_metric.check_pure_flow import matched_windows


def forward(model, inputs, stage=None, perturbation=None):
    calls = []

    def observe(module, args, output):
        index = len(calls)
        if index in (1, 2):
            assert torch.all(args[1] == (index - 1) / 2)
        calls.append(output)
        return output + perturbation if index == stage else output

    hook = model.policy_net.register_forward_hook(observe)
    try:
        torch.manual_seed(621)  # Identical random time and dropout masks in all paired evaluations.
        loss = model.compute_loss(**inputs)["loss_action"]
    finally:
        hook.remove()
    assert len(calls) == (3 if model.consistency_weight else 1)
    return loss, calls[1:]


def compare_difference(analytic, evaluate):
    result = []
    for epsilon in (1e-5, 1e-6):
        numerical = (evaluate(epsilon) - evaluate(-epsilon)) / (2 * epsilon)
        relative = abs(analytic - numerical) / abs(analytic)
        result.append(dict(epsilon=epsilon, numerical=numerical, relative_error=relative))
    assert result[-1]["relative_error"] < .01, (analytic, result)
    return dict(analytic=analytic, central_differences=result)


def check(run, dataset, samples):
    weight, = (run / "outputs/checkpoints").glob("*/checkpoint_step_104380.safetensors")
    _, model = load_from_checkpoint_dir(str(weight.parent), device="cpu", ckpt_name=weight.name)
    assert (model.consistency_weight, model.consistency_train_steps, model.endpoint_penalty_weight) == (1., 2, 0.)
    model.configure_training_dataset(dataset)
    model.train()
    model._log_reference_metrics = True
    assert model.dtype == torch.float32
    inputs = model.prepare_inputs(samples)
    full, velocities = forward(model, inputs)
    fp32_norms = [g.norm().item() for g in torch.autograd.grad(full, velocities)]
    assert all(math.isfinite(v) and v > 0 for v in fp32_norms)

    # Use double precision for small centered perturbations of the saved float32 weights.
    model.set_dtype_device(torch.float64, torch.device("cpu"))
    inputs = model.prepare_inputs(samples)
    params = [p for p in model.policy_net.parameters() if p.requires_grad]
    model.consistency_weight = 0.
    flow, _ = forward(model, inputs)
    flow_grads = torch.autograd.grad(flow, params)
    model.consistency_weight = 1.
    combined, velocities = forward(model, inputs)
    measured_l1 = model._last_metrics["consistency_loss"]
    assert abs((combined - flow).item() - measured_l1) < 1e-12
    gradients = torch.autograd.grad(combined, [*velocities, *params])
    end_grads = [both - local for both, local in zip(gradients[2:], flow_grads)]
    end_norm = math.sqrt(sum(g.square().sum().item() for g in end_grads))
    assert math.isfinite(end_norm) and end_norm > 0

    def endpoint(stage=None, shift=None):
        forward(model, inputs, stage, shift)
        return model._last_metrics["consistency_loss"]

    steps = []
    with torch.no_grad():
        for stage, gradient in enumerate(gradients[:2], 1):
            norm = gradient.norm().item()
            assert math.isfinite(norm) and norm > 0
            unit = gradient / norm
            steps.append(compare_difference(norm, lambda h: endpoint(stage, h * unit)))
        original = [p.clone() for p in params]

        def parameter_probe(h):
            for p, start, grad in zip(params, original, end_grads):
                p.copy_(start).add_(grad, alpha=h / end_norm)
            return endpoint()

        try:
            parameter_check = compare_difference(end_norm, parameter_probe)
        finally:
            for p, start in zip(params, original):
                p.copy_(start)
    return dict(checkpoint=str(weight), float32_velocity_gradient_norms=fp32_norms,
                float64_endpoint_l1=measured_l1, velocity_checks=steps,
                parameter_tensors=len(params), parameter_direction_check=parameter_check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_run", type=Path)
    parser.add_argument("b_run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    runs = [args.a_run, args.b_run]
    datasets = [build_dataset(OmegaConf.load(run / "outputs/hydra/.hydra/config.yaml").dataloader) for run in runs]
    samples, keys = matched_windows(*datasets)
    result = dict(window_draw_active=keys, random_seed=621)
    for label, run, dataset, batch in zip(("A", "B-arm"), runs, datasets, samples):
        result[label] = check(run, dataset, batch)
        print(label, result[label], flush=True)
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/consistency_gradient.json", result)


if __name__ == "__main__":
    main()
