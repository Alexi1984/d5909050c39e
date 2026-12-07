"""Create an evaluation-only checkpoint view and measure its actual Euler velocity calls."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.deploy.model_loader import load_from_checkpoint_dir
from scripts.action_policy.make_sampling_view import make_sampling_view


@torch.inference_mode()
def check_first_half(model, weight, dataset):
    from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d

    _, original = load_from_checkpoint_dir(str(weight.parent), device="cuda", ckpt_name=weight.name)
    original.configure_training_dataset(dataset)
    original.eval()
    assert not original.sample_first_half and model.sample_first_half
    assert original.num_sampling_steps == original.consistency_train_steps == model.consistency_train_steps == 2
    indices = [0, 7021, len(dataset) // 2, len(dataset) - 8]
    batch = model.prepare_inputs([dataset[i] for i in indices])
    args = [batch[k] for k in ("obs_images", "obs_state", "text_emb", "history")]
    endpoint_difference = 0.
    seeds = (1729, 3011)
    for seed in seeds:
        torch.manual_seed(seed)
        endpoint, trajectory = original.infer_actions(*args, return_trajectory=True)
        assert len(trajectory) == 3 and torch.equal(endpoint, trajectory[2])
        torch.manual_seed(seed)
        actual = model.infer_actions(*args)
        torch.testing.assert_close(actual, trajectory[1], rtol=0, atol=0)
        expected = original.normalizer.unnormalize(trajectory[1].float().cpu().numpy())
        observed = model.normalizer.unnormalize(actual.float().cpu().numpy())
        for block_a, block_b in zip(expected, observed):
            for a, b in zip(block_a, block_b):
                np.testing.assert_array_equal(native_eef10_to_libero7d(a), native_eef10_to_libero7d(b))
        endpoint_difference = max(endpoint_difference, (actual - endpoint).abs().max().item())
    assert endpoint_difference > 0
    return dict(indices=indices, seeds=seeds, blocks=len(indices) * len(seeds),
                verified_control_steps=len(indices) * len(seeds) * model.n_action_steps,
                max_abs_midpoint_difference=0., max_abs_endpoint_difference=endpoint_difference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weight", type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--first-half", action="store_true", help="Execute only the first update of two-step Euler")
    args = parser.parse_args()
    weight = args.weight.resolve(strict=True)
    outputs = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    view = outputs / "checkpoints" / (f"euler-{args.steps}-first-half" if args.first_half else f"euler-{args.steps}")
    view.parent.mkdir()
    metadata = make_sampling_view(weight.parent, weight.name, "euler", args.steps, view, first_half=args.first_half)
    source_config = OmegaConf.load(weight.parent / "config.yaml")
    expected_config = OmegaConf.create(OmegaConf.to_container(source_config, resolve=False))
    for key, value in metadata["overrides"].items():
        OmegaConf.update(expected_config, key, value)
    if OmegaConf.to_container(expected_config, resolve=False) != OmegaConf.to_container(
        OmegaConf.load(view / "config.yaml"), resolve=False
    ):
        raise ValueError("Unexpected difference between the source and evaluation configurations")
    for name in (weight.name, "normalization_stats.npy"):
        if not (view / name).samefile(weight.parent / name):
            raise ValueError(f"Evaluation view changed checkpoint asset {name}")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    _, model = load_from_checkpoint_dir(str(view), device="cuda", ckpt_name=weight.name)
    if (model.variant, model.flow_geometry, model.solver, model.num_sampling_steps, model.use_ema) != (
        "a2a_dit", "so3", "euler", args.steps, True
    ):
        raise ValueError("Loaded model does not match the requested A2A sampling configuration")
    dataset = LiberoHistoryDataset(args.dataset, history_rotation_scale="command_range")
    model.configure_training_dataset(dataset)
    model.eval()
    dataset_index = 7021
    inputs = model.prepare_inputs([dataset[dataset_index]])
    times = []

    def record_time(module, args, output):
        times.append(args[1].item())

    hook = model.ema_net.register_forward_hook(record_time)
    try:
        with torch.inference_mode():
            actions = model.infer_actions(inputs["obs_images"], inputs["obs_state"], inputs["text_emb"], inputs["history"])
    finally:
        hook.remove()
    executed_steps = 1 if args.first_half else args.steps
    torch.testing.assert_close(torch.tensor(times), torch.arange(executed_steps) / args.steps)
    if actions.shape != (1, 8, 10) or not torch.isfinite(actions).all():
        raise ValueError(f"Invalid action block from the deployed policy, shape {tuple(actions.shape)}")

    check = dict(weight=str(weight), view=str(view), solver=model.solver, dataset_index=dataset_index,
                 source_sampling_steps=source_config.model.architecture.num_sampling_steps,
                 consistency_train_steps=model.consistency_train_steps, sampling_steps=args.steps,
                 executed_steps=executed_steps, generation_end=executed_steps / args.steps,
                 ema_forward_times=times, action_shape=list(actions.shape), finite=True)
    if args.first_half:
        check["original_trajectory_check"] = check_first_half(model, weight, dataset)
    with (outputs / "sampling_check.json").open("x") as stream:
        json.dump(check, stream, indent=2)
    print(json.dumps(check))


if __name__ == "__main__":
    main()
