"""Compare two half-step Euler updates with the training curve and the demonstrated commands."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from f7vt25v5.libero_scene_metric.labels import PathLabels, decode_points
from f7vt25v5.libero_scene_metric.paths import displaced_training_path
from audit_ab_paths import load_model, policy_states
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.model.action_flow import rfmp
from scripts.server.libero_data.window_scene import WindowSceneIndex


def select_windows(labels, index, number, seed):
    rng = np.random.default_rng(seed)
    groups = {False: [], True: []}
    seen = set()
    while min(map(len, groups.values())) < number:
        w = int(rng.integers(labels.windows))
        draw = int(rng.integers(labels.draws))
        active = labels.row(w, draw) >= 0
        episode, step = index.locate(w)
        if len(groups[active]) < number and w not in seen and step + 8 < episode["length"]:
            groups[active].append((w, draw, active, episode["official_hdf5"]))
            seen.add(w)
    return groups[False] + groups[True]


@torch.inference_mode()
def measure(models, samples, check_step_sizes=False, check_gripper=False, sampling_steps=(4, 8, 16)):
    ins = models[0].prepare_inputs(samples)
    lo = models[0].n_obs_steps - 1
    target = ins["actions"][:, lo:lo + 8]
    assert ins["action_mask"][:, lo:lo + 8].all()
    start = rfmp.unpack_state(ins["start_state"], target.dtype)
    t0 = target.new_zeros(len(samples))
    half = t0 + .5
    mask = ins["path_active"]
    knots = decode_points(ins["path_points"])
    result = {}

    def translation(value):
        # LIBERO accepts translation in [-1,1]; the checkpoint inverse scaling is affine.
        physical = models[0].normalizer.unnormalize(value.cpu().numpy())
        return np.clip(physical[..., :3], -1., 1.)

    def at_xyz(position):
        x = target.clone()
        x[..., :3] = position
        return translation(x)

    def mae(x, y):
        return np.abs(x - y).mean(axis=(1, 2))

    demo = translation(target)
    for name, model in zip(("a", "b"), models):
        active = mask if name == "b" else torch.zeros_like(mask)
        _, _, v0, _, _ = displaced_training_path(start, target, t0, knots, active)
        label_mid, _, vh, _, _ = displaced_training_path(start, target, half, knots, active)
        mid, end = policy_states(model, ins, start)
        net = model.ema_net
        condition = net.encode_condition(ins["obs_images"], ins["obs_state"], ins["text_emb"])
        from_label = net(label_mid, half, condition)
        from_generated = net(mid, half, condition)
        np.testing.assert_allclose(at_xyz(mid[..., :3] + .5 * from_generated[..., :3]), translation(end), atol=1e-5)
        # Each reference velocity is evaluated on the reference curve. A conditional curve alone
        # does not define a ground-truth velocity off that curve.
        m = translation(label_mid)
        r = {
            "tangent_first_half_to_label_mid": mae(at_xyz(start[0] + .5 * v0), m),
            "tangent_second_half_from_label_mid_to_demo": mae(at_xyz(label_mid[..., :3] + .5 * vh), demo),
            "two_reference_tangents_to_demo": mae(at_xyz(start[0] + .5 * (v0 + vh)), demo),
            "model_mid_to_label_mid": mae(translation(mid), m),
            "model_end_to_demo": mae(translation(end), demo),
            "model_second_half_from_label_mid_to_demo": mae(at_xyz(label_mid[..., :3] + .5 * from_label[..., :3]), demo),
        }
        if check_gripper:
            def open_scale(value):
                return np.clip(model.normalizer.unnormalize(value.cpu().numpy())[..., 9], -1., 1.)

            direct_mid = rfmp.training_path_from_state(start, target, half)[0]
            reference = open_scale(direct_mid)
            curved = open_scale(label_mid)
            desired, predicted = open_scale(target), open_scale(end)
            r.update(gripper_label_mid_mae_to_direct=np.abs(curved - reference).mean(1),
                     gripper_label_mid_switch_count=((curved > 0) != (reference > 0)).sum(1),
                     gripper_end_mae=np.abs(predicted - desired).mean(1),
                     gripper_demo_closed_count=(desired < 0).sum(1),
                     gripper_open_against_closed=((predicted > 0) & (desired < 0)).sum(1),
                     gripper_closed_against_open=((predicted < 0) & (desired > 0)).sum(1))
        if check_step_sizes:
            for steps in sampling_steps:
                output = rfmp.integrate(lambda x, t: net(x, t, condition), start, steps, "euler")
                r[f"model_{steps}_steps_to_demo"] = mae(translation(output), demo)
            # On each Hermite segment the translation is cubic. Simpson integration of
            # its derivative is an independent check of the labels' two fixed endpoints.
            intervals = knots.shape[1] - 1
            grid = 2 * intervals
            slopes = torch.stack([displaced_training_path(start, target, t0 + k / grid, knots, active)[2]
                                  for k in range(grid + 1)]).double()
            for steps in dict.fromkeys((2, *sampling_steps)):
                if grid % steps == 0:
                    value = slopes[:grid:grid // steps].mean(0)
                else:
                    left = [displaced_training_path(start, target, t0 + k / steps, knots, active)[2]
                            for k in range(steps)]
                    value = torch.stack(left).double().mean(0)
                r[f"reference_{steps}_steps_to_demo"] = mae(at_xyz(start[0].double() + value), demo)
            integral = (slopes[0] + slopes[-1] + 4 * slopes[1::2].sum(0) + 2 * slopes[2:-1:2].sum(0)) / (3 * grid)
            r["reference_simpson_to_demo"] = mae(at_xyz(start[0].double() + integral), demo)
            if r["reference_simpson_to_demo"].max() > 2e-6:
                raise ValueError("Integrated Hermite label failed to recover the demonstrated translation")
            np.testing.assert_allclose(r["reference_2_steps_to_demo"], r["two_reference_tangents_to_demo"], atol=1e-6)
        straight = ~active.cpu().numpy()
        for k in ("tangent_first_half_to_label_mid", "tangent_second_half_from_label_mid_to_demo", "two_reference_tangents_to_demo"):
            if straight.any() and np.max(r[k][straight]) > 2e-6:
                raise ValueError("A straight reference must close exactly in the translation channels")
        result[name] = r
    return [{arm: {k: float(arr[i]) for k, arr in measures.items()} for arm, measures in result.items()}
            for i in range(len(samples))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_audit", type=Path, help="Use the exact dataset, labels and final weights of the original two-step path audit")
    p.add_argument("--per-group", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoints", nargs=2, type=Path, metavar=("A", "B"),
                   help="Use these final weights on the same dataset and labels as the source audit")
    p.add_argument("--sampling-steps", type=int, nargs="+",
                   help="Euler budgets for both learned and reference velocities, in addition to the two-step comparison")
    p.add_argument("--check-step-sizes", action="store_true",
                   help="Compare left-point integration on the label, Simpson's rule, and learned Euler rollouts")
    p.add_argument("--check-gripper", action="store_true",
                   help="Compare gripper commands on the supervised curves and at the learned two-step endpoints")
    args = p.parse_args()
    if args.sampling_steps and min(args.sampling_steps) < 1:
        p.error("--sampling-steps requires positive integers")
    s = json.loads(args.source_audit.read_text())["settings"]
    torch.set_num_threads(2)
    labels = PathLabels(s["labels"])
    index = WindowSceneIndex(s["dataset"])
    ds = LiberoHistoryDataset(s["dataset"], history_rotation_scale="command_range", noise_draws=labels.draws, path_labels_dir=s["labels"])
    assert len(ds) == len(index) == len(labels)
    checkpoints = args.checkpoints or (s["a"], s["b"])
    models = [load_model(checkpoint, ds, "cuda") for checkpoint in checkpoints]
    selected = select_windows(labels, index, args.per_group, args.seed)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs/two_step.jsonl"
    with output.open("x") as stream:
        for i in range(0, len(selected), 8):
            batch = selected[i:i+8]
            samples = []
            for window, draw, active, _ in batch:
                ds.set_epoch(draw)
                sample = ds[window]
                assert bool(sample["path_active"]) == active
                samples.append(sample)
            measurements = measure(models, samples, args.check_step_sizes or bool(args.sampling_steps),
                                   args.check_gripper, args.sampling_steps or (4, 8, 16))
            for (window, draw, active, file), row in zip(batch, measurements):
                row.update(window=window, draw=draw, active=active, task=Path(file).stem)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    print("Measured", len(selected), "unique windows.")


if __name__ == "__main__":
    main()
