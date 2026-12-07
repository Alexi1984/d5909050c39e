"""Check an A2A Euler endpoint through the deployed engine and LIBERO action adapter."""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d
from openwam.deploy.server import build_server_from_config
from scripts.server.libero_data.format import encode_state, write_json
from scripts.server.libero_eval.deploy_config import deploy_config


def controls(block):
    return np.stack([native_eef10_to_libero7d(action) for action in block])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weight", type=Path)
    parser.add_argument("demo_hdf5", type=Path)
    parser.add_argument("--steps", type=int, default=2, help="Expected number of Euler updates in the loaded policy")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    cfg = deploy_config()
    cfg.inference.denoise_mode = "sync"
    cfg.optimization.decode_video = False
    server = build_server_from_config(cfg, str(args.weight.parent), device="cuda:0", ckpt_name=args.weight.name)
    model = server.engine.architecture
    assert (model.variant, model.flow_geometry, model.solver, model.num_sampling_steps, model.use_ema) == (
        "a2a_dit", "so3", "euler", args.steps, True)

    with h5py.File(args.demo_hdf5, "r") as source:
        obs = source["data/demo_0/obs"]
        states = encode_state(obs["ee_pos"][:8], obs["ee_ori"][:8], obs["gripper_states"][:8])
        history = [dict(image=Image.fromarray(frame[::-1, ::-1]), state=state)
                   for frame, state in zip(obs["agentview_rgb"][:8], states)]
    prompt = args.demo_hdf5.stem.removesuffix("_demo").replace("_", " ")
    inputs = model.build_deploy_inputs(history, [], prompt)
    seed = 42
    torch.manual_seed(seed)
    endpoint, trajectory = model.infer_actions(**inputs, return_trajectory=True)
    assert len(trajectory) == args.steps + 1 and torch.equal(endpoint, trajectory[-1])
    final = model.normalizer.unnormalize(endpoint[0].float().cpu().numpy())
    final_controls = controls(final)
    assert final_controls.shape == (8, 7) and np.isfinite(final_controls).all()

    calls = []
    hook = model.ema_net.register_forward_pre_hook(lambda module, args: calls.append(args[1].item()))
    checks = []
    try:
        for schedule_steps in (10, 2):
            server.engine.cfg.inference.denoise_steps = schedule_steps
            calls.clear()
            torch.manual_seed(seed)
            actual = server.engine.generate(dict(observation_history=history, action_history=[], prompt=prompt))["actions"]
            np.testing.assert_allclose(calls, np.arange(args.steps) / args.steps, rtol=0, atol=1e-7)
            np.testing.assert_array_equal(actual, final)
            np.testing.assert_array_equal(controls(actual), final_controls)
            checks.append(dict(denoise_steps=schedule_steps, ema_times=list(calls), max_abs_endpoint_error=0.0))
    finally:
        hook.remove()
    result = dict(checkpoint=str(args.weight), source=str(args.demo_hdf5), demonstration="demo_0", history_frames=list(range(8)),
                  noise_seed=seed, solver=model.solver, sampling_steps=args.steps,
                  control_shape=list(final_controls.shape), checks=checks)
    if args.steps % 2 == 0:
        midpoint = model.normalizer.unnormalize(trajectory[args.steps // 2][0].float().cpu().numpy())
        difference = float(np.max(np.abs(controls(midpoint) - final_controls)))
        assert difference > 0
        result["max_abs_midpoint_difference"] = difference
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/endpoint.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
