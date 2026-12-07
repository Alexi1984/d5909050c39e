"""lambda0 of arm C: mean flow loss / mean endpoint penalty of a trained arm A on random training windows (no gradients).

Same definition as the toy (t2b_training.calibrate). The network predicts the endpoint with the two-step Euler integration used for
its consistency loss, from the deterministic starts of the dataset. Output: calibration.json with lambda0 and the 0.3 factor.
"""
import argparse

import numpy as np
import torch

from common import OUT, write_json
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.model.action_flow import rfmp
from openwam.deploy.model_loader import load_from_checkpoint_dir
from f7vt25v5.libero_scene_metric.penalty import EndpointPenalty


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='training run output directory with checkpoint_step_*.safetensors')
    p.add_argument('--dataset', required=True)
    p.add_argument('--targets', required=True)
    p.add_argument('--geometry', required=True)
    p.add_argument('--assets', required=True)
    p.add_argument('--ell', type=float, default=.02)
    p.add_argument('--batches', type=int, default=32)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', default='cuda')
    p.add_argument('--factor', type=float, default=.3)
    args = p.parse_args()
    ds = LiberoHistoryDataset(args.dataset, history_rotation_scale='command_range', noise_draws=10, scene_targets_dir=args.targets)
    _, model = load_from_checkpoint_dir(args.checkpoint, device=args.device)
    model.configure_training_dataset(ds)
    penalty = EndpointPenalty(args.geometry, args.assets, ds._measured_delta_stats, ds._command_rotvec_stats, args.ell, args.device)
    rng = np.random.default_rng(91)
    time_generator = torch.Generator(device=args.device).manual_seed(91)
    rows = []
    model.eval()
    with torch.no_grad():
        for batch in range(args.batches):
            ds.set_epoch(int(rng.integers(0, 10)))
            windows = rng.choice(len(ds), args.batch_size, replace=False)
            samples = [ds[int(w)] for w in windows]
            inputs = model.prepare_inputs(samples)
            actions = inputs['actions'][:, model.n_obs_steps - 1:model.n_obs_steps - 1 + model.n_action_steps]
            mask = inputs['action_mask'][:, model.n_obs_steps - 1:model.n_obs_steps - 1 + model.n_action_steps]
            condition = model.policy_net.encode_condition(inputs['obs_images'], inputs['obs_state'], inputs['text_emb'])
            state = rfmp.unpack_state(inputs['start_state'], actions.dtype)
            t = torch.rand(len(actions), device=actions.device, dtype=actions.dtype, generator=time_generator)
            xt, rt, up, xi, ug = rfmp.training_path_from_state(state, actions, t)
            flow = rfmp.flow_loss(model(xt.to(model.dtype), t, condition), rt, up, xi, ug, mask)
            pred = rfmp.integrate(lambda x, time: model(x, time, condition), state, model.consistency_train_steps, 'euler')
            j = penalty(inputs['endpoint_frame'], inputs['endpoint_z1'], actions, pred)
            rows.append((float(flow), float(j.mean()), float((j > 0).double().mean())))
    flow, mean_j, touched = np.mean(rows, axis=0)
    if not np.isfinite(rows).all() or mean_j <= 0 or flow <= 0:
        raise ValueError('Calibration requires finite losses, positive flow loss and positive mean penalty')
    result = dict(args=vars(args), mean_flow_loss=float(flow), mean_penalty=float(mean_j), fraction_with_penalty=float(touched),
                  lambda0=float(flow / mean_j), lambda_c=float(args.factor * flow / mean_j), batches=rows)
    write_json(OUT / 'calibration.json', result)
    print(result['lambda0'], result['lambda_c'], result['fraction_with_penalty'], flush=True)


if __name__ == '__main__':
    main()
