"""Compare the stored physical paths and the two deployed velocity fields on identical active training windows."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.labels import PathLabels, decode_points
from f7vt25v5.libero_scene_metric.manifold import Product, interpolate, to_eef10
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping
from f7vt25v5.libero_scene_metric.penalty import displaced_future
from f7vt25v5.libero_scene_metric.paths import displaced_training_path
from f7vt25v5.libero_scene_metric.store import GeometryStore
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.deploy.model_loader import load_from_checkpoint_dir
from openwam.model.action_flow import rfmp
from scripts.server.libero_data.window_scene import WindowSceneIndex

COMMAND_NAMES = ('line_mid', 'label_mid', 'a_mid', 'a_end', 'b_mid', 'b_end', 'demonstration')


def load_model(checkpoint, dataset, device, steps=2):
    directory = Path(checkpoint)
    if directory.name != 'checkpoint_step_104380.safetensors' or not directory.is_file():
        raise ValueError(f'Expected a final checkpoint, got {directory}')
    _, model = load_from_checkpoint_dir(str(directory.parent), ckpt_name=directory.name, device=device)
    model.configure_training_dataset(dataset)
    model.eval()
    if (model.flow_geometry, model.solver, model.num_sampling_steps) != ('so3', 'euler', steps):
        raise ValueError(f'Expected the {steps}-step RFMP policy')
    return model


def policy_states(model, inputs, start, steps=2):
    net = model.ema_net if model.use_ema else model.policy_net
    condition = net.encode_condition(inputs['obs_images'], inputs['obs_state'], inputs['text_emb'])
    trajectory = []
    rfmp.integrate(lambda x, t: net(x, t, condition), start, steps, 'euler', callback=trajectory.append)
    return trajectory[steps // 2], trajectory[-1]


def geometry_record(distances, ell):
    # The cutoff censors clearances above ell. It leaves both measured events and the soft cost unchanged.
    gap = np.minimum(distances.min(axis=(-2, -1)), ell)
    barrier = np.square(np.maximum(0., 1. - distances / ell)).sum(axis=(-2, -1))
    return dict(mid_penetration=bool(gap[len(gap) // 2] < -.002),
                any_inner_penetration=bool(np.any(gap[1:-1] < -.002)),
                mid_gap_mm=float(1000 * gap[len(gap) // 2]), mid_cost=float(barrier[len(gap) // 2]),
                inner_penetrating_blocks=int((gap[1:-1] < -.002).sum()))


@torch.inference_mode()
def measure(samples, ids, models, dataset, store, solver, options, export_commands, steps=2):
    inputs = models[0].prepare_inputs(samples)
    target = inputs['actions'][:, models[0].n_obs_steps - 1:models[0].n_obs_steps - 1 + models[0].n_action_steps]
    start = rfmp.unpack_state(inputs['start_state'], target.dtype)
    knots = decode_points(inputs['path_points'])
    half = target.new_full((len(samples),), .5)
    straight_x = rfmp.training_path_from_state(start, target, half)[0]
    curved_x = displaced_training_path(start, target, half, knots, inputs['path_active'])[0]
    predictions = [policy_states(model, inputs, start, steps) for model in models]
    commands = []
    if export_commands:
        from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d

        blocks = [straight_x, curved_x, *predictions[0], *predictions[1], target]
        for block, model in zip(blocks, (models[0], models[1], models[0], models[0], models[1], models[1], models[0])):
            physical = model.normalizer.unnormalize(block.float().cpu().numpy())
            commands.append([[native_eef10_to_libero7d(step) for step in window] for window in physical])
    # Invert the training displacement at the same flow time. Both predictions are measured under the same
    # identification, which uses the recorded future and therefore is an offline diagnostic.
    t = torch.linspace(0, 1, knots.shape[1], device=knots.device, dtype=knots.dtype)
    line = interpolate(Product(), knots[:, :1], knots[:, -1:], t[None, :, None, None])
    k = knots.shape[1] // 2
    assert len(t) % 2 == 1 and t[k] == .5
    mid_z, end_z = to_eef10(line[:, k]), to_eef10(knots[:, -1])
    if not torch.allclose(displaced_future(mid_z, straight_x, curved_x), knots[:, k], atol=3e-6, rtol=1e-6):
        raise ValueError('Recovered label midpoint differs from the stored physical midpoint')
    predicted_z = [v for mid, end in predictions for v in (displaced_future(mid_z, straight_x, mid),
                                                             displaced_future(end_z, target, end))]
    states = torch.cat([line, knots, torch.stack(predicted_z, dim=1)], dim=1).cpu().numpy()
    rows, p, r = store.rows(inputs['endpoint_frame'].cpu().numpy())
    mapping = native.mapping_of(HistoryMapping.from_stats(p, r, dataset._measured_delta_stats, dataset._command_rotvec_stats))
    geo = native.RowGeometry(rows)
    records = []
    n = knots.shape[1]
    for i, (window, draw) in enumerate(ids):
        d = native.distances(solver, geo, i, mapping, options, states[i], options.ell)
        if np.isnan(d).any():
            raise ValueError('Invalid geometry distances')
        if not np.allclose(d[[0, n - 1]], d[[n, 2 * n - 1]], atol=1e-7):
            raise ValueError('The two label paths have different endpoint distances')
        record = dict(window=window, draw=draw, endpoints_both_clear=bool(np.all(d[[0, n-1]] >= -.002)),
                      demo_end_penetration=bool(d[2*n - 1].min() < -.002),
                      line=geometry_record(d[:n], options.ell), label=geometry_record(d[n:2*n], options.ell))
        for name, ds in zip(('a_mid', 'a_end', 'b_mid', 'b_end'), d[2*n:]):
            record[name] = dict(penetration=bool(ds.min() < -.002),
                                cost=float(np.square(np.maximum(0., 1. - ds / options.ell)).sum()))
        records.append(record)
    return records, np.swapaxes(commands, 0, 1) if export_commands else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('dataset', 'targets', 'labels', 'geometry', 'assets', 'a', 'b'):
        parser.add_argument('--' + field, required=True)
    parser.add_argument('--windows', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--sampling-steps', type=int, default=2, help='Even checkpoint Euler budget for observing s=1/2 and s=1')
    parser.add_argument('--export-commands', action='store_true', help='Save the eight simulator commands for paired replay')
    args = parser.parse_args()
    if args.sampling_steps < 2 or args.sampling_steps % 2:
        parser.error('The Euler grid must contain the midpoint')
    output = Path(os.environ['AG_RUN_DIR']) / 'outputs'
    torch.set_num_threads(2)
    paths = PathLabels(args.labels)
    ds = LiberoHistoryDataset(args.dataset, history_rotation_scale='command_range', noise_draws=paths.draws,
                              path_labels_dir=args.labels, scene_targets_dir=args.targets)
    index = WindowSceneIndex(args.dataset)
    if len(index) != len(ds):
        raise ValueError('Training and scene window indices differ')
    models = [load_model(checkpoint, ds, args.device, args.sampling_steps) for checkpoint in (args.a, args.b)]
    store = GeometryStore(args.geometry, args.assets, 'cpu', torch.float32)
    solver = native.Solver(native.build(output), store.atlas)
    settings = paths.manifest['settings']
    options = native.Options(ell=settings['ell'], beta=settings['beta'])
    active = np.flatnonzero(paths.index.ravel() >= 0)
    rng = np.random.default_rng(args.seed)
    records, ids, samples, seen = [], [], [], set()
    command_batches = []
    skipped_padded = 0
    for flat in rng.permutation(active):
        window, draw = divmod(int(flat), paths.draws)
        if window in seen:
            continue
        # The production action mask can include repeated edge commands. Replay requires eight recorded successors.
        episode, t = index.locate(window)
        if t + models[0].n_action_steps >= episode['length']:
            skipped_padded += 1
            continue
        ds.set_epoch(draw)
        sample = ds._getitem_impl(window)
        first = models[0].n_obs_steps - 1
        if not sample['action_mask'][first:first + models[0].n_action_steps].all():
            skipped_padded += 1
            continue
        assert sample['path_active']
        seen.add(window)
        samples.append(sample)
        ids.append((window, draw))
        if len(samples) == 8 or len(seen) == args.windows:
            batch, commands = measure(samples, ids, models, ds, store, solver, options, args.export_commands, args.sampling_steps)
            records.extend(batch)
            if commands is not None:
                command_batches.append(commands)
            ids, samples = [], []
        if len(records) == args.windows:
            break
    if len(records) != args.windows:
        raise ValueError('Insufficient complete active windows')
    result = dict(settings=vars(args), ell=options.ell, knots=paths.knots, threshold_m=-.002,
                  skipped_padded=skipped_padded, records=records)
    with (output / 'path_audit.json').open('x') as stream:
        json.dump(result, stream, allow_nan=False)
    if command_batches:
        with (output / 'commands.npz').open('xb') as stream:
            np.savez(stream, names=COMMAND_NAMES, windows=[r['window'] for r in records],
                     draws=[r['draw'] for r in records], commands=np.concatenate(command_batches))
    print('Audited', len(records), 'active windows. Results in path_audit.json')


if __name__ == '__main__':
    main()
