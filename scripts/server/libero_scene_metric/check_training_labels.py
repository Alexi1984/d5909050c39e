"""The training dataset and the label files agree, and the training path equals an independent reconstruction. CPU, openwam environment.

For random windows and epochs, with the dataset built exactly as arm B builds it:
  1. start_state is bitwise the start used by the label generator;
  2. the endpoints of the labelled coordinates agree with start_state and the recorded future motion;
  3. the displaced training path at random t equals NetworkPath on the decoded knots, and its velocity equals central differences
     of NetworkPath.sample_state;
  4. the straight window's path is RFMP's own;
  5. the label really is a lower-energy path than the straight one under the exported geometry (torch, independent of native code).
"""
import bootstrap
import argparse

import numpy as np
import torch

from common import OUT, write_json
from summaries import summary
from window_inputs import Inputs
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.model.action_flow import rfmp
from f7vt25v5.libero_scene_metric.fast import FastMetric, FlatScene, candidates, quadrature_points, straight_path, unique_poses
from f7vt25v5.libero_scene_metric.labels import decode_points, label_seed
from f7vt25v5.libero_scene_metric.manifold import Product, from_eef10, pack
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping, sample_history_state
from f7vt25v5.libero_scene_metric.paths import DiscretePath, NetworkPath, arc_velocity, displaced_training_path
from f7vt25v5.libero_scene_metric.store import GeometryStore


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--geometry', required=True)
    p.add_argument('--assets', required=True)
    p.add_argument('--windows', type=int, default=200)
    p.add_argument('--energy-windows', type=int, default=40)
    p.add_argument('--ell', type=float)
    p.add_argument('--beta', type=float)
    args = p.parse_args()
    torch.set_num_threads(4)
    inputs = Inputs(args.dataset)
    plain = LiberoHistoryDataset(args.dataset, history_rotation_scale='command_range')
    ds = LiberoHistoryDataset(args.dataset, history_rotation_scale='command_range', noise_draws=10, path_labels_dir=args.labels)
    settings = ds._labels.paths.manifest['settings']
    scope = settings.get('scene_dofs', 'full')
    form = settings.get('metric_form', 'conformal')
    for name in ('ell', 'beta'):
        if getattr(args, name) is not None and getattr(args, name) != settings[name]:
            raise ValueError(f'{name} differs from the label manifest')
        setattr(args, name, settings[name])
    coordinates = slice(0, 12) if scope == 'arm' else slice(None)
    if len(ds) != len(inputs) or len(plain) != len(ds):
        raise ValueError('window counts differ')
    rng = np.random.default_rng(31)
    windows = rng.choice(len(ds), args.windows, replace=False)
    command = inputs.scale.raw['command_rotvec']
    start_error, end_error, straight_error, path_error, velocity_error, counts = [], [], [], [], [], [0, 0]
    for w in windows:
        epoch = int(rng.integers(0, 12))
        ds.set_epoch(epoch)
        sample = ds[int(w)]
        bare = plain[int(w)]
        for key in bare:                                                                    # the options only add fields
            if torch.is_tensor(bare[key]) and not torch.equal(bare[key], sample[key]):
                raise AssertionError(f'{key} changed at window {w}')
        history = sample['history_measured_delta']
        state = sample_history_state(history[None], command, label_seed(int(w), epoch % 10))
        generated = pack(*(v.double() for v in state))[0]
        if not torch.equal(generated, sample['start_state']):
            raise AssertionError('start_state differs from the label generator')
        counts[int(sample['path_active'])] += 1
        target = sample['action'][7:15][None]
        state1 = rfmp.unpack_state(sample['start_state'][None], torch.float32)
        t = torch.tensor([float(rng.uniform(.05, .95))])
        xt, rt, up, xi, ug = displaced_training_path(state1, target, t, decode_points(sample['path_points'][None]), sample['path_active'][None])
        reference = rfmp.training_path_from_state(state1, target, t)
        if scope == 'arm' and not (torch.equal(xt[..., 9], reference[0][..., 9]) and torch.equal(ug, reference[4])):
            raise AssertionError(f'Gripper position or velocity differs from A at window {w}')
        if not bool(sample['path_active']):
            straight_error.append(max(float((a - b).abs().max()) for a, b in zip((xt, rt, up, xi, ug), reference)))
            continue
        knots = decode_points(sample['path_points'])
        if scope == 'arm' and torch.count_nonzero(knots[..., 12]).item():
            raise AssertionError(f'Nonzero gripper displacement at window {w}')
        start_error.append(float((knots[0] - sample['start_state'])[..., coordinates].abs().max()))
        z1 = from_eef10(torch.from_numpy(inputs.future(int(w))))
        end_error.append(float((knots[-1] - z1)[..., coordinates].abs().max()))
        zpath = DiscretePath(knots[None], arc_velocity(knots[None])[0])
        network = NetworkPath(zpath, state1, target, torch.zeros(1, dtype=torch.bool))
        x, v = network.sample(torch.zeros(1, dtype=torch.long), t)
        path_error.append(float((x - xt).abs().max()))
        eps = 1e-5
        lo, _ = network.sample_state(torch.zeros(1, dtype=torch.long), t.double() - eps)
        hi, _ = network.sample_state(torch.zeros(1, dtype=torch.long), t.double() + eps)
        finite = Product.log(lo, hi) / (2 * eps)
        velocity_error.append(float((finite - torch.cat((up.double(), xi, ug.double()), -1)).abs().max()))
    store = GeometryStore(args.geometry, args.assets, 'cpu', torch.float32)
    ratios, checked = [], 0
    for w in windows:
        if checked >= args.energy_windows:
            break
        ds.set_epoch(0)
        sample = ds[int(w)]
        if not bool(sample['path_active']):
            continue
        checked += 1
        rows, position, rotation = store.rows(np.array([inputs.frame(int(w))]))
        mapping = HistoryMapping.from_scale(inputs.scale, position, rotation)
        points = decode_points(sample['path_points'])[None]
        line = straight_path(points[:, 0], points[:, -1], points.shape[1])
        found = None
        for path in (line, points):
            pos, rot = unique_poses(mapping, quadrature_points(path))
            triple = candidates(rows, pos, rot, args.ell + .05)
            found = triple if found is None else tuple(torch.cat((a, b)) for a, b in zip(found, triple))
        keys = torch.stack(found[:4], 1)
        unique = torch.unique(keys, dim=0)
        metric = FastMetric(mapping, FlatScene.build(rows, *unique.unbind(1)), args.ell, args.beta, form)
        constant = 0.
        if scope == 'arm':
            end = from_eef10(torch.from_numpy(inputs.future(int(w))))
            constant = (end[..., 12] - sample['start_state'][..., 12]).square().mean() / 14
        ratios.append(float((metric.energy(points)[0][0] + constant) / (metric.energy(line)[0][0] + constant)))
    if scope == 'arm':
        for values, limit in ((start_error, 1e-6), (end_error, 1e-6), (straight_error, 0.), (path_error, 1e-6), (velocity_error, 1e-5)):
            if not values or not np.isfinite(values).all() or max(values) > limit:
                raise AssertionError(f'Invalid training reconstruction, maximum {max(values, default=None)}, limit {limit}')
        if checked != args.energy_windows or not np.isfinite(ratios).all():
            raise AssertionError('Independent energy checks incomplete or nonfinite')
    result = dict(args=vars(args), scene_dofs=scope, metric_form=form, windows=len(windows), straight=counts[0], active=counts[1],
                  gripper_equal_to_A_windows=len(windows) if scope == 'arm' else None, start_error=summary(np.array(start_error)),
                  end_error=summary(np.array(end_error)), straight_error=summary(np.array(straight_error)),
                  path_error=summary(np.array(path_error)), velocity_error=summary(np.array(velocity_error)), energy_ratio=summary(np.array(ratios)))
    write_json(OUT / 'check_training_labels.json', result)
    for key, value in result.items():
        print(key, value, flush=True)


if __name__ == '__main__':
    main()
