"""Replay saved sample knots through the training path using the same real starts and targets as A."""
import argparse
import json
from pathlib import Path

import bootstrap
import numpy as np
import torch

from common import OUT, write_json
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.model.action_flow import rfmp
from f7vt25v5.libero_scene_metric.labels import decode_points
from f7vt25v5.libero_scene_metric.paths import displaced_training_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sample', type=Path)
    p.add_argument('original', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    meta = json.loads((args.sample / 'manifest.json').read_text())
    settings = meta['settings']
    assert settings['scene_dofs'] == 'arm' and settings['sample'] > 0
    draws = meta['draws']
    ds = LiberoHistoryDataset(settings['dataset'], history_rotation_scale='command_range', noise_draws=draws)
    full_index = np.load(args.original / 'index.npy', mmap_mode='r')
    full_points = np.load(args.original / 'points.npy', mmap_mode='r')
    times = (0., .25, .5, .75, 1.)
    total = affected = old_midpoint_flips = old_midpoint_flipped_windows = 0
    for path in sorted((args.sample / 'chunks').glob('*.npz')):
        with np.load(path) as chunk:
            window, = chunk['windows']
            slots, = chunk['slot']
            indices = np.flatnonzero(slots >= 0)
            total += draws
            if not len(indices):
                continue
            affected += len(indices)
            bare = ds[int(window)]
            history = bare['history_measured_delta']
            starts = torch.stack([ds._labels(int(window), int(d), history)['start_state'] for d in indices])
            state = rfmp.unpack_state(starts, torch.float32)
            target = bare['action'][7:15][None].expand(len(starts), -1, -1)
            active = torch.ones(len(starts), dtype=torch.bool)
            arm = decode_points(torch.from_numpy(chunk['points'][slots[indices]]))
            old_slots = full_index[window, indices]
            assert (old_slots >= 0).all()
            old = decode_points(torch.from_numpy(full_points[old_slots]))
            for progress in times:
                t = torch.full((len(starts),), progress)
                reference = rfmp.training_path_from_state(state, target, t)
                result = displaced_training_path(state, target, t, arm, active)
                assert torch.equal(reference[0][..., 9], result[0][..., 9]) and torch.equal(reference[4], result[4])
                if progress == .5:
                    previous = displaced_training_path(state, target, t, old, active)
                    flips = (previous[0][..., 9] > 0) != (reference[0][..., 9] > 0)
                    old_midpoint_flips += flips.sum().item()
                    old_midpoint_flipped_windows += flips.any(-1).sum().item()
    assert total == meta['pairs'] and affected == meta['affected']
    result = dict(pairs=total, active=affected, times=times, gripper_position_velocity_values_checked=2*affected*8*len(times),
                  all_match_A=True, original_B_midpoint_different_sign_commands=old_midpoint_flips,
                  original_B_pairs_with_midpoint_sign_change=old_midpoint_flipped_windows)
    write_json(OUT / 'sample_gripper.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
