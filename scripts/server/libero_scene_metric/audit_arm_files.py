"""Check arm-only labels against the corresponding original B window/draw pairs."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('original', type=Path)
    parser.add_argument('--sample', type=int, default=0)
    args = parser.parse_args()
    current, original = [json.loads((p / 'manifest.json').read_text()) for p in (args.labels, args.original)]
    settings = current['settings']
    reference_scope = 'arm' if settings.get('metric_form') == 'pullback' else 'full'
    assert settings['scene_dofs'] == 'arm' and original['settings'].get('scene_dofs', 'full') == reference_scope
    assert original['settings'].get('metric_form', 'conformal') == 'conformal'
    assert current['complete'] == (not args.sample) and original['complete']
    assert current['statistics'] == original['statistics'] and current['seeds'] == original['seeds']
    for field in ('dataset', 'geometry', 'assets', 'draws', 'ell', 'beta', 'starts', 'max_iterations',
                  'relative_tolerance', 'stall', 'kappa', 'delta'):
        assert settings[field] == original['settings'][field], field
    stride, remainder = divmod(settings['knots'] - 1, original['settings']['knots'] - 1)
    assert stride >= 1 and remainder == 0, 'The audited knots must include the reference grid'
    index, old_index = [np.load(p / 'index.npy', mmap_mode='r') for p in (args.labels, args.original)]
    assert index.shape == old_index.shape == (current['windows'], current['draws'])
    assert index.dtype == np.int32 and index.min() >= -1 and current['unverified'] == 0
    active = index >= 0
    if args.sample:
        # The selected chunks enumerate all generated windows, including straight ones.
        files = sorted((args.labels / 'chunks').glob('*.npz'))
        selected = []
        for file in files:
            with np.load(file) as chunk:
                selected.extend(chunk['windows'].tolist())
        windows = np.array(selected)
        assert len(np.unique(windows)) == len(windows) == args.sample
        outside = np.ones(len(index), dtype=bool)
        outside[windows] = False
        assert not active[outside].any()
        ref_active = np.zeros(index.shape, dtype=bool)
        ref_active[windows] = old_index[windows] >= 0
    else:
        ref_active = old_index >= 0
    # A finer straight-path grid can reveal additional active pairs between old nodes.
    assert not (ref_active & ~active).any()
    new_pairs = int((active & ~ref_active).sum())
    if stride == 1:
        assert new_pairs == 0
    rows = index[active]
    assert len(rows) == current['rows'] == current['affected']
    assert (args.sample or len(index)) * index.shape[1] == current['pairs']
    np.testing.assert_array_equal(np.sort(rows), np.arange(len(rows), dtype=rows.dtype))
    points, old = [np.load(p / 'points.npy', mmap_mode='r') for p in (args.labels, args.original)]
    assert points.shape == (len(rows), settings['knots'], 8, 7) and points.dtype == np.float32
    for first in range(0, len(points), 4096):
        batch = points[first:first + 4096]
        assert np.isfinite(batch).all() and not np.any(batch[..., 6])
    energy = current['energy_ratio']
    assert energy['n'] == len(rows) and energy['minimum'] >= 0 and energy['maximum'] <= 1.00001
    pairs = np.flatnonzero(ref_active)
    subset = np.random.default_rng(1202).choice(pairs, min(len(pairs), 256), replace=False)
    delta = np.abs(points[index.flat[subset], stride:-stride:stride, :, :6] - old[old_index.flat[subset], 1:-1, :, :6])
    changed = int((delta.max(axis=(1, 2, 3)) > 1e-5).sum())
    assert changed > 0, 'Sampled arm paths all coincide with the reference labels'
    result = dict(pairs=current['pairs'], active=len(rows), finite_knots=True, gripper_knots_zero=True,
                  reference_active_pairs=len(pairs), additional_active_pairs=new_pairs, missing_active_pairs=0,
                  matching_active_pairs=(new_pairs == 0), unique_rows=True, arm_pairs_compared=len(subset),
                  arm_pairs_changed_at_1e_5=changed, max_arm_coordinate_difference=float(delta.max()),
                  max_optimized_to_straight_energy=energy['maximum'])
    path = Path(os.environ['AG_RUN_DIR']) / 'outputs/file_audit.json'
    with path.open('x') as output:
        json.dump(result, output, indent=2)
    print(result, flush=True)


if __name__ == '__main__':
    main()
