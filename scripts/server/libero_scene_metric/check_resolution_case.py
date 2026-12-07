"""Audit a previously compared window using numerical derivatives and an independent energy implementation."""
import bootstrap
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import make_labels
from common import OUT, write_json
from openwam.model.action_flow import rfmp
from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.labels import decode_points
from f7vt25v5.libero_scene_metric.manifold import Product
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping
from f7vt25v5.libero_scene_metric.paths import DiscretePath, NetworkPath, arc_velocity
from verify_pullback import check_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison', type=Path)
    p.add_argument('coarse', type=Path)
    p.add_argument('fine', type=Path)
    p.add_argument('window', type=int)
    args = p.parse_args()
    comparison = json.loads((args.comparison/'comparison.json').read_text())
    times = torch.tensor(comparison['flow_times'], dtype=torch.double)
    ids = torch.zeros(len(times), dtype=torch.long)
    expected = [r for line in (args.comparison/'pairs.jsonl').read_text().splitlines()
                if (r := json.loads(line))['window'] == args.window]
    settings = json.loads((args.coarse/'settings.json').read_text())
    assert len(expected) == settings['draws']
    make_labels.setup(argparse.Namespace(**settings))
    cfg = make_labels.STATE
    rows, geo, mapping, a0, _, pos, rot = make_labels.prepare([args.window])
    torch_mapping = HistoryMapping.from_scale(cfg['scale'], pos, rot)
    target = cfg['inputs'].ds._getitem_impl(args.window)['action'][7:15][None]
    derivatives = {}
    findings = []
    for knots, directory in ((33, args.coarse), (65, args.fine)):
        # The audited singleton was solved separately from the random sample.
        with np.load(directory/'chunks'/f'{args.window:07d}-{args.window+1:07d}.npz') as z:
            np.testing.assert_array_equal(z['windows'], [args.window])
            slots = z['slot'][0]
            points = z['points']
        for row in expected:
            d = row['draw']
            assert slots[d] >= 0
            values = decode_points(torch.from_numpy(points[slots[d]])[None])
            curve = DiscretePath(values, arc_velocity(values)[0])
            energies = {}
            for count in (129, 257):
                t = torch.linspace(0, 1, count, dtype=torch.double)
                path, _ = curve.sample(torch.zeros(count, dtype=torch.long), t)
                energies[count] = native.energy(cfg['solver'], geo, 0, mapping, cfg['options'], path.numpy())[0] / Product.divisor(path)
                if count == 129:
                    np.testing.assert_allclose(energies[count], row[f'e{knots}'], atol=1e-10, rtol=1e-10)
                    energy_error = check_path(rows, torch_mapping, cfg['options'], path.numpy(), energies[count])
            state = rfmp.unpack_state(torch.from_numpy(a0[0, d:d+1]), target.dtype)
            network = NetworkPath(curve, state, target, torch.tensor([False]))
            eps = 1e-6
            lo, _ = network.sample_state(ids, times-eps)
            hi, _ = network.sample_state(ids, times+eps)
            derivatives[knots, d] = (Product.log(lo, hi)/(2*eps))[..., :6]
            findings.append(dict(knots=knots, draw=d, energy129=energies[129], energy257=energies[257],
                                 native_torch_absolute_error129=energy_error))
    ratios = {}
    for row in expected:
        d = row['draw']
        v33, v65 = derivatives[33, d], derivatives[65, d]
        measured = float((v33-v65).norm()/v65.norm())
        reported = float(np.sqrt(row['diff2']/row['fine2']))
        np.testing.assert_allclose(measured, reported, rtol=1e-4, atol=1e-5)
        ratios[d] = dict(finite_difference=measured, production=reported)
    write_json(OUT/'grid_check.json', dict(window=args.window, results=findings, relative_velocity=ratios))
    print('CASE_CHECK_OK', len(ratios), 'draws', flush=True)


if __name__ == '__main__':
    main()
