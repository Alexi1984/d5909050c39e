"""Re-solve production arm-only conformal pairs and score raw and exported curves on a common fine grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import bootstrap
import numpy as np
import torch

import make_labels
from common import OUT, write_json
from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.labels import PathLabels, decode_points, encode_points
from f7vt25v5.libero_scene_metric.manifold import Product, interpolate
from f7vt25v5.libero_scene_metric.paths import DiscretePath, arc_velocity, reparameterize
from verify_pullback import refined_path


def arm_score(cfg, geometry, mapping, path, grid):
    """Query distances directly and integrate arm speed with Simpson weights on each interval."""
    positions = torch.from_numpy(path)
    mid = interpolate(Product, positions[:-1], positions[1:], .5)
    all_points = torch.cat((positions, mid)).numpy()
    opt = cfg['options']
    distance = native.distances(cfg['solver'], geometry, 0, mapping, opt, all_points, opt.ell)
    if np.isnan(distance).any():
        raise ValueError('Invalid distance')
    cost = np.square(np.maximum(0., 1. - distance / opt.ell)).sum(axis=(1, 2))
    weight = 1 + opt.beta * cost
    n = len(path) - 1
    speed2 = Product.norm2(Product.log(positions[:-1], positions[1:])).numpy()
    simpson = lambda w: (w[:n] + 4 * w[n+1:] + w[1:n+1]) / 6
    return dict(energy=float(.5 * n * np.dot(speed2, simpson(weight))),
                length=float(np.dot(np.sqrt(speed2), simpson(np.sqrt(weight)))),
                active=bool(cost.max() > 0), intervals=n, grid=grid)


def audit(pair):
    w, d = pair
    cfg = make_labels.STATE
    labels = cfg['labels']
    intervals = cfg['score_intervals']
    _, geo, mapping, starts, ends, _, _ = make_labels.prepare([w])
    a, b = starts[0, d:d+1].copy(), ends.copy()
    a[..., 12] = b[..., 12] = 0
    line = interpolate(Product, torch.from_numpy(a[0]), torch.from_numpy(b[0]),
                       torch.linspace(0, 1, intervals + 1, dtype=torch.double)[:, None, None]).numpy()
    record = dict(window=w, draw=d, straight=arm_score(cfg, geo, mapping, line, 'piecewise'))
    stored = labels.get(w, d)
    record['active'] = stored is not None
    if stored is None:
        return record
    velocities = []
    for k in (17, 33):
        opt = cfg['options'] if k == 17 else cfg['fine']
        raw, info = native.solve_arm(cfg['solver'], geo, 0, mapping, opt, a, b)
        assert info['affected'][0] and not info['unverified'][0]
        coarse = arm_score(cfg, geo, mapping, raw[0], 'piecewise')
        np.testing.assert_allclose(coarse['energy'], info['energy'][0], rtol=2e-7, atol=2e-10)
        raw_fine = refined_path(raw[0], intervals // (k - 1))
        result = dict(raw=arm_score(cfg, geo, mapping, raw_fine, 'piecewise'),
                      coarse=coarse, status=int(info['status'][0]))
        knots = reparameterize(torch.from_numpy(raw), Product)[0]
        encoded = encode_points(knots).float()[0]
        if k == 17:
            result['as_33_nodes'] = arm_score(cfg, geo, mapping, refined_path(raw[0], 2), 'piecewise')
            result['stored_max_abs'] = float((encoded - stored).abs().max())
            encoded = stored
        points = decode_points(encoded[None])
        np.testing.assert_allclose(points[0, [0,-1]], np.stack((a[0], b[0])), atol=1e-6, rtol=0)
        assert not points[..., 12].count_nonzero()
        curve = DiscretePath(points, arc_velocity(points)[0])
        grid = torch.linspace(0, 1, intervals + 1, dtype=torch.double)
        states, _ = curve.sample(torch.zeros_like(grid, dtype=torch.long), grid)
        result['label'] = arm_score(cfg, geo, mapping, states.numpy(), 'Hermite')
        # Mid-cell samples avoid giving special weight to shared knots or endpoints.
        times = (torch.arange(64, dtype=torch.double) + .5) / 64
        velocities.append(curve.sample(torch.zeros_like(times, dtype=torch.long), times)[1][..., :6])
        record[str(k)] = result
    diff = (velocities[0] - velocities[1]).square().sum()
    record.update(velocity_diff2=float(diff), velocity_fine2=float(velocities[1].square().sum()))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels', type=Path)
    p.add_argument('--pairs-per-group', type=int, default=96)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--difficult-per-status', type=int, help='Instead sample each production stop code 2 and 3')
    selection.add_argument('--case', nargs=2, type=int, action='append', metavar=('WINDOW','DRAW'),
                           help='Recheck this exact pair; repeat to check additional pairs')
    p.add_argument('--score-intervals', type=int, default=128, help='Common scoring grid, a positive multiple of 32')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    labels = PathLabels(args.labels)
    settings = dict(json.loads((args.labels/'settings.json').read_text()))
    settings.setdefault('metric_form', 'conformal')
    assert (settings['metric_form'], settings['scene_dofs'], settings['knots']) == ('conformal', 'arm', 17)
    make_labels.setup(argparse.Namespace(**settings))
    fine = make_labels.solver_options(argparse.Namespace(**dict(settings, knots=33)))
    if args.score_intervals < 32 or args.score_intervals % 32:
        p.error('--score-intervals must be a positive multiple of 32')
    make_labels.STATE.update(labels=labels, fine=fine, score_intervals=args.score_intervals)
    seed = 42
    rng = np.random.default_rng(seed)
    jobs, strata, stop_codes = [], {}, {}
    if args.case:
        jobs = [tuple(x) for x in args.case]
        if len(set(jobs)) != len(jobs) or any(not (0 <= w < labels.windows and 0 <= d < labels.draws) for w, d in jobs):
            p.error('Invalid or duplicate case')
    elif args.difficult_per_status is None:
        for mask in (labels.index >= 0, labels.index < 0):
            for i in rng.choice(np.flatnonzero(mask), args.pairs_per_group, replace=False):
                jobs.append(divmod(int(i), labels.draws))
    else:
        cases = {2: [], 3: []}
        for chunk in sorted((args.labels/'chunks').glob('*.npz')):
            with np.load(chunk) as data:
                windows, status = data['windows'], data['status']
                for code, pairs in cases.items():
                    pairs.extend((int(windows[i]), int(d)) for i, d in np.argwhere(status == code))
        for code, pairs in cases.items():
            assert len(pairs) == labels.manifest['statuses'][str(code)]
            strata[str(code)] = len(pairs)
            chosen = [pairs[i] for i in rng.choice(len(pairs), args.difficult_per_status, replace=False)]
            stop_codes.update(dict.fromkeys(chosen, code))
            jobs.extend(chosen)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        rows = list(pool.map(audit, sorted(jobs)))
    for rec in rows:
        if stop_codes:
            rec['production_status'] = stop_codes[rec['window'], rec['draw']]
    write_json(OUT/'curves.json', dict(seed=seed, source=args.labels, difficult_population=strata, rows=rows))
    print('CHECKED', len(rows), flush=True)


if __name__ == '__main__':
    main()
