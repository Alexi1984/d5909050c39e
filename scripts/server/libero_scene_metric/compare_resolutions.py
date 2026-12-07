"""Compare two independently solved arm pullback label sets on identical LIBERO windows and draws."""
import bootstrap
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

import make_labels
from common import OUT, write_json
from openwam.model.action_flow import rfmp
from f7vt25v5.libero_scene_metric import native
from f7vt25v5.libero_scene_metric.labels import decode_points
from f7vt25v5.libero_scene_metric.manifold import Product, interpolate
from f7vt25v5.libero_scene_metric.paths import DiscretePath, arc_velocity, displaced_training_path


# Two Gauss points per eighth of flow time; neither rule's knots fall on a sample.
TIMES = torch.tensor([(i + .5 + sign / (2 * np.sqrt(3))) / 8 for i in range(8) for sign in (-1, 1)],
                     dtype=torch.float32)


def read_json(path):
    return json.loads(path.read_text())


def arm_velocity(path):
    return torch.cat((path[2].double(), path[3]), dim=-1)


def squared_norm(v):
    return v.square().sum().item()


def evaluate_label(points, state, target, plain, straight_energy, score, ends, grid):
    if points is None:
        return plain, straight_energy
    knots = decode_points(torch.from_numpy(points)[None])
    assert not torch.count_nonzero(knots[..., 12])
    torch.testing.assert_close(knots[0, [0, -1], :, :12], ends[..., :12], rtol=0, atol=1e-6)
    curve = DiscretePath(knots, arc_velocity(knots)[0])
    positions, _ = curve.sample(torch.zeros_like(grid, dtype=torch.long), grid)
    active = torch.ones(len(TIMES), dtype=torch.bool)
    label = displaced_training_path(state, target, TIMES, knots.expand(len(TIMES), -1, -1, -1), active)
    assert torch.equal(label[0][..., 9], plain[0][..., 9]) and torch.equal(label[4], plain[4])
    return label, score(positions)


def chunk_rows(paths, draws, energy_knots):
    records = []
    grid = torch.linspace(0, 1, energy_knots, dtype=torch.double)
    with np.load(paths[0]) as z33, np.load(paths[1]) as z65:
        windows = z33['windows']
        np.testing.assert_array_equal(windows, z65['windows'])
        slots = [z['slot'] for z in (z33, z65)]
        points = [z['points'] for z in (z33, z65)]
        statuses = [z['status'].astype(int) for z in (z33, z65)]
        for z, lookup, stored, k in zip((z33, z65), slots, points, (33, 65)):
            np.testing.assert_array_equal(lookup >= 0, z['affected'].astype(bool))
            np.testing.assert_array_equal(np.sort(lookup[lookup >= 0]), np.arange(len(stored)))
            assert stored.shape[1:] == (k, 8, 7) and not z['unverified'].any()
    _, geo, mapping, starts, ends, _, _ = make_labels.prepare(windows)
    cfg = make_labels.STATE
    assert slots[0].shape == slots[1].shape == starts.shape[:2]
    for i, w in enumerate(windows):
        # Exact production command window. Propagate any I/O failure instead of trying another index.
        sample = cfg['inputs'].ds._getitem_impl(int(w))
        assert sample['action_mask'][7:15].all()
        target = sample['action'][7:15].expand(len(TIMES), -1, -1)

        def score(positions):
            energy, *_ = native.energy(cfg['solver'], geo, i, mapping, cfg['options'], positions.numpy())
            return energy / Product.divisor(positions)

        for d in draws:
            start = starts[i, d]
            state = rfmp.unpack_state(torch.from_numpy(start).expand(len(TIMES), -1, -1), target.dtype)
            plain = rfmp.training_path_from_state(state, target, TIMES)
            va = arm_velocity(plain)
            active = [int(lookup[i, d]) >= 0 for lookup in slots]
            record = dict(window=int(w), draw=d, active33=active[0], active65=active[1],
                          status33=int(statuses[0][i, d]), status65=int(statuses[1][i, d]))
            if any(active):
                endpoints = torch.from_numpy(np.stack((start, ends[i])))
                endpoints[..., 12] = 0
                straight = interpolate(Product(), endpoints[0], endpoints[1], grid[:, None, None])
                ea = score(straight)
                labels = [evaluate_label(stored[lookup[i, d]] if hit else None, state, target, plain, ea, score, endpoints, grid)
                          for hit, stored, lookup in zip(active, points, slots)]
                (p33, e33), (p65, e65) = labels
                v33, v65 = arm_velocity(p33), arm_velocity(p65)
                record.update(e33=e33, e65=e65, straight=ea)
                if not np.isfinite([ea, e33, e65]).all() or min(ea, e33, e65) <= 0:
                    raise ValueError(f'Invalid energy for window {w}, draw {d}')
            else:
                # Both training readers dispatch to RFMP for a missing path.
                v33 = v65 = va
            record.update(diff2=squared_norm(v33-v65), fine2=squared_norm(v65),
                          change33_2=squared_norm(v33-va), change65_2=squared_norm(v65-va))
            records.append(record)
    return records


def ratio(a, b):
    return float(np.sqrt(a / b)) if b > 0 else None


def quantiles(values):
    return dict(zip(('p50', 'p90', 'p95', 'max'), np.quantile(values, (.5, .9, .95, 1))))


def summarize(records):
    if not records:
        return dict(pairs=0)
    totals = {key: sum(r[key] for r in records) for key in ('diff2', 'fine2', 'change33_2', 'change65_2')}
    out = dict(pairs=len(records), windows=len({r['window'] for r in records}),
               delta_over_65=ratio(totals['diff2'], totals['fine2']),
               delta_over_scene_change65=ratio(totals['diff2'], totals['change65_2']),
               scene_change33_over_65=ratio(totals['change33_2'], totals['fine2']),
               scene_change65_over_65=ratio(totals['change65_2'], totals['fine2']))
    rel = [np.sqrt(r['diff2']/r['fine2']) for r in records if r['fine2'] > 0]
    if rel:
        out['pair_relative_velocity_difference'] = quantiles(rel)
    energies = [(r['e33'], r['e65'], r['straight']) for r in records if 'e33' in r]
    if energies:
        e33, e65, ea = np.array(energies).T
        out.update(energy_pairs=len(energies), energy_ratio_33_over_65=quantiles(e33/e65),
                   energy_absolute_relative_gap=quantiles(np.abs(e33/e65-1)),
                   lower_energy33=int((e33 < e65).sum()), lower_energy65=int((e65 < e33).sum()),
                   above_straight33=int((e33 > ea*(1+1e-6)).sum()), above_straight65=int((e65 > ea*(1+1e-6)).sum()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('coarse', type=Path)
    p.add_argument('fine', type=Path)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--draw', type=int, help='Select this fixed noise draw in every sampled window')
    p.add_argument('--energy-knots', type=int, default=129, help='Common Hermite resampling grid for the saved curves')
    args = p.parse_args()
    dirs = (args.coarse, args.fine)
    meta = [read_json(d/'manifest.json') for d in dirs]
    settings = [read_json(d/'settings.json') for d in dirs]
    assert settings[0]['knots'] == 33 and dict(settings[0], knots=65) == settings[1]
    assert settings[0]['scene_dofs'] == 'arm' and settings[0]['metric_form'] == 'pullback'
    if args.energy_knots < 3 or (args.draw is not None and not 0 <= args.draw < settings[0]['draws']):
        p.error('Invalid energy grid or noise draw')
    for key in ('pairs', 'windows', 'draws', 'statistics', 'seeds'):
        assert meta[0][key] == meta[1][key], key
    assert all(m['unverified'] == 0 for m in meta)
    files = [sorted((d/'chunks').glob('*.npz')) for d in dirs]
    assert files[0] and [f.name for f in files[0]] == [f.name for f in files[1]]
    make_labels.setup(argparse.Namespace(**settings[0]))
    draws = list(range(meta[0]['draws'])) if args.draw is None else [args.draw]
    expected = meta[0]['pairs'] // meta[0]['draws'] * len(draws)
    records = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for job in as_completed([pool.submit(chunk_rows, pair, draws, args.energy_knots) for pair in zip(*files)]):
            records.extend(job.result())
            print('COMPARED', len(records), 'of', expected, flush=True)
    records.sort(key=lambda r: (r['window'], r['draw']))
    assert len(records) == len({(r['window'], r['draw']) for r in records}) == expected
    windows = sorted({r['window'] for r in records})
    active_counts = [sum(r[f'active{k}'] for r in records) for k in (33, 65)]
    for k, d, count in zip((33, 65), dirs, active_counts):
        index = np.load(d/'index.npy', mmap_mode='r')
        assert sum((index[windows, j] >= 0).sum() for j in draws) == count, k
    groups = dict(all=records, either_active=[r for r in records if r['active33'] or r['active65']],
                  neither=[r for r in records if not (r['active33'] or r['active65'])],
                  only33=[r for r in records if r['active33'] and not r['active65']],
                  only65=[r for r in records if r['active65'] and not r['active33']])
    for name, codes in [('ordinary65', (0, 1)), ('difficult65', (2, 3))]:
        groups[name] = [r for r in records if r['active65'] and r['status65'] in codes]
    result = dict(groups={k: summarize(v) for k, v in groups.items()}, flow_times=TIMES.tolist(),
                  energy_knots=args.energy_knots, draws=draws,
                  active_gripper_entries_per_variant={str(k): n*len(TIMES)*8*2 for k, n in zip((33, 65), active_counts)})
    if args.draw is None and all((d/'timing.json').is_file() for d in dirs):
        result['timing'] = {}
        for k, d in zip((33, 65), dirs):
            t = read_json(d/'timing.json')
            assert sum(c['pairs'] for c in t['chunks']) == len(records)
            cpu = sum(c['cpu_seconds'] for c in t['chunks'])
            result['timing'][str(k)] = dict(cpu_seconds=cpu, workers=t['workers'], wall_seconds=t['seconds'],
                                            full_cpu_hours_at_ideal_worker_utilization=cpu/len(records)*meta[0]['windows']*
                                            meta[0]['draws']/t['workers']/3600)
    with (OUT/'pairs.jsonl').open('x') as stream:
        for r in records:
            print(json.dumps(r, allow_nan=False), file=stream)
    write_json(OUT/'comparison.json', result)
    print('COMPARISON_OK', result['groups']['either_active'], flush=True)


if __name__ == '__main__':
    main()
