"""Distances of the exported geometry (GeometryStore) against the exact MuJoCo distances of audit_export_exact.py."""
import bootstrap
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import OUT, write_json
from summaries import summary
from f7vt25v5.libero_scene_metric.fast import candidates
from f7vt25v5.libero_scene_metric.store import GeometryStore


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--geometry', required=True)
    p.add_argument('--assets', required=True)
    p.add_argument('--exact', required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    store = GeometryStore(args.geometry, args.assets, 'cpu', torch.float32)
    rows_json = json.loads(Path(args.exact).read_text())
    frames = np.array([r['frame'] for r in rows_json])
    exact = np.array([r['exact'] for r in rows_json])
    position = np.array([r['position'] for r in rows_json])
    rotation = np.array([r['rotation'] for r in rows_json]).reshape(-1, 3, 3)
    approx = np.full(len(frames), np.nan)
    batch = 64
    for lo in range(0, len(frames), batch):
        idx = np.arange(lo, min(lo + batch, len(frames)))
        rows, p0, r0 = store.rows(frames[idx])
        pos = torch.tensor(position[idx])[:, None, None]
        rot = torch.tensor(rotation[idx])[:, None, None]
        row, pose, ball, element, low = candidates(rows, pos, rot, .6)
        low = torch.full((len(idx),), float('inf'), dtype=low.dtype).scatter_reduce(0, row, low, 'amin')
        approx[idx] = low.numpy()
    error = approx - exact
    near = np.abs(exact) < .05
    inside = exact < 0
    record = dict(rows=len(frames), finite=int(np.isfinite(approx).sum()), error_mm=summary(error * 1e3), absolute_error_mm=summary(np.abs(error) * 1e3),
                  near_error_mm=summary(error[near] * 1e3), near_absolute_error_mm=summary(np.abs(error[near]) * 1e3), near_rows=int(near.sum()),
                  penetrating_rows=int(inside.sum()), penetrating_error_mm=summary(error[inside] * 1e3) if inside.any() else None,
                  worst_mm=float(np.nanmax(np.abs(error)) * 1e3))
    write_json(OUT / 'audit.json', dict(record, args=vars(args)))
    print(json.dumps(record, indent=1), flush=True)


if __name__ == '__main__':
    main()
