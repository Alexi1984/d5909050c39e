"""SDF grids of every rigid obstacle element of an exported geometry (CPU only, 2.5 mm voxels).

Same construction as build_collision_cache.py (collision_cache.make_asset), one asset per rigid element instead
of per object group, so articulated fixtures keep one asset per moving part.
"""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from collision_cache import ensure_asset
from common import OUT, write_json


def parts_of(path):
    with np.load(path, allow_pickle=False) as f:
        offsets, vertices = f['offsets'], f['vertices']
        return [dict(center=f['center'][i], rotation=f['rotation'][i], size=f['size'][i], kind=int(f['kind'][i]),
                     vertices=vertices[offsets[i]:offsets[i + 1]]) for i in range(len(f['kind']))]


def build_one(job):
    root, key, path, cell = job
    start = time.perf_counter()
    ensure_asset(root, None, key, parts_of(path), cell)
    return dict(key=key, seconds=time.perf_counter() - start, bytes=(Path(root) / (key + '.npz')).stat().st_size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--geometry', required=True)
    p.add_argument('--cell', type=float, default=.0025)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    start = time.perf_counter()
    unique, used = {}, {}
    for path in sorted(Path(args.geometry).glob('task-*/assets/*.npz')):
        unique.setdefault(path.stem, path)
        used[path.stem] = used.get(path.stem, 0) + 1
    root = OUT / 'assets'
    root.mkdir()
    from mesh_sdf import native
    native()                                                          # compile once before the fork
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        futures = [pool.submit(build_one, (str(root), key, str(path), args.cell)) for key, path in unique.items()]
        for future in as_completed(futures):
            records.append(future.result())
            print('ELEMENT_ASSET', len(records), len(unique), round(time.perf_counter() - start, 1), flush=True)
    result = dict(source=args.geometry, cell_m=args.cell, assets=len(unique), tasks_per_asset=used, seconds=time.perf_counter() - start,
                  disk_bytes=sum(path.stat().st_size for path in root.glob('*.npz')), builds=records)
    write_json(root / 'manifest.json', result)
    write_json(OUT / 'cache.json', result)
    print('ELEMENT_CACHE_OK', len(unique), result['disk_bytes'], round(result['seconds'], 1), flush=True)


if __name__ == '__main__':
    main()
