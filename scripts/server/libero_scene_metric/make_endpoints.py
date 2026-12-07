"""Recorded future motion (z1) and geometry frame of every training window, for the endpoint penalty (arm C). CPU, one pass.

endpoints.npy float32 [W,8,10] EEF10 in the coordinates of the history; frames.npy int32 [W] dataset row of the window's current step;
manifest.json with the digests of the normalization statistics the encoding used.
"""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import numpy as np

from common import OUT, write_json
from window_inputs import Inputs
from f7vt25v5.libero_scene_metric.labels import statistics_digest

INPUTS = None


def part(job):
    lo, hi = job
    frames = np.array([INPUTS.frame(w) for w in range(lo, hi)], np.int32)
    return np.stack([INPUTS.future(w) for w in range(lo, hi)]), frames


def main():
    global INPUTS
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--chunk', type=int, default=1024)
    args = p.parse_args()
    start = time.perf_counter()
    INPUTS = Inputs(args.dataset)
    total = len(INPUTS)
    jobs = [(lo, min(lo + args.chunk, total)) for lo in range(0, total, args.chunk)]
    endpoints = np.lib.format.open_memmap(OUT / 'endpoints.npy', mode='w+', dtype=np.float32, shape=(total, 8, 10))
    frames = np.empty(total, np.int32)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for (lo, hi), (z, f) in zip(jobs, pool.map(part, jobs)):
            endpoints[lo:hi], frames[lo:hi] = z, f
    endpoints.flush()
    np.save(OUT / 'frames.npy', frames)
    if not np.isfinite(endpoints).all():
        raise ValueError('Nonfinite endpoints')
    write_json(OUT / 'manifest.json', dict(complete=True, windows=int(total), dataset=args.dataset, seconds=time.perf_counter() - start,
               statistics={name: statistics_digest(getattr(INPUTS.ds, attr)) for name, attr in
                           (('command_rotvec', '_command_rotvec_stats'), ('measured_delta', '_measured_delta_stats'))}))
    print('ENDPOINTS_OK', total, round(time.perf_counter() - start, 1), flush=True)


if __name__ == '__main__':
    main()
