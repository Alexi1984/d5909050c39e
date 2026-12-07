"""Matched old/new CPU dataloading throughput; does not train a network."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from openwam.dataloader.libero_history import LiberoHistoryDataset
from scripts.server.libero_data.format import write_json


def unchanged(batch):
    return batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    results = {}
    for label, path in [("old", Path(os.environ["AG_DATA"]) / "libero-openwam"), ("new", args.dataset)]:
        assert (path / "meta/libero_normalization_stats.npy").is_file()
        init = time.monotonic()
        ds = LiberoHistoryDataset(str(path), history_rotation_scale="command_range", history_stats_path=out / f"{label}_stats.npy")
        initialization = time.monotonic() - init
        indices = np.random.default_rng(42).choice(len(ds), size=1152, replace=False)
        loader = DataLoader(Subset(ds, indices.tolist()), batch_size=32, num_workers=16, collate_fn=unchanged, drop_last=True)
        start = time.monotonic()
        measured_start = None
        batches = 0
        for b, batch in enumerate(loader):
            if b == 4:
                measured_start = time.monotonic()
            if b >= 4:
                batches += 1
            assert len(batch) == 32 and batch[0]["obs_images"].shape == (8, 3, 128, 128)
        end = time.monotonic()
        results[label] = {"initialization_s": initialization, "workers": 16, "batch_size": 32, "warmup_batches": 4,
            "measured_samples": batches * 32, "samples_per_s": batches * 32 / (end - measured_start),
            "wall_s_including_worker_start_stop": end - start}
        print(label, results[label], flush=True)
    results["new_over_old"] = results["new"]["samples_per_s"] / results["old"]["samples_per_s"]
    write_json(out / "throughput.json", results)


if __name__ == "__main__":
    main()
