"""Finish an L3 export with canonical OpenWAM parquet, stats and metadata."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
from f7vt25v5.resources import storage_blockers

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from openwam.dataloader.libero import OUTPUT_REPRESENTATION
from openwam.dataloader.libero_history import LiberoHistoryDataset
from openwam.dataloader.utils.stats_computation.libero_stats_computation import compute_libero_stats
from scripts.server.libero_data.format import CAMERAS, save_npy, sha256, write_json


def parquet_exclusive(path, frame):
    with Path(path).open("xb") as f:
        pq.write_table(pa.Table.from_pandas(frame), f)


def inventory(root):
    return {str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in root.rglob("*") if p.is_file()}


def prepare_filtered_root(root, source, exclude):
    """Create an immutable-source subset; no runtime exclusion manifest.

    Exclusions refer to the source scene_index's episode_index. Image and
    sidecar paths stay unchanged; all training IDs are rebuilt contiguously.
    """
    root, source = Path(root), Path(source).resolve()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    if root.parent.resolve() != source.parent or not (source / "meta/READY.json").is_file():
        raise ValueError("Subset requires a ready source and a NEW sibling destination")
    manifest = json.loads((source / "meta/scene_index.json").read_text())
    episodes = manifest["episodes"]
    if not manifest["complete"] or [e["episode_index"] for e in episodes] != list(range(len(episodes))):
        raise ValueError("Source scene index must be complete and contiguous")
    excluded = set(exclude)
    if (not excluded or len(excluded) != len(exclude) or
            not excluded <= set(range(len(episodes))) or len(episodes) - len(excluded) < 2):
        raise ValueError("Exclusions must be unique existing IDs, leaving at least two episodes")
    kept = [dict(e, original_episode_index=e.get("original_episode_index", e["episode_index"]))
            for e in episodes if e["episode_index"] not in excluded]
    for i, e in enumerate(kept):
        e["episode_index"] = i
    # Only metadata/parquet are new; reserve ample space without copying RGB.
    estimate = sum(p.stat().st_size for folder in ("data", "meta")
                   for p in (source / folder).rglob("*") if p.is_file()) * 2 + 100_000_000
    if storage_blockers(estimate, shutil.disk_usage(source).free):
        raise RuntimeError("Subset exceeds the available storage budget")
    derivation = {"source_dataset": str(source),
        "source_scene_index_sha256": sha256(source / "meta/scene_index.json"),
        "excluded_source_episode_indices": sorted(excluded),
        "excluded_episodes": [{key: e[key] for key in ("episode_index", "suite", "task", "demo", "length")}
                              for e in episodes if e["episode_index"] in excluded],
        "statistics_corpus": "all retained complete episodes, including final validation episode",
        "storage": "images and scene symlink to source; data and meta regenerated",
        "run_id": Path(os.environ["AG_RUN_DIR"]).name}
    root.mkdir()
    (root / "meta").mkdir()
    for folder in ("images", "scene"):
        (root / folder).symlink_to(source / folder, target_is_directory=True)
    with (root / "meta/source.json").open("xb") as target:
        target.write((source / "meta/source.json").read_bytes())
    write_json(root / "meta/scene_index.json", dict(manifest, episodes=kept, derivation=derivation))
    for task in sorted({e["task_index"] for e in kept}):
        write_json(root / f"meta/task-{task:03d}.json", [e for e in kept if e["task_index"] == task])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--source", type=Path, help="Ready dataset to subset into a NEW sibling root")
    p.add_argument("--exclude", type=int, action="append", help="Source episode_index to omit (repeatable; requires --source)")
    args = p.parse_args()
    if bool(args.source) != bool(args.exclude):
        p.error("--source and --exclude must be supplied together")
    root = args.dataset
    started = time.monotonic()
    if args.source:
        before = inventory(args.source)
        prepare_filtered_root(root, args.source, args.exclude)
    manifest = json.loads((root / "meta/scene_index.json").read_text())
    assert manifest["complete"]
    source = json.loads((root / "meta/source.json").read_text())
    # Each candidate is its own inverse. Compose raw->stored inverse with
    # deployment raw->rotate_180, keeping the disk arrays completely intact.
    transform = {"identity": "rotate_180", "rotate_180": "identity", "flip_ud": "flip_lr", "flip_lr": "flip_ud"}[source["raw_render_to_stored"]]
    episodes = manifest["episodes"]
    nframes = sum(e["length"] for e in episodes)
    tasks, eps, all_rows = {}, [], {}
    offset = 0
    for e in episodes:
        n, task = e["length"], e["task_index"]
        tasks[task] = e["prompt"]
        with np.load(root / e["sidecar"], allow_pickle=False) as s:
            frame = pd.DataFrame({"action": list(s["action"]), "observation.state": list(s["observation_state"]),
                                  "task_index": np.full(n, task, np.int64), "episode_index": np.full(n, e["episode_index"], np.int64),
                                  "frame_index": np.arange(n), "index": np.arange(offset, offset + n),
                                  "timestamp": np.arange(n, dtype=np.float64) / 20,
                                  "next.done": s["done"].astype(bool), "next.reward": s["reward"].astype(np.float32)})
        all_rows.setdefault(task, []).append(frame)
        ep = {"episode_index": e["episode_index"], "length": n, "tasks": [e["prompt"]],
              "dataset_from_index": offset, "dataset_to_index": offset + n,
              "data/chunk_index": e["data/chunk_index"], "data/file_index": e["data/file_index"]}
        if "original_episode_index" in e:
            frame["original_episode_index"] = np.full(n, e["original_episode_index"], np.int64)
            ep["original_episode_index"] = e["original_episode_index"]
        for cam in CAMERAS:
            ep.update({f"videos/{cam}/chunk_index": e["image_chunk_index"], f"videos/{cam}/file_index": e["image_file_index"],
                       f"videos/{cam}/from_timestamp": 0., f"videos/{cam}/to_timestamp": n / 20})
        eps.append(ep)
        offset += n
    folder = root / "data/chunk-000"
    folder.mkdir(parents=True)
    for task, frames in all_rows.items():
        parquet_exclusive(folder / f"file-{task:03d}.parquet", pd.concat(frames, ignore_index=True))
    folder = root / "meta/episodes/chunk-000"
    folder.mkdir(parents=True)
    parquet_exclusive(folder / "file-000.parquet", pd.DataFrame(eps))
    parquet_exclusive(root / "meta/tasks.parquet", pd.DataFrame({"task_index": list(tasks)}, index=list(tasks.values())))
    features = {"action": {"dtype": "float32", "shape": [10]}, "observation.state": {"dtype": "float32", "shape": [10]}}
    features.update({cam: {"dtype": "image", "shape": [128, 128, 3], "names": ["height", "width", "channels"]} for cam in CAMERAS})
    count = len(episodes)
    write_json(root / "meta/info.json", {"codebase_version": "v3.0", "fps": 20, "total_episodes": count,
        "total_frames": nframes, "total_tasks": len(tasks), "image_storage": "official_npy_rgb128_v1",
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "images/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.npy",
        "features": features, "splits": {"train": f"0:{count}", "val": f"{count - 1}:{count}"}})
    conversion = {"output_representation": OUTPUT_REPRESENTATION,
        "stored_to_model_image_transform": transform, "model_image_size": [128, 128],
        "images": "Official RGB128 uint8 arrays; no resize, rendering or lossy encoding on disk",
        "deployment": "raw agentview render 128x128 RGB -> rotate_180 -> PNG -> ObsPreprocessor stretch 128; NO 320x256 intermediate",
        "row_alignment": "(obs[k], actions[k+1], states[k+1]), k=0..T-2", "control_hz": 20,
        "source_manifest_sha256": sha256(root / "meta/source.json"), "scene_index_sha256": sha256(root / "meta/scene_index.json")}
    if args.source:
        conversion["derivation"] = manifest["derivation"]
    write_json(root / "meta/conversion.json", conversion)
    stats = compute_libero_stats(root)
    save_npy(root / "meta/libero_normalization_stats.npy", stats, allow_pickle=True)
    ds = LiberoHistoryDataset(str(root), history_rotation_scale="command_range")
    val = LiberoHistoryDataset(str(root), split="val", history_rotation_scale="command_range")
    assert len(ds) == sum(e["length"] - 1 for e in episodes[:-1])
    assert len(val) == episodes[-1]["length"] - 1
    # Access real edge windows now, before declaring the dataset ready.
    for i in [0, len(ds) - 1]:
        sample = ds._getitem_impl(i)
        assert sample["obs_images"].shape == (8, 3, 128, 128)
    write_json(root / "meta/READY.json", {"run_id": Path(os.environ["AG_RUN_DIR"]).name,
        "history_stats_sha256": sha256(root / "meta/libero_history_normalization_stats.npy"),
        "train_windows": len(ds), "val_windows": len(val), "all_windows": nframes - count,
        "stored_to_model_image_transform": transform})
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    extra = {}
    if args.source:
        after = inventory(args.source)
        assert before == after, "Source dataset inventory changed during rebuilding"
        write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/source_inventory.json", before)
        extra = {"source_dataset": str(args.source), "source_inventory_unchanged": True,
                 "source_inventory_files": len(before), "episodes": count, "frames": nframes,
                 "excluded_source_episode_indices": args.exclude}
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/finalize.json", {"dataset": str(root), "bytes": size,
        "seconds": time.monotonic() - started, "free_after": shutil.disk_usage(root).free,
        "train_windows": len(ds), "val_windows": len(val), "all_windows": nframes - count, **extra})


if __name__ == "__main__":
    main()
