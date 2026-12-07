"""Inspect source datasets and estimate conversion space before writing output."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from f7vt25v5.resources import storage_blockers as budget_blockers
import time

import h5py
import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def plain_file(path):
    # Do not follow legacy links to another project's data.
    path = Path(path)
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"Dataset path contains a symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def json_evidence(path):
    path = plain_file(path)
    data = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "value": json.loads(data)}


def inspect_hdf5(path):
    path = plain_file(path)
    item = {"path": str(path), "file_bytes": path.stat().st_size,
            "frames": 0, "demos": 0, "uncompressed_image_bytes": 0,
            "sim_state_bytes": 0, "demo_records": []}
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        env_args = json.loads(data.attrs["env_args"])
        item["control_freq"] = env_args["env_kwargs"].get("control_freq")
        item["env_args"] = env_args
        item["problem_info"] = json.loads(data.attrs["problem_info"])
        for name in sorted(data, key=lambda key: int(key.split("_")[-1])):
            group = data[name]
            frames = len(group["actions"])
            if frames != len(group["states"]):
                raise ValueError(f"Action/state length mismatch: {path}:{name}")
            fields = {}

            def record(key, obj):
                if isinstance(obj, h5py.Dataset):
                    fields[key] = {"shape": list(obj.shape), "dtype": str(obj.dtype),
                                   "compression": obj.compression}

            group.visititems(record)
            images = {key: spec["shape"][1:] for key, spec in fields.items()
                      if key.startswith("obs/") and len(spec["shape"]) == 4}
            image_bytes = sum(int(np.prod(fields[key]["shape"])) * np.dtype(fields[key]["dtype"]).itemsize
                              for key in images)
            state_bytes = group["states"].size * group["states"].dtype.itemsize
            item["uncompressed_image_bytes"] += image_bytes
            item["sim_state_bytes"] += state_bytes
            item["frames"] += frames
            item["demos"] += 1
            item["demo_records"].append({"demo": name, "frames": frames, "image_shapes": images,
                                          "fields": fields, "has_model_xml": "model_file" in group.attrs})
    return item


def image_blockers(official_shapes, old_shapes):
    blockers = []
    if not official_shapes or not old_shapes:
        blockers.append("missing_image_streams")
    if official_shapes != old_shapes:
        blockers.append("resolution_or_channels_differ_from_current_openwam")
    # Header equality alone cannot establish orientation, RGB order, replay
    # provenance or time alignment. Never report a conversion admission pass.
    blockers.append("conversion_chain_and_pixel_alignment_not_certified")
    return blockers


def tree_bytes(root):
    paths = [plain_file(path) for path in root.rglob("*") if path.is_file() or path.is_symlink()]
    return sum(path.stat().st_size for path in paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, default=Path(os.environ["AG_DATA"]) / "libero-official-hdf5")
    parser.add_argument("--old", type=Path, default=Path(os.environ["AG_DATA"]) / "libero-openwam")
    parser.add_argument("--reference", type=Path, default=Path(os.environ["AG_DATA"]) / "libero-ode-policy-6f494d58")
    args = parser.parse_args()
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    started = time.monotonic()
    free = shutil.disk_usage(args.official).free
    records, suites = [], {}
    for suite in SUITES:
        paths = sorted((args.official / suite).glob("*.hdf5"))
        if len(paths) != 10:
            raise ValueError(f"Expected 10 task files in {suite}, got {len(paths)}")
        group = [inspect_hdf5(path) for path in paths]
        records.extend(group)
        suites[suite] = {key: sum(item[key] for item in group) for key in
                         ("frames", "demos", "file_bytes", "uncompressed_image_bytes", "sim_state_bytes")}
        print(suite, suites[suite], flush=True)

    old_info = json_evidence(args.old / "meta/info.json")
    conversion = json_evidence(args.old / "meta/conversion.json")
    source = json_evidence(args.official / "SOURCE.json")
    official_shapes = {tuple(shape) for item in records for demo in item["demo_records"]
                       for shape in demo["image_shapes"].values()}
    old_shapes = {tuple(spec["shape"]) for spec in old_info["value"]["features"].values()
                  if spec["dtype"] == "video"}
    videos = []
    for path in sorted((args.old / "videos").rglob("*.mp4")):
        plain_file(path)
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height,codec_name,pix_fmt,r_frame_rate,nb_frames",
                                "-of", "json", str(path)], check=True, capture_output=True, text=True)
        videos.append({"path": str(path.relative_to(args.old)), "streams": json.loads(probe.stdout)["streams"]})

    reference = {}
    for path in sorted((args.reference / "data").glob("*.npy")):
        plain_file(path)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        reference[path.stem] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    frames = sum(item["frames"] for item in records)
    image_bytes = sum(item["uncompressed_image_bytes"] for item in records)
    state_bytes = sum(item["sim_state_bytes"] for item in records)
    # Planning scenario, not a measured export size or an encoding decision:
    # stored images + original flattened state + float32 EEF10 state/action +
    # 1 KiB/frame allowance for names/poses/index + 1 GB metadata/container slack.
    estimate = image_bytes + state_bytes + frames * (80 + 1024) + 1_000_000_000
    result = {
        "status": "source_inspection", "run_id": os.environ["AG_RUN_ID"],
        "snapshot": Path(os.environ["AG_SNAPSHOT"]).name,
        "elapsed_seconds": time.monotonic() - started, "free_bytes_before": free,
        "official_source": source, "old_info": old_info, "old_conversion": conversion,
        "suites": suites, "official_files": records, "old_video_probes": videos,
        "official_image_shapes": sorted(map(list, official_shapes)), "old_image_shapes": sorted(map(list, old_shapes)),
        "control_freqs": dict(Counter(str(item["control_freq"]) for item in records)),
        "reference_arrays": reference,
        "reference_source": json_evidence(args.reference / "meta/source.json"),
        "dataset_file_bytes": {str(root): tree_bytes(root) for root in (args.official, args.old, args.reference)},
        "planning_only": {"native_resolution_uncompressed_estimate_bytes": estimate,
                          "formula": "raw stored images + flattened sim states + frames*(80+1024) + 1 GB slack",
                          "budget_blockers": budget_blockers(estimate, free),
                          "final_encoded_size_and_conversion_time": "not measured"},
        "blockers": image_blockers(official_shapes, old_shapes),
        "dataset_created": False,
    }
    write_json(out / "preflight.json", result)
    print(json.dumps({key: result[key] for key in ("status", "blockers", "official_image_shapes", "old_image_shapes", "planning_only")}), flush=True)
    return 2 if result["blockers"] or result["planning_only"]["budget_blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
