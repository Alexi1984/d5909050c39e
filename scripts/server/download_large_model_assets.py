"""Download or verify pinned model weights and video assets."""

from __future__ import annotations

from fnmatch import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from f7vt25v5.resources import storage_blockers

from huggingface_hub import HfApi, snapshot_download

PRESETS = {
    "wan22": dict(repo_id="Wan-AI/Wan2.2-TI2V-5B", repo_type="model",
                  revision="921dbaf3f1674a56f47e83fb80a34bac8a8f203e", patterns=("*",),
                  root="AG_MODELS", name="Wan2.2-TI2V-5B", tag="Wan2.2-TI2V-5B",
                  expected_bytes=34_203_123_497),
    "vlabench-videos": dict(repo_id="OpenWAM/VLABench", repo_type="dataset",
                            revision="2226766e28e424874f0541703d043fb66bebaede", patterns=("videos__*.tar",),
                            root="AG_DATA", name="vlabench-openwam", tag="vlabench-openwam.videos",
                            expected_bytes=13_096_806_400),
    "openwam-alpha-vlabench": dict(repo_id="OpenWAM/OpenWAM-Alpha-Sim-VLABench", repo_type="model",
                                   revision="480d3bc77b298434e69400a884a416d7196e677c", patterns=("*",),
                                   root="AG_MODELS", name="OpenWAM-Alpha-Sim-VLABench",
                                   tag="OpenWAM-Alpha-Sim-VLABench", expected_bytes=24_835_228_497),
    "openwam-alpha-foundation": dict(repo_id="OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model", repo_type="model",
                                     revision="52df4e66c82c5c8b480adcc8d01f4db7415dfb56", patterns=("*",),
                                     root="AG_MODELS", name="OpenWAM-Alpha-Pretrain-Foundation-Model",
                                     tag="OpenWAM-Alpha-Pretrain-Foundation-Model", expected_bytes=24_835_230_480),
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    verify_existing = sys.argv[2:] == ["--verify-existing"]
    if len(sys.argv) < 2 or sys.argv[1] not in PRESETS or (sys.argv[2:] and not verify_existing):
        print(f"用法：{sys.argv[0]} <{'|'.join(PRESETS)}> [--verify-existing]", file=sys.stderr)
        return 2
    preset = PRESETS[sys.argv[1]]
    videos = sys.argv[1] == "vlabench-videos"
    root = Path(os.environ[preset["root"]])
    target = root / preset["name"]
    source = root / "vlabench-openwam-video-tars" if videos and verify_existing else target
    guard = target / "videos" if videos else target
    done = (root / f"{preset['tag']}.SOURCE.json").exists()
    if done or (guard.exists() and (videos or not verify_existing)) or (
            videos and (not target.is_dir() or list(target.glob("*.tar")))) or not (source.is_dir() or not verify_existing):
        print(f"目标已存在或已登记、缺目录或有残留 tar，不覆盖：{guard}", file=sys.stderr)
        return 3

    api = HfApi()
    info = (api.model_info if preset["repo_type"] == "model" else api.dataset_info)(
        preset["repo_id"], revision=preset["revision"], files_metadata=True)
    wanted = [s for s in info.siblings or [] if any(fnmatch(s.rfilename, p) for p in preset["patterns"])]
    total = sum(s.size or 0 for s in wanted)
    print(f"repo={preset['repo_id']} revision={info.sha} files={len(wanted)} bytes={total}", flush=True)
    if info.sha != preset["revision"] or total != preset["expected_bytes"]:
        print(f"revision 或总大小与登记的不符（应为 {preset['expected_bytes']} 字节），停止。", file=sys.stderr)
        return 4
    free = shutil.disk_usage(root).free
    if storage_blockers(2 * total, free):
        print(f"Insufficient storage for download and extraction ({free} bytes available)", file=sys.stderr)
        return 4

    if not verify_existing:
        snapshot_download(repo_id=preset["repo_id"], repo_type=preset["repo_type"], revision=preset["revision"],
                          local_dir=str(target), allow_patterns=list(preset["patterns"]), max_workers=4)
    bad, lfs_checked, lines = 0, 0, []
    for sibling in sorted(wanted, key=lambda s: s.rfilename):
        path = source / sibling.rfilename
        if not path.is_file():
            print(f"缺文件：{sibling.rfilename}", file=sys.stderr)
            bad += 1
            continue
        actual = sha256_of(path)
        lines.append(f"{actual}  {sibling.rfilename}")
        if sibling.size is not None and path.stat().st_size != sibling.size:
            print(f"大小不符：{sibling.rfilename}", file=sys.stderr)
            bad += 1
        if sibling.lfs is not None:
            lfs_checked += 1
            if sibling.lfs.sha256 != actual:
                print(f"SHA-256 不符：{sibling.rfilename}", file=sys.stderr)
                bad += 1
        print(f"checked {sibling.rfilename}", flush=True)
    if bad:
        print(f"校验失败 problems={bad}", file=sys.stderr)
        return 5

    extracted = {}
    if videos:
        tmp = target / ".extract_tmp_videos"
        for tar_path in sorted(source.glob("videos__*.tar")):
            rel = tar_path.name[: -len(".tar")].replace("__", "/")
            tmp.mkdir()
            with tarfile.open(tar_path) as archive:
                archive.extractall(tmp, filter="data")
            if not (tmp / rel).is_dir() or (target / rel).exists():
                print(f"{tar_path.name} 里没有 {rel}/，或目标已存在", file=sys.stderr)
                return 5
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp / rel), str(target / rel))
            shutil.rmtree(tmp)
            if not verify_existing:
                tar_path.unlink()
            extracted[rel] = len(list((target / rel).glob("*.mp4")))
            print(f"extracted {rel} mp4={extracted[rel]}", flush=True)

    (root / f"{preset['tag']}.SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / f"{preset['tag']}.SOURCE.json").write_text(json.dumps({
        "repo_id": preset["repo_id"], "repo_type": preset["repo_type"], "revision": info.sha,
        "endpoint": os.environ.get("HF_ENDPOINT", ""), "allow_patterns": list(preset["patterns"]),
        "files": len(wanted), "bytes": total, "lfs_files_checked": lfs_checked, "extracted_mp4": extracted,
        "via": "preexisting" if verify_existing else "download",
        "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"checked files={len(lines)} lfs_sha256={lfs_checked}", flush=True)
    print("DOWNLOAD_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
