"""Download and verify VLABench action arrays and metadata."""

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

from huggingface_hub import HfApi, snapshot_download

REPO_ID = "OpenWAM/VLABench"
REVISION = "2226766e28e424874f0541703d043fb66bebaede"
ALLOW_PATTERNS = ("data.tar", "meta/*", "README.md", "eval.yaml")
MAX_EXPECTED_BYTES = 200 * 1024**2


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    data_root = Path(os.environ["AG_DATA"])
    target = data_root / "vlabench-openwam"
    if target.exists():
        print(f"目标已存在，不覆盖：{target}", file=sys.stderr)
        return 3
    info = HfApi().dataset_info(REPO_ID, revision=REVISION, files_metadata=True)
    wanted = [s for s in info.siblings or [] if any(fnmatch(s.rfilename, p) for p in ALLOW_PATTERNS)]
    total = sum(s.size or 0 for s in wanted)
    print(f"repo={REPO_ID} revision={info.sha} files={len(wanted)} bytes={total}", flush=True)
    if info.sha != REVISION or not any(s.rfilename == "data.tar" for s in wanted):
        print("revision 不符或缺 data.tar，停止。", file=sys.stderr)
        return 4
    if total > MAX_EXPECTED_BYTES:
        print(f"大小超出预期（{total} 字节），停止。", file=sys.stderr)
        return 4

    snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=REVISION, local_dir=str(target),
                      allow_patterns=list(ALLOW_PATTERNS), max_workers=4)
    bad, lfs_checked, lines = 0, 0, []
    for sibling in sorted(wanted, key=lambda s: s.rfilename):
        path = target / sibling.rfilename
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
    if bad:
        print(f"校验失败 problems={bad}", file=sys.stderr)
        return 5

    tmp = target / ".extract_tmp"
    tmp.mkdir()
    with tarfile.open(target / "data.tar") as archive:
        archive.extractall(tmp, filter="data")
    if not (tmp / "data").is_dir():
        print("data.tar 里没有 data/ 目录", file=sys.stderr)
        return 5
    shutil.move(str(tmp / "data"), str(target / "data"))
    shutil.rmtree(tmp)
    (target / "data.tar").unlink()
    shards = len(list((target / "data").glob("chunk-*/file-*.parquet")))

    (data_root / "vlabench-openwam.SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data_root / "vlabench-openwam.SOURCE.json").write_text(json.dumps({
        "repo_id": REPO_ID, "repo_type": "dataset", "revision": info.sha, "license": "mit (Hub card)",
        "endpoint": os.environ.get("HF_ENDPOINT", ""), "allow_patterns": list(ALLOW_PATTERNS),
        "videos_downloaded": False, "files": len(wanted), "bytes": total, "lfs_files_checked": lfs_checked,
        "parquet_shards": shards, "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"checked files={len(lines)} lfs_sha256={lfs_checked} shards={shards}", flush=True)
    print("DOWNLOAD_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
