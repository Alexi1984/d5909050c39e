"""Fetch the pinned OpenWAM LIBERO dataset and verify each file against Hub metadata."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO_ID = "OpenWAM/LIBERO"
MAX_EXPECTED_BYTES = 5 * 1024**3


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    data_root = Path(os.environ["AG_DATA"])
    target = data_root / "libero-openwam"
    info = HfApi().dataset_info(REPO_ID, files_metadata=True)
    siblings = list(info.siblings or [])
    total = sum(s.size or 0 for s in siblings)
    print(f"repo={REPO_ID} revision={info.sha} files={len(siblings)} bytes={total}", flush=True)
    if total > MAX_EXPECTED_BYTES:
        print(f"大小超出预期（{total} 字节），停止。", file=sys.stderr)
        return 4

    started = time.monotonic()
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=info.sha, local_dir=str(target), max_workers=8)
    elapsed = time.monotonic() - started
    print(f"downloaded in {elapsed:.1f}s", flush=True)

    bad = 0
    lfs_checked = 0
    lines = []
    for sibling in sorted(siblings, key=lambda s: s.rfilename):
        path = target / sibling.rfilename
        if not path.is_file():
            print(f"缺文件：{sibling.rfilename}", file=sys.stderr)
            bad += 1
            continue
        actual_sha = sha256_of(path)
        lines.append(f"{actual_sha}  {sibling.rfilename}")
        if sibling.size is not None and path.stat().st_size != sibling.size:
            print(f"大小不符：{sibling.rfilename}", file=sys.stderr)
            bad += 1
        lfs = sibling.lfs
        if lfs is not None:
            lfs_checked += 1
            if lfs.sha256 != actual_sha:
                print(f"SHA-256 不符：{sibling.rfilename}", file=sys.stderr)
                bad += 1

    (data_root / "libero-openwam.SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data_root / "libero-openwam.SOURCE.json").write_text(
        json.dumps(
            {
                "repo_id": REPO_ID,
                "repo_type": "dataset",
                "revision": info.sha,
                "endpoint": os.environ.get("HF_ENDPOINT", ""),
                "files": len(siblings),
                "bytes": total,
                "lfs_files_checked": lfs_checked,
                "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"checked files={len(lines)} lfs_sha256={lfs_checked} problems={bad}", flush=True)
    if bad:
        return 5
    print("DOWNLOAD_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
