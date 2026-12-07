"""Download the pinned official LIBERO suites and verify their checksums."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from f7vt25v5.resources import storage_blockers
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import threading

REPO = "yifengzhu-hf/LIBERO-datasets"
ENDPOINT = "https://huggingface.co"
REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = Path(os.environ["AG_DATA"]) / "libero-official-hdf5"
    outputs = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    request = urllib.request.Request(f"{ENDPOINT}/api/datasets/{REPO}/revision/{REVISION}?blobs=true")
    with urllib.request.urlopen(request, timeout=60) as response:
        info = json.load(response)
    write_json(outputs / "hub_metadata.json", info)
    if info["sha"] != REVISION:
        raise RuntimeError(f"Expected dataset revision {REVISION}, got {info['sha']}")
    if info.get("gated") or info.get("private"):
        raise RuntimeError("GATED_OR_PRIVATE: stop; no login or license acceptance attempted")
    files = sorted((f for f in info["siblings"] if f["rfilename"].split("/")[0] in SUITES),
                   key=lambda f: (SUITES.index(f["rfilename"].split("/")[0]), f["rfilename"]))
    assert len(files) == 40, f"Unexpected file count: {len(files)}"
    assert all(f["rfilename"].endswith(".hdf5") and f.get("lfs", {}).get("sha256") for f in files)
    total = sum(f["size"] for f in files)
    free_before = shutil.disk_usage(root.parent).free
    if storage_blockers(total, free_before):
        raise ValueError("Insufficient storage for download")
    source = dict(repo_id=REPO, repo_type="dataset", revision=info["sha"], endpoint=ENDPOINT,
                  source_url=f"https://huggingface.co/datasets/{REPO}",
                  suites=SUITES, files=files, total_bytes=total, free_before=free_before,
                  license_metadata=info.get("cardData", {}).get("license"),
                  gated=info.get("gated"), credentials_used=False)
    write_json(outputs / "download_plan.json", source)
    print(json.dumps({k: v for k, v in source.items() if k != "files"}), flush=True)
    root.mkdir(exist_ok=True)
    for suite in SUITES:
        (root / suite).mkdir(exist_ok=True)
    started = time.monotonic()
    staging = outputs / "download_staging"
    staging.mkdir()
    cancelled = threading.Event()

    def fetch(item):
        if cancelled.is_set():
            raise RuntimeError("Download cancelled after another file failed")
        path = root / item["rfilename"]
        expected = item["lfs"]["sha256"]
        if not path.exists():
            url = f"{ENDPOINT}/datasets/{REPO}/resolve/{info['sha']}/{item['rfilename']}"
            partial = staging / path.name
            print(f"FETCH {item['rfilename']} bytes={item['size']}", flush=True)
            try:
                with urllib.request.urlopen(url, timeout=120) as response, partial.open("xb") as out:
                    if "text/html" in response.headers.get("Content-Type", ""):
                        raise RuntimeError("Unexpected HTML; possible login/license page; stopping")
                    while not cancelled.is_set():
                        chunk = response.read(8 * 1024**2)
                        if not chunk:
                            break
                        out.write(chunk)
                    if cancelled.is_set():
                        raise RuntimeError("Cancelled; incomplete staging file preserved")
            except Exception:
                cancelled.set()
                raise
            if partial.stat().st_size != item["size"] or sha256(partial) != expected:
                raise RuntimeError(f"CHECKSUM_OR_SIZE_MISMATCH: {partial}; preserved")
            # Hard link publishes verified bytes without replacing anything. The
            # run retains its staging link; this consumes no duplicate disk space.
            os.link(partial, path)
        actual = sha256(path)
        if path.stat().st_size != item["size"] or actual != expected:
            raise RuntimeError(f"CHECKSUM_OR_SIZE_MISMATCH: {path}; preserved, not overwritten")
        print(f"VERIFIED {item['rfilename']} {path.stat().st_size} {actual}", flush=True)
        return f"{actual}  {item['rfilename']}"

    # Public/gated metadata is checked before these eight anonymous requests.
    # Any request failure cancels the batch; there is no login/acceptance fallback.
    # An interrupted staging file is preserved; a new run uses a new staging path.
    with ThreadPoolExecutor(max_workers=8) as pool:
        lines = list(pool.map(fetch, files))
    source.update(lfs_sha256_checked=len(lines), lfs_sha256_mismatches=0,
                  downloaded_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  elapsed_seconds=time.monotonic() - started,
                  free_after=shutil.disk_usage(root).free)
    with (root / "SHA256SUMS").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    write_json(root / "SOURCE.json", source)
    write_json(outputs / "download_result.json", source)
    print(f"DOWNLOAD_OK files={len(lines)} bytes={total} seconds={source['elapsed_seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()
