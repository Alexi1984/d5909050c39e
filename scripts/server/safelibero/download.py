"""Fetch the SafeLIBERO benchmark files and verify the pinned revision."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from f7vt25v5.resources import storage_blockers
from urllib.parse import quote
from urllib.request import Request, urlopen

REV = "ce5683c069983baef4e66025aef9da30d9d67ca2"
BASE = f"https://raw.githubusercontent.com/THU-RCSCT/vlsa-aegis/{REV}/"


def fetch(url):
    for attempt in range(4):
        try:
            request = Request(url, headers={"Accept-Encoding": "gzip"})
            with urlopen(request, timeout=90) as f:
                data = f.read()
                return gzip.decompress(data) if f.headers.get("Content-Encoding") == "gzip" else data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def blob_hash(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def main():
    root = Path(os.environ["SAFELIBERO_INSTALL_ROOT"])
    original = Path(os.environ["AG_WORKSPACES"]) / "third_party/LIBERO"
    tree = json.loads(fetch(f"https://api.github.com/repos/THU-RCSCT/vlsa-aegis/git/trees/{REV}?recursive=1"))
    assert tree["sha"] == REV and not tree.get("truncated")
    files = [e for e in tree["tree"] if e["type"] == "blob" and
             (e["path"].startswith("safelibero/libero/libero/") or e["path"] in
              {"LICENSE", "README.md", "main/main_aegis.py", "safelibero/LICENSE", "safelibero/requirements.txt"})
             and not e["path"].endswith(".zip")]
    total = sum(e["size"] for e in files)
    if storage_blockers(total, shutil.disk_usage(root).free):
        raise ValueError("Insufficient storage for download")
    print("PLAN", len(files), total, flush=True)
    # Obstacle assets often rename identical LIBERO textures. Match bytes, not names.
    reusable = {}
    for candidate in (original / "libero/libero/assets").rglob("*"):
        if candidate.is_file():
            reusable[blob_hash(candidate.read_bytes())] = candidate

    def one(e):
        relative = Path(e["path"])
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate = original / relative.relative_to("safelibero") if relative.parts[0] == "safelibero" else None
        data, source = None, BASE + quote(str(relative))
        if path.exists():
            data, source = path.read_bytes(), "verified_previous_download"
            assert blob_hash(data) == e["sha"], f"Refuse to overwrite mismatched file: {path}"
        elif e["sha"] in reusable:
            candidate = reusable[e["sha"]]
        if candidate and candidate.is_file():
            raw = candidate.read_bytes()
            if blob_hash(raw) == e["sha"]:
                data, source = raw, str(candidate)
        if data is None:
            data = fetch(source)
        assert len(data) == e["size"] and blob_hash(data) == e["sha"], relative
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        return dict(path=str(relative), bytes=len(data), git_blob_sha1=e["sha"],
                    sha256=hashlib.sha256(data).hexdigest(), source=source)

    records = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, row in enumerate(pool.map(one, files)):
            records.append(row)
            if i % 100 == 0:
                print("FETCHED", i, flush=True)
    with (root / "SOURCE.json").open("x") as f:
        json.dump(dict(revision=REV, excluded="Redundant .zip archives; expanded files verified individually", files=records), f, indent=2)
    with (root / "COMMIT").open("x") as f:
        f.write(REV + "\n")
    print("VERIFIED", len(records), "download_bytes", sum(r["bytes"] for r in records if r["source"].startswith("https:")), flush=True)


if __name__ == "__main__":
    main()
