"""Install the pinned LIBERO platform on the server, checking each Git blob."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import fcntl
import gzip
from http.client import HTTPException
import json
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import NamedTemporaryFile
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from scripts.server.safelibero.download import blob_hash

REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
REPO = "Lifelong-Robot-Learning/LIBERO"


def fetch_file(entry, staging):
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts or entry["mode"] != "100644":
        raise ValueError(f"Unexpected tree entry {entry}")
    path = staging / relative
    if path.is_file():
        if blob_hash(path.read_bytes()) != entry["sha"]:
            raise ValueError(f"Staged file differs from upstream: {path}")
        return
    name = quote(entry["path"])
    urls = [f"https://raw.githubusercontent.com/{REPO}/{REVISION}/{name}",
            f"https://cdn.jsdelivr.net/gh/{REPO}@{REVISION}/{name}"]
    for attempt in range(6):
        try:
            with urlopen(urls[attempt % 2], timeout=45) as response:
                data = response.read(entry["size"] + 1)
            if len(data) != entry["size"] or blob_hash(data) != entry["sha"]:
                raise ValueError(f"Incomplete or mismatched blob: {path}")
            break
        except (OSError, ValueError, HTTPException) as error:
            if attempt == 5:
                raise
            print(f"Retry {relative}: {error}", flush=True)
            time.sleep(attempt + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as out:
        out.write(data)
        out.flush()
        os.link(out.name, path)


def unpack_verified(archive, files, staging):
    expected = {entry["path"]: entry for entry in files}
    prefix = f"LIBERO-{REVISION}/"
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if member.isdir():
                continue
            name = member.name.removeprefix(prefix)
            entry = expected.pop(name, None)
            if not member.name.startswith(prefix) or not member.isfile() or not entry or member.size != entry["size"]:
                raise ValueError(f"Unexpected archive entry: {member.name}")
            data = source.extractfile(member).read()
            if blob_hash(data) != entry["sha"]:
                raise ValueError(f"Wrong Git blob: {name}")
            path = staging / name
            if path.exists():
                if blob_hash(path.read_bytes()) != entry["sha"]:
                    raise ValueError(f"Wrong staged blob: {name}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent) as out:
                    out.write(data)
                    out.flush()
                    os.link(out.name, path)
    if expected:
        raise ValueError(f"Missing {len(expected)} upstream files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Verify a server-side tarball against the pinned Git tree")
    args = parser.parse_args()
    parent = Path(os.environ["AG_WORKSPACES"]) / "third_party"
    destination = parent / "LIBERO"
    staging = parent / f".libero-blobs-{REVISION}"
    with (parent / ".libero-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staging.mkdir(exist_ok=True)
        request = Request(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1",
                          headers={"Accept-Encoding": "gzip"})
        with urlopen(request, timeout=45) as response:
            raw = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
        tree = json.loads(raw)
        files = [e for e in tree["tree"] if e["type"] == "blob"]
        if tree["sha"] != REVISION or tree["truncated"] or len(files) != 1116:
            raise ValueError("Incomplete or unexpected pinned upstream tree")
        evidence = Path(os.environ["AG_RUN_DIR"]) / "outputs"
        (evidence / "tree.json").write_bytes(raw)
        if args.archive:
            unpack_verified(args.archive, files, staging)
        else:
            with ThreadPoolExecutor(max_workers=20) as pool:
                pending = [pool.submit(fetch_file, entry, staging) for entry in files]
                for count, future in enumerate(as_completed(pending), 1):
                    future.result()
                    if count % 50 == 0:
                        print("Verified", count, "of", len(files), flush=True)
        patch = Path("third_party/OpenWAM/benchmarks/libero/patches/libero-pytorch-load.patch").resolve()
        subprocess.run(["patch", "--batch", "-p1", "-i", str(patch)], cwd=staging, check=True)
        staging.rename(destination)
        print("Installed", len(files), "verified upstream blobs and OpenWAM patch", flush=True)


if __name__ == "__main__":
    main()
