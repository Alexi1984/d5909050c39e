"""Download and checksum the Robomimic low-dimensional data."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

COMMIT = "74fa018461f479cd9fd15b924a16103012096203"
BASE = "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/{}/v1.5".format(COMMIT)
FILES = {
    "lift/ph": (21084088, "2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540"),
    "lift/mh": (50689696, "d8bc0de2ca48d0b834ab36561182182d101f4e84bfcec365291ec7acf12124dd"),
    "can/ph": (46889752, "3f2eb92e0a5025d0095e866ac16cc8092d6a762abe27dec90dbaff9027282962"),
    "can/mh": (112792088, "c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7"),
    "square/ph": (51145256, "45d8cabb6d57a4c03e839aa5e4b3e58fb60fe8bd20e1951fec563a2abfd14951"),
    "square/mh": (123300120, "da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d"),
    "transport/ph": (303187328, "260515618f4c8b660e54171497ecceb08c7c6463691a9ce862b158bcacd950b4"),
    "transport/mh": (621187696, "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347"),
    "tool_hang/ph": (198601752, "c5cb01b119a109a3d4842ca515906e86f1f35a8ee1a333d22b3503c1a513a8f4"),
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    data_root = Path(os.environ["AG_DATA"])
    target = data_root / "robomimic-lowdim"
    if target.exists():
        print(f"目标已存在，不覆盖：{target}", file=sys.stderr)
        return 3
    lines = []
    for name, (size, expected) in FILES.items():
        destination = target / name / "low_dim_v15.hdf5"
        destination.parent.mkdir(parents=True)
        partial = destination.with_suffix(".part")
        subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-all-errors", "-m", "1800", "-o", str(partial),
                        f"{BASE}/{name}/low_dim_v15.hdf5"], check=True)
        actual = sha256_of(partial)
        if partial.stat().st_size != size or actual != expected:
            print(f"校验失败：{name} 大小 {partial.stat().st_size}（应为 {size}），SHA-256 {actual}", file=sys.stderr)
            return 5
        partial.rename(destination)
        lines.append(f"{actual}  {name}/low_dim_v15.hdf5")
        print(f"ok {name} {size}", flush=True)

    (data_root / "robomimic-lowdim.SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data_root / "robomimic-lowdim.SOURCE.json").write_text(json.dumps({
        "repo_id": "robomimic/robomimic_datasets", "repo_type": "dataset", "revision": COMMIT,
        "endpoint": "https://huggingface.co", "path_pattern": "v1.5/<task>/<ph|mh>/low_dim_v15.hdf5", "images_downloaded": False,
        "files": len(FILES), "bytes": sum(size for size, _ in FILES.values()),
        "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"checked files={len(lines)}", flush=True)
    print("DOWNLOAD_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
