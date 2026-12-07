"""Export the reference LIBERO Zarr arrays to NumPy and verify their contents."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import zarr
import numcodecs

EXPECTED = {
    "data/action": ((338575, 7), np.float32),
    "data/state": ((338575, 8), np.float32),
    "data/task_id": ((338575,), np.int64),
    "data/head_camera": ((338575, 3, 128, 128), np.uint8),
    "meta/episode_ends": ((2000,), np.int64),
    "meta/task_emb": ((40, 512), np.float32),
}
BLOCK = 10000  # 帧数；head_camera 每块约 490MB，zarr 块大小 100 帧的整数倍


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src, out, extra = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists():
        raise SystemExit(f"已存在：{out}")
    root = zarr.open(str(src), mode="r")
    arrays = {}
    for key, (shape, dtype) in EXPECTED.items():
        arr = root[key]
        if arr.shape != shape or arr.dtype != dtype:
            raise SystemExit(f"{key}: 期望 {shape} {dtype}，实际 {arr.shape} {arr.dtype}")
        arrays[key] = arr
    attrs = dict(root.attrs)
    if attrs.get("suite") != "libero_4suite" or len(attrs.get("task_instructions", [])) != 40:
        raise SystemExit(f"attrs 不符：suite={attrs.get('suite')}")
    ends = np.asarray(arrays["meta/episode_ends"])
    if ends[-1] != 338575 or np.any(np.diff(ends) <= 0):
        raise SystemExit("episode_ends 不单调或末尾不是 338575")

    out.mkdir(parents=True)
    (out / "data").mkdir()
    (out / "meta").mkdir()
    for key, arr in arrays.items():
        path = out / f"{key}.npy"
        dst = np.lib.format.open_memmap(path, mode="w+", dtype=arr.dtype, shape=arr.shape)
        n = arr.shape[0]
        step = BLOCK if arr.ndim > 1 else n
        for a in range(0, n, step):
            dst[a:a + step] = arr[a:a + step]
        dst.flush()
        del dst
        print(f"写出 {key} {arr.shape} {arr.dtype}", flush=True)

    # 逐块核对：重新以只读方式打开 npy，与 zarr 解码结果逐位比较。
    for key, arr in arrays.items():
        got = np.load(out / f"{key}.npy", mmap_mode="r")
        if got.shape != arr.shape or got.dtype != arr.dtype:
            raise SystemExit(f"{key}: 回读形状或类型不符")
        n = arr.shape[0]
        step = BLOCK if arr.ndim > 1 else n
        for a in range(0, n, step):
            if not np.array_equal(np.asarray(got[a:a + step]), arr[a:a + step]):
                raise SystemExit(f"{key}: 第 {a} 帧起的块与 zarr 不一致")
        print(f"核对 {key}：与 zarr 逐位相同", flush=True)

    (out / "meta/attrs.json").write_text(json.dumps(attrs, ensure_ascii=False, indent=2), encoding="utf-8")
    source = json.loads(extra.read_text(encoding="utf-8"))
    source.update({
        "zarr_path": str(src),
        "zarr_version": zarr.__version__,
        "numcodecs_version": numcodecs.__version__,
        "arrays": {
            key: {"shape": list(arr.shape), "dtype": str(arr.dtype), "chunks": list(arr.chunks),
                  "compressor": repr(arr.compressor)}
            for key, arr in arrays.items()
        },
        "not_exported": ["data/wrist_camera"],
        "verified": "every exported array equals the zarr decode (np.array_equal, blocks of 10000 rows)",
    })
    (out / "meta/source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    lines = [f"{sha256(p)}  {p.relative_to(out)}" for p in files]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("EXPORT_OK")


if __name__ == "__main__":
    main()
