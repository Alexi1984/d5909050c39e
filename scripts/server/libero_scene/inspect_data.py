"""Inventory every HDF5 dataset/attribute without reading the image arrays."""
import h5py
import numpy as np
from common import ROOT, OUT, SUITES, attrs, demos, write_json


def main():
    result = {"suites": {}, "files": []}
    for suite in SUITES:
        paths = sorted((ROOT / suite).glob("*.hdf5"))
        assert len(paths) == 10, (suite, len(paths))
        counts = {"files": len(paths), "demos": 0, "frames": 0, "a2a_pairs_with_edge_padding": 0,
                  "pairs_with_full_8_past_8_future": 0}
        for path in paths:
            with h5py.File(path, "r") as handle:
                data = handle["data"]
                item = {"path": str(path), "root_keys": list(handle), "root_attrs": attrs(handle),
                        "data_attrs": attrs(data), "demos": []}
                for name in demos(data):
                    group = data[name]
                    keys = {}
                    group.visititems(lambda key, obj: keys.update({key: {"shape": list(obj.shape), "dtype": str(obj.dtype)}})
                                     if isinstance(obj, h5py.Dataset) else None)
                    n = len(group["actions"])
                    assert n == len(group["states"])
                    item["demos"].append({"name": name, "keys": keys, "attrs": attrs(group),
                                           "init_state_equals_first_state": bool(np.array_equal(group.attrs["init_state"], group["states"][0]))})
                    counts["demos"] += 1
                    counts["frames"] += n
                    counts["a2a_pairs_with_edge_padding"] += n - 1
                    counts["pairs_with_full_8_past_8_future"] += max(0, n - 15)
                result["files"].append(item)
        result["suites"][suite] = counts
        print(suite, counts, flush=True)
    write_json(OUT / "structure.json", result)


if __name__ == "__main__":
    main()
