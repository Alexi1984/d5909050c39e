"""Check time uniqueness of the existing 40 pairs, without repeating decoding."""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

from openwam.dataloader.libero_history import LiberoHistoryDataset
from scripts.server.libero_data.compare_old import matching_frame_bounds
from scripts.server.libero_data.format import encode_action, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    old = LiberoHistoryDataset(str(Path(os.environ["AG_DATA"]) / "libero-openwam"),
        val_ratio=0, history_rotation_scale="command_range", history_stats_path=out / "old_stats.npy")
    episodes = {e["episode_index"]: e for e in json.loads((args.dataset / "meta/scene_index.json").read_text())["episodes"]}
    pairs = json.loads(args.pairs.read_text())["records"]
    records = []
    for pair in pairs:
        row = old._eps_df.loc[old._eps_df["episode_index"] == pair["old_episode_index"]].iloc[0]
        table = old._load_data_table(int(row["data/chunk_index"]), int(row["data/file_index"]))
        commands = old._raw_action_eef10(table.slice(int(row["_data_row_offset"]), int(row["length"])).to_pandas())
        episode = episodes[pair["new_episode_index"]]
        with h5py.File(episode["official_hdf5"], "r") as h:
            raw = encode_action(h["data"][episode["demo"]]["actions"][()])
        first, last = matching_frame_bounds(commands, raw)
        np.testing.assert_array_equal(first, pair["official_action_frames_for_all_old_rows"])
        samples = np.array([p["old_frame"] for p in pair["pixel_comparison"]])
        ambiguous = np.flatnonzero(first != last)
        sampled_ambiguous = samples[first[samples] != last[samples]]
        records.append({"suite": pair["suite"], "task": pair["task"],
            "old_episode_index": pair["old_episode_index"], "official_demo": pair["official_demo"],
            "rows": len(commands), "ambiguous_rows": ambiguous.tolist(),
            "earliest_frames": first[ambiguous].tolist(), "latest_frames": last[ambiguous].tolist(),
            "sampled_rows": samples.tolist(), "sampled_ambiguous_rows": sampled_ambiguous.tolist()})
    result = {"run_id": Path(os.environ["AG_RUN_DIR"]).name, "pairs_path": str(args.pairs),
        "records": records, "all_sampled_times_unique": not any(e["sampled_ambiguous_rows"] for e in records)}
    write_json(out / "pair_time_uniqueness.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))
    if not result["all_sampled_times_unique"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
