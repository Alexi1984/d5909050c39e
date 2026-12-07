"""Subset rebuilding, immutable-source and frozen-default regression oracles."""
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts.server.libero_data import finalize
from scripts.server.libero_data.format import CAMERAS, encode_action, encode_state, write_json
from scripts.server.libero_data.window_scene import WindowSceneIndex


def export_fixture(root):
    (root / "meta").mkdir(parents=True)
    (root / "scene").mkdir()
    episodes = []
    for i, n in enumerate((4, 6, 5, 3)):
        raw = np.arange(n * 7).reshape(n, 7) / 100
        state = encode_state(np.arange(n * 3).reshape(n, 3) / 100,
                             raw[:, 3:6], np.tile([.02, -.02], (n, 1)))
        np.savez(root / f"scene/{i}.npz", action=encode_action(raw), observation_state=state,
                 done=np.zeros(n), reward=np.ones(n), sim_state=np.arange(n * 5).reshape(n, 5),
                 eef_position=state[:, :3], eef_rotation=np.tile(np.eye(3), (n, 1, 1)),
                 recorded_eef_position=np.zeros((n + 1, 3)), recorded_eef_rotation=np.tile(np.eye(3), (n + 1, 1, 1)),
                 gripper_qpos=np.zeros((n, 2)), object_names=np.array(["object"]),
                 object_position_quaternion_wxyz=np.zeros((n, 1, 7)), held_mask=np.zeros((n, 1), bool),
                 observation_frame=np.arange(n), action_frame=np.arange(1, n + 1), sim_state_frame=np.arange(1, n + 1))
        for cam in CAMERAS:
            folder = root / "images" / cam / "chunk-000"
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f"file-{i:03d}.npy", np.full((n, 128, 128, 3), i, np.uint8))
        episodes.append(dict(episode_index=i, length=n, task_index=0, prompt="test task", suite="test",
                             task="task", demo=f"demo_{i}", sidecar=f"scene/{i}.npz", model_xml="scene/model.xml",
                             image_chunk_index=0, image_file_index=i, **{"data/chunk_index": 0, "data/file_index": 0}))
    write_json(root / "meta/scene_index.json", {"complete": True, "episodes": episodes})
    write_json(root / "meta/source.json", {"raw_render_to_stored": "identity"})
    write_json(root / "meta/task-000.json", episodes)
    return root


def invoke(module, root, run, *extra):
    (run / "outputs").mkdir(parents=True)
    with patch.dict(os.environ, AG_RUN_DIR=str(run)), patch("sys.argv", ["finalize.py", str(root), *map(str, extra)]):
        module.main()


def test_default_matches_frozen_finalizer(tmp_path):
    baseline_path = os.environ["L3_BASELINE_FINALIZE"]
    spec = importlib.util.spec_from_file_location("_l3_frozen_finalize", baseline_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    a, b = [export_fixture(tmp_path / name) for name in ("old", "new")]
    invoke(old, a, tmp_path / "a/run")
    invoke(finalize, b, tmp_path / "b/run")
    # Every data/metadata byte is identical except dataset-path provenance
    # inside the history stats and its resulting READY hash.
    files = [p.relative_to(a) for p in a.rglob("*") if p.is_file()]
    for name in files:
        if str(name) not in ("meta/libero_history_normalization_stats.npy", "meta/READY.json"):
            assert (a / name).read_bytes() == (b / name).read_bytes(), name
    x, y = [np.load(r / "meta/libero_history_normalization_stats.npy", allow_pickle=True).item() for r in (a, b)]
    for key in x:
        for field in x[key]:
            if field in ("dataset_dir", "source_stats_path"):
                assert x[key][field].replace(str(a), str(b)) == y[key][field]
            else:
                np.testing.assert_array_equal(x[key][field], y[key][field])
    x, y = [json.loads((r / "meta/READY.json").read_text()) for r in (a, b)]
    x.pop("history_stats_sha256")
    y.pop("history_stats_sha256")
    assert x == y


def test_exclude_rebuilds_rows_stats_and_l5_indices(tmp_path):
    old = export_fixture(tmp_path / "old")
    invoke(finalize, old, tmp_path / "before/run")
    before = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    new = tmp_path / "filtered"
    invoke(finalize, new, tmp_path / "after/run", "--source", old, "--exclude", 1)
    for directory in ("images", "scene"):
        assert (new / directory).is_symlink()
        assert (new / directory).resolve() == old / directory
    assert before == {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    eps = json.loads((new / "meta/scene_index.json").read_text())["episodes"]
    assert [e["episode_index"] for e in eps] == [0, 1, 2]
    assert [e["original_episode_index"] for e in eps] == [0, 2, 3]
    assert json.loads((new / "meta/task-000.json").read_text()) == eps
    rows = pd.read_parquet(new / "data/chunk-000/file-000.parquet")
    assert rows["index"].tolist() == list(range(12))
    assert rows["original_episode_index"].tolist() == [0] * 4 + [2] * 5 + [3] * 3
    source_rows = pd.read_parquet(old / "data/chunk-000/file-000.parquet")
    for e in eps:
        actual = rows[rows.episode_index == e["episode_index"]]
        expected = source_rows[source_rows.episode_index == e["original_episode_index"]]
        for key in expected.columns.difference(["episode_index", "index"]):
            np.testing.assert_array_equal(np.stack(actual[key]), np.stack(expected[key]))
    stats = np.load(new / "meta/libero_normalization_stats.npy", allow_pickle=True).item()
    assert stats["eef"]["count"] == [12]  # val remains in statistics
    ix = WindowSceneIndex(new)
    assert len(ix) == 7
    assert ix.load(3)["original_episode_index"] == 2
    np.testing.assert_array_equal(ix.load(3)["sim_state"], WindowSceneIndex(old).load(8)["sim_state"])
    assert len(WindowSceneIndex(new, val_ratio=0)) == 9
    val = WindowSceneIndex(new, split="val")
    assert len(val) == 2 and val.load(0)["original_episode_index"] == 3


@pytest.mark.parametrize("excluded", [[99], [1, 1], [0, 1, 2, 3]])
def test_invalid_exclusion_creates_nothing(tmp_path, excluded):
    old = export_fixture(tmp_path / "old")
    invoke(finalize, old, tmp_path / "before/run")
    new = tmp_path / "new"
    with pytest.raises(ValueError):
        finalize.prepare_filtered_root(new, old, excluded)
    assert not new.exists()


def test_existing_destination_is_never_overwritten(tmp_path):
    old = export_fixture(tmp_path / "old")
    invoke(finalize, old, tmp_path / "before/run")
    new = tmp_path / "new"
    new.mkdir()
    (new / "sentinel").write_bytes(b"unchanged")
    with pytest.raises(FileExistsError):
        finalize.prepare_filtered_root(new, old, [1])
    assert (new / "sentinel").read_bytes() == b"unchanged"
