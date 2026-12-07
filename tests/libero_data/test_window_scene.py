"""Boundary and split oracles, independent of the OpenWAM implementation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.server.libero_data.window_scene import WindowSceneIndex, load_window_scene


class WindowSceneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "meta").mkdir()
        (self.root / "scene").mkdir()
        episodes = []
        for i, length in enumerate((4, 6, 3)):
            np.savez(self.root / "scene" / f"{i}.npz", sim_state=np.arange(length * 5).reshape(length, 5),
                     eef_position=np.tile(np.arange(length)[:, None], (1, 3)),
                     eef_rotation=np.tile(np.eye(3), (length, 1, 1)),
                     recorded_eef_position=np.tile(np.arange(length + 1)[:, None], (1, 3)),
                     recorded_eef_rotation=np.tile(np.eye(3), (length + 1, 1, 1)),
                     object_names=np.array(["a"]), object_position_quaternion_wxyz=np.zeros((length, 1, 7)),
                     held_mask=np.zeros((length, 1), bool), gripper_qpos=np.zeros((length, 2)),
                     observation_frame=np.arange(length), action_frame=np.arange(1, length + 1),
                     sim_state_frame=np.arange(1, length + 1))
            episodes.append(dict(episode_index=i, length=length, suite="test", task="task", official_hdf5="x.hdf5",
                                 demo=f"demo_{i}", sidecar=f"scene/{i}.npz", model_xml="scene/a.xml"))
        (self.root / "meta/scene_index.json").write_text(json.dumps({"episodes": episodes, "complete": True}))
        (self.root / "meta/info.json").write_text(json.dumps({"splits": {"train": "0:3", "val": "2:3"}}))

    def tearDown(self):
        self.temp.cleanup()

    def test_all_window_indices_and_holdout(self):
        ix = WindowSceneIndex(self.root)
        self.assertEqual(len(ix), 8)
        expected = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]
        self.assertEqual([(ix.locate(w)[0]["episode_index"], ix.locate(w)[1]) for w in range(len(ix))], expected)
        self.assertEqual(len(WindowSceneIndex(self.root, val_ratio=0)), 10)
        val = WindowSceneIndex(self.root, split="val")
        self.assertEqual(len(val), 2)
        self.assertEqual(val.locate(0)[0]["episode_index"], 2)
        for bad in (-1, 8):
            with self.assertRaises(IndexError):
                ix.locate(bad)

    def test_first_and_last_current_and_future_provenance(self):
        a = load_window_scene(self.root, 0)
        self.assertEqual((a["observation_frame"], a["action_frame"], a["sim_state_frame"]), (0, 1, 1))
        np.testing.assert_array_equal(a["sim_state"], np.arange(5))
        np.testing.assert_array_equal(a["future_observation_frames"], [1, 2, 3, 4, 4, 4, 4, 4])
        np.testing.assert_array_equal(a["future_valid"], [1, 1, 1, 1, 0, 0, 0, 0])
        last = load_window_scene(self.root, 7)
        self.assertEqual((last["episode_index"], last["current_frame"]), (1, 4))
        np.testing.assert_array_equal(last["future_observation_frames"], [5, 6, 6, 6, 6, 6, 6, 6])
        np.testing.assert_array_equal(last["future_valid"], [1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(last["future_sim_state_available"], [1, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(last["future_restored_eef_position"][0], [5, 5, 5])
        self.assertTrue(np.isnan(last["future_restored_eef_position"][1:]).all())

    def test_incomplete_or_unrepresented_filter_fails(self):
        p = self.root / "meta/scene_index.json"
        data = json.loads(p.read_text())
        data["complete"] = False
        p.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            WindowSceneIndex(self.root)


if __name__ == "__main__":
    unittest.main()
