"""Read-only admission checks, run on the server through launch_run.sh."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np


MODULE = Path(__file__).resolve().parents[2] / "scripts/server/libero_data/preflight.py"
SPEC = importlib.util.spec_from_file_location("libero_data_preflight", MODULE)
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


class PreflightTests(unittest.TestCase):
    def test_official_headers_and_bytes_without_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "task_demo.hdf5"
            with h5py.File(path, "w") as handle:
                data = handle.create_group("data")
                data.attrs["env_args"] = json.dumps({"env_kwargs": {"control_freq": 20}})
                data.attrs["problem_info"] = json.dumps({"language_instruction": "test task"})
                demo = data.create_group("demo_0")
                demo.create_dataset("actions", data=np.zeros((3, 7), dtype=np.float64))
                demo.create_dataset("states", data=np.zeros((3, 12), dtype=np.float64))
                demo.create_dataset("obs/agentview_rgb", shape=(3, 128, 128, 3), dtype="u1")
                demo.create_dataset("obs/eye_in_hand_rgb", shape=(3, 128, 128, 3), dtype="u1")
            before = path.read_bytes()
            item = preflight.inspect_hdf5(path)
            self.assertEqual(item["frames"], 3)
            self.assertEqual(item["demos"], 1)
            self.assertEqual(item["uncompressed_image_bytes"], 3 * 2 * 128 * 128 * 3)
            self.assertEqual(item["sim_state_bytes"], 3 * 12 * 8)
            self.assertEqual(item["control_freq"], 20)
            self.assertEqual(item["demo_records"][0]["image_shapes"]["obs/agentview_rgb"], [128, 128, 3])
            self.assertEqual(path.read_bytes(), before)

    def test_resolution_mismatch_is_blocking(self):
        blockers = preflight.image_blockers({(128, 128, 3)}, {(256, 256, 3)})
        self.assertTrue(any("resolution_or_channels" in item for item in blockers))

    def test_matching_shape_does_not_certify_the_conversion_chain(self):
        blockers = preflight.image_blockers({(256, 256, 3)}, {(256, 256, 3)})
        self.assertEqual(blockers, ["conversion_chain_and_pixel_alignment_not_certified"])

    def test_missing_images_fail_closed(self):
        blockers = preflight.image_blockers(set(), {(256, 256, 3)})
        self.assertIn("missing_image_streams", blockers)

    @patch.dict("os.environ", {"FLOW_MAX_OUTPUT_BYTES": "12", "FLOW_MIN_FREE_BYTES": "8"})
    def test_configured_space_limits(self):
        self.assertEqual(preflight.budget_blockers(12, 20), [])
        self.assertIn("output_exceeds_limit", preflight.budget_blockers(13, 30))
        self.assertIn("insufficient_free_space", preflight.budget_blockers(1, 8))

    def test_evidence_cannot_overwrite_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            preflight.write_json(path, {"first": 1})
            with self.assertRaises(FileExistsError):
                preflight.write_json(path, {"second": 2})
            self.assertEqual(json.loads(path.read_text()), {"first": 1})

    def test_do_not_follow_dataset_symlinks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "external.hdf5"
            target.write_bytes(b"not a dataset")
            link = root / "linked.hdf5"
            link.symlink_to(target)
            with self.assertRaises(ValueError):
                preflight.inspect_hdf5(link)


if __name__ == "__main__":
    unittest.main()
