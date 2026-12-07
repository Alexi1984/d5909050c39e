import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.server.libero_data.format import aligned_rows, encode_action, encode_state, save_npy, transform_image


class FormatTests(unittest.TestCase):
    def test_temporal_alignment_and_only_two_unpaired_fields(self):
        d = {"actions": np.arange(42, dtype=float).reshape(6, 7) / 100,
             "obs/ee_pos": np.arange(18).reshape(6, 3), "obs/ee_ori": np.zeros((6, 3)),
             "obs/gripper_states": np.tile([.04, -.04], (6, 1))}
        state, action = aligned_rows(d)
        np.testing.assert_array_equal(state[:, :3], d["obs/ee_pos"][:-1])
        np.testing.assert_array_equal(action[:, :3], d["actions"][1:, :3].astype(np.float32))
        self.assertEqual(len(state), 5)
        self.assertEqual(len(action) - 1, 4)  # existing L-1 history windows

    def test_rot6d_columns_and_gripper_oracle(self):
        a = np.zeros((1, 7))
        a[0, 5:] = [np.pi / 2, 1]
        np.testing.assert_allclose(encode_action(a)[0], [0, 0, 0, 0, 1, 0, -1, 0, 0, -1], atol=1e-7)
        s = encode_state(np.zeros((3, 3)), np.zeros((3, 3)), np.array([[0, 0], [.02, -.02], [.04, -.04]]))
        np.testing.assert_array_equal(s[:, -1], [-1, 0, 1])

    def test_flips_are_involutions_and_preserve_channels(self):
        x = np.arange(2 * 3 * 3).reshape(2, 3, 3)
        for name in ("identity", "flip_ud", "flip_lr", "rotate_180"):
            np.testing.assert_array_equal(transform_image(transform_image(x, name), name), x)
        np.testing.assert_array_equal(transform_image(x, "rotate_180")[0, 0], x[-1, -1])

    def test_never_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.npy"
            save_npy(p, np.arange(3))
            original = p.read_bytes()
            with self.assertRaises(FileExistsError):
                save_npy(p, np.arange(7))
            self.assertEqual(p.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
