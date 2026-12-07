import unittest
import numpy as np
from scripts.server.libero_data.compare_old import match_subsequence, matching_frame_bounds


class PairingTests(unittest.TestCase):
    def test_removed_frames_do_not_shift_matching_time(self):
        raw = np.arange(30, dtype=float).reshape(10, 3)
        keep = [1, 3, 4, 7, 8]
        np.testing.assert_array_equal(match_subsequence(raw[keep], raw), keep)
        self.assertIsNone(match_subsequence(raw[[3, 2]], raw))
        wrong = raw[keep].copy()
        wrong[-1, 0] += .001
        self.assertIsNone(match_subsequence(wrong, raw))

    def test_repeated_commands_distinguish_demo_and_time_uniqueness(self):
        raw = np.array([[0.], [1.], [1.], [2.]])
        needle = np.array([[0.], [1.], [2.]])
        first, last = matching_frame_bounds(needle, raw)
        np.testing.assert_array_equal(first, [0, 1, 3])
        np.testing.assert_array_equal(last, [0, 2, 3])
        # Consuming both repeated commands fixes every frame despite equality.
        first, last = matching_frame_bounds(raw, raw)
        np.testing.assert_array_equal(first, np.arange(4))
        np.testing.assert_array_equal(last, np.arange(4))
        self.assertIsNone(matching_frame_bounds(np.array([[3.]]), raw))


if __name__ == "__main__":
    unittest.main()
