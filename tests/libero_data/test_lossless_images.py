import tempfile
import unittest
from pathlib import Path

import numpy as np

from openwam.dataloader.libero_lossless_images import read_lossless_images


class ImageTests(unittest.TestCase):
    def test_scene_index_is_never_silently_replaced_after_io_error(self):
        from openwam.dataloader.libero_history import LiberoHistoryDataset
        ds = object.__new__(LiberoHistoryDataset)
        ds._lossless_image_transform = "rotate_180"
        calls = []
        def broken(index):
            calls.append(index)
            raise OSError("deliberate unreadable frame")
        ds._getitem_impl = broken
        with self.assertRaises(OSError):
            ds[9]
        self.assertEqual(calls, [9])

    def test_lossless_orientation_and_no_resize(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "images.npy"
            x = np.random.default_rng(19).integers(0, 256, (3, 128, 128, 3), dtype=np.uint8)
            np.save(path, x)
            for name, expected in (("identity", x), ("flip_ud", x[:, ::-1]),
                                   ("flip_lr", x[:, :, ::-1]), ("rotate_180", x[:, ::-1, ::-1])):
                result = read_lossless_images(path, [2, 0, 0], name)
                np.testing.assert_array_equal(result, expected[[2, 0, 0]])
                self.assertTrue(result.flags.c_contiguous)
            for idx in ([-1], [3]):
                with self.assertRaises(IndexError):
                    read_lossless_images(path, idx, "identity")

    def test_wrong_shape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.npy"
            np.save(path, np.zeros((1, 256, 256, 3), np.uint8))
            with self.assertRaises(ValueError):
                read_lossless_images(path, [0], "identity")


if __name__ == "__main__":
    unittest.main()
