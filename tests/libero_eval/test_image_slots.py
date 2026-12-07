"""Payload compatibility and the official lossless image contract."""
import base64
import importlib.util
import io
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import yaml

from benchmarks.libero.openwam2libero_interface import OpenWAMLiberoPolicy


class CaptureClient:
    def ping(self):
        return dict(type="pong", representation="eef")

    def predict(self, payload):
        self.payload = payload
        return dict(action=[0, 0, 0, 1, 0, 0, 0, 1, 0, 1])


class ImageSlotTests(unittest.TestCase):
    def test_default_payload_is_bitwise_pre_change(self):
        if "OPENWAM_IMAGE_REFERENCE" not in os.environ:
            self.skipTest("Set OPENWAM_IMAGE_REFERENCE for the reference comparison")
        baseline = Path(os.environ["OPENWAM_IMAGE_REFERENCE"]) / "benchmarks/libero/openwam2libero_interface.py"
        spec = importlib.util.spec_from_file_location("l4_pre_image_slots", baseline)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        rng = np.random.default_rng(42)
        for size in (128, 256):
            for transform in ("none", "rotate_180"):
                obs = {name: rng.integers(0, 256, (size, size, 3), np.uint8)
                       for name in ("agentview_image", "robot0_eye_in_hand_image", "right")}
                payloads, actions = [], []
                for cls, options in ((old.OpenWAMLiberoPolicy, {}), (OpenWAMLiberoPolicy, {}),
                                     (OpenWAMLiberoPolicy, dict(image_slot_resize="lshape"))):
                    client = CaptureClient()
                    policy = cls(_client=client, send_state=False, right_wrist_camera_key="right",
                                 image_transform=transform, **options)
                    actions.append(policy.act(obs, "payload equality"))
                    payloads.append(client.payload)
                self.assertEqual(payloads[0], payloads[1])
                self.assertEqual(payloads[0], payloads[2])
                np.testing.assert_array_equal(actions[0], actions[1])
                np.testing.assert_array_equal(actions[0], actions[2])

    def test_none_preserves_pixels_and_dimensions_for_all_slots(self):
        obs = {name: np.random.default_rng(i).integers(0, 256, shape, np.uint8)
               for i, (name, shape) in enumerate((("agentview_image", (128, 128, 3)),
                   ("robot0_eye_in_hand_image", (71, 83, 3)), ("right", (53, 47, 3))))}
        client = CaptureClient()
        policy = OpenWAMLiberoPolicy(_client=client, send_state=False, right_wrist_camera_key="right",
                                    image_slot_resize="none")
        policy.act(obs, "RGB")
        for key, slot in zip(obs, ("head_camera", "left_wrist_camera", "right_wrist_camera")):
            decoded = np.asarray(Image.open(io.BytesIO(base64.b64decode(client.payload["images"][slot]))))
            np.testing.assert_array_equal(decoded, obs[key][::-1, ::-1])
        with self.assertRaisesRegex(ValueError, "image_slot_resize"):
            OpenWAMLiberoPolicy(_client=CaptureClient(), image_slot_resize="invalid")

    def test_official_config_only_changes_image_path(self):
        root = Path(__file__).resolve().parents[2] / "third_party/OpenWAM/benchmarks/libero"
        old = yaml.safe_load((root / "policy_config_ode_policy.yml").read_text())
        new = yaml.safe_load((root / "policy_config_official128.yml").read_text())
        expected = dict(old, camera_height=128, camera_width=128, image_slot_resize="none")
        self.assertEqual(new, expected)


if __name__ == "__main__":
    unittest.main()
