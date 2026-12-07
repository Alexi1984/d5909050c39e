"""Read-only L3 render inputs through the real client, PNG and PolicyServer."""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from benchmarks.libero.openwam2libero_interface import OpenWAMLiberoPolicy
from openwam.dataloader.libero_lossless_images import read_lossless_images
from openwam.deploy.model_loader import repr_contract_from_cfg
from openwam.deploy.obs_preprocess import ObsPreprocessor
from openwam.deploy.server import PolicyServer, merge_deploy_cfg


def config(checkpoint):
    saved = OmegaConf.load(checkpoint / "config.yaml")
    return merge_deploy_cfg(saved, OmegaConf.create({
        "inference": {"inference_mode": "sync", "inference_horizon": 8, "denoise_steps": 1},
        "optimization": {"compile": {"enabled": False}, "dit_cache": {"enabled": False}},
    }))


def serve(checkpoint, expected_path, evidence, port):
    cfg = config(checkpoint)
    expected = np.load(expected_path, mmap_mode="r")

    class Engine:
        architecture = SimpleNamespace(binary_command_dims=(9,), observation_history_steps=8,
                                       repr_contract=repr_contract_from_cfg(cfg))
        count = 0

        def generate(self, conditions):
            image = np.asarray(conditions["observation_history"][-1]["image"])
            np.testing.assert_array_equal(image, expected[self.count])
            with evidence.open("a") as stream:
                stream.write(json.dumps(dict(frame=self.count, shape=list(image.shape),
                    sha256=hashlib.sha256(image.tobytes()).hexdigest())) + "\n")
            self.count += 1
            actions = np.zeros((8, 10), np.float32)
            actions[:, 3] = actions[:, 7] = actions[:, 9] = 1
            return dict(video=None, actions=actions)

    PolicyServer(Engine(), cfg).run(host="127.0.0.1", port=port)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    raw, sources = [], []
    # All 360 samples, four suites; L3 inputs are never modified.
    for path in sorted(args.alignment.glob("*.npz")):
        with np.load(path) as data:
            for frame, pixels in zip(data["observation_frame"], data["rendered_raw"]):
                raw.append(pixels)
                sources.append(dict(path=str(path), frame=int(frame), suite=path.name.split("__")[0]))
    assert len(raw) >= 20 and len({x["suite"] for x in sources}) >= 3
    raw_path = out / "rendered_raw.npy"
    with raw_path.open("xb") as stream:
        np.save(stream, np.stack(raw))
    expected = read_lossless_images(raw_path, np.arange(len(raw)), "rotate_180")
    expected_path = out / "training_read.npy"
    with expected_path.open("xb") as stream:
        np.save(stream, expected)
    cfg = config(args.checkpoint)
    pre = ObsPreprocessor.from_cfg(cfg)
    assert not pre.multiview and pre.head_resize == "stretch"
    assert pre.img_height == pre.img_width == cfg.model.architecture.image_size == 128

    class Capture:
        def ping(self):
            return dict(type="pong", representation="eef")
        def predict(self, payload):
            self.payload = payload
            return dict(action=[0, 0, 0, 1, 0, 0, 0, 1, 0, 1])

    old_path = Path(os.environ["OPENWAM_IMAGE_REFERENCE"]) / "benchmarks/libero/openwam2libero_interface.py"
    spec = importlib.util.spec_from_file_location("l4_image_baseline", old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_c, default_c, none_c = Capture(), Capture(), Capture()
    old_policy = old.OpenWAMLiberoPolicy(_client=old_c, send_state=False)
    default_policy = OpenWAMLiberoPolicy(_client=default_c, send_state=False)
    none_policy = OpenWAMLiberoPolicy(_client=none_c, send_state=False, image_slot_resize="none")
    for i, pixels in enumerate(raw):
        obs = dict(agentview_image=pixels, robot0_eye_in_hand_image=pixels)
        for policy in (old_policy, default_policy, none_policy):
            policy.act(obs, "image audit")
        assert old_c.payload == default_c.payload  # Includes base64 PNG bytes.
        np.testing.assert_array_equal(pre.preprocess(none_c.payload)["image"], expected[i])

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    evidence = out / "socket_frames.jsonl"
    evidence.touch(exist_ok=False)
    process = mp.get_context("spawn").Process(target=serve,
        args=(args.checkpoint, expected_path, evidence, port))
    process.start()
    policy = None
    try:
        for _ in range(120):
            if not process.is_alive():
                raise RuntimeError("image audit server exited")
            try:
                policy = OpenWAMLiberoPolicy(port=port, image_slot_resize="none")
                break
            except ConnectionRefusedError:
                time.sleep(.25)
        assert policy is not None, "server readiness timeout"
        for pixels in raw:
            policy.reset()  # Every sample reaches the engine, not just each eighth.
            policy.act(dict(agentview_image=pixels, robot0_eye_in_hand_image=pixels,
                robot0_eef_pos=[0, 0, 1], robot0_eef_quat=[0, 0, 0, 1],
                robot0_gripper_qpos=[.04, -.04]), "image audit")
        lines = [json.loads(x) for x in evidence.read_text().splitlines()]
        assert len(lines) == len(raw)
        for row, pixels in zip(lines, expected):
            assert row["sha256"] == hashlib.sha256(pixels.tobytes()).hexdigest()
    finally:
        if policy:
            policy.close()
        process.terminate()
        process.join(10)
    result = dict(run_id=os.environ["AG_RUN_ID"], snapshot=os.environ["AG_SNAPSHOT"], frames=len(raw),
        suites=sorted({x["suite"] for x in sources}), max_abs_pixel_error=0,
        default_payload_bitwise_equal=True, socket_png_bitwise_equal=True,
        checkpoint_config=str(args.checkpoint / "config.yaml"),
        checkpoint_config_sha256=hashlib.sha256((args.checkpoint / "config.yaml").read_bytes()).hexdigest(),
        resolved_view=dict(head_resize=pre.head_resize, height=pre.img_height, width=pre.img_width),
        baseline_source_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(), sources=sources)
    with (out / "image_audit.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    print("IMAGE_AUDIT", len(raw), result["suites"], "bitwise equal", flush=True)


if __name__ == "__main__":
    main()
