"""40-demo state/observation and four-way pixel alignment, before export."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.server.libero_data.format import SUITES, sample_frames, transform_image, write_json
from common import make_env, load_demo, eef_pose


def check(path, out):
    from robosuite.utils.binding_utils import MjRenderContextOffscreen
    started = time.monotonic()
    with h5py.File(path, "r") as h:
        data = h["data"]
        demo = data["demo_0"]
        env = make_env(data, path.parent.name, path.name)
        load_demo(env, demo)
        MjRenderContextOffscreen(env.sim, device_id=-1, max_width=128, max_height=128)
        # Match MujocoEnv._reset_internal, which make_env intentionally skips
        # for its normal headless geometry-only work.
        env.sim._render_context_offscreen.vopt.geomgroup[0] = int(env.render_collision_mesh)
        env.sim._render_context_offscreen.vopt.geomgroup[1] = int(env.render_visual_mesh)
        from OpenGL.GL import glGetString, GL_RENDERER, GL_VERSION
        renderer = glGetString(GL_RENDERER).decode()
        gl_version = glGetString(GL_VERSION).decode()
        assert "llvmpipe" in renderer.lower(), renderer
        frames = sample_frames(len(demo["actions"]) - 1)
        pos, rot, joint, grip, flat, wrong_pos = [], [], [], [], [], []
        raw_images, stored_images, restored_states = [], [], []
        pixel_records = []
        rotations = Rotation.from_rotvec(demo["obs/ee_ori"][:-1]).as_matrix()
        for k in range(len(demo["actions"]) - 1):
            state = demo["states"][k + 1]
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            p, r = eef_pose(env)
            pos.append(float(np.linalg.norm(p - demo["obs/ee_pos"][k])))
            rot.append(float(Rotation.from_matrix(r @ rotations[k].T).magnitude()))
            joint.append(float(np.abs(env.sim.data.qpos[env.robots[0]._ref_joint_pos_indexes] - demo["obs/joint_states"][k]).max()))
            fingers = env.sim.data.qpos[env.robots[0].gripper._ref_joint_pos_indexes] if hasattr(env.robots[0].gripper, "_ref_joint_pos_indexes") else env.sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes]
            grip.append(float(np.abs(fingers - demo["obs/gripper_states"][k]).max()))
            flat.append(float(np.abs(env.sim.get_state().flatten() - state).max()))
            if k in frames:
                raw = env.sim.render(width=128, height=128, camera_name="agentview")
                stored = demo["obs/agentview_rgb"][k]
                errors = {}
                for name in ("identity", "flip_ud", "flip_lr", "rotate_180"):
                    diff = transform_image(raw, name).astype(float) - stored
                    errors[name] = {"mae": float(np.abs(diff).mean()), "rmse": float(np.sqrt(np.mean(diff ** 2))),
                                    "max_abs": float(np.abs(diff).max())}
                best = min(errors, key=lambda name: errors[name]["mae"])
                pixel_records.append({"observation_frame": int(k), "sim_state_frame": int(k + 1), "best": best,
                                      "candidates": errors,
                                      "best_bgr_mae": float(np.abs(transform_image(raw, best)[..., ::-1].astype(float) - stored).mean())})
                raw_images.append(raw)
                stored_images.append(stored)
                restored_states.append(np.r_[p, Rotation.from_matrix(r).as_rotvec(), fingers])
                env.sim.set_state_from_flattened(demo["states"][k])
                env.sim.forward()
                wrong_pos.append(float(np.linalg.norm(eef_pose(env)[0] - demo["obs/ee_pos"][k])))
        env.close()
        key = path.parent.name + "__" + path.stem
        with (out / (key + ".npz")).open("xb") as f:
            np.savez_compressed(f, observation_frame=frames, rendered_raw=np.stack(raw_images),
                                stored_raw=np.stack(stored_images), restored_eef8=np.stack(restored_states),
                                position_error=pos, rotation_error=rot, joint_error=joint, gripper_error=grip)
        record = {"suite": path.parent.name, "task": path.stem, "official_hdf5": str(path), "demo": "demo_0",
                  "frames_checked": len(pos), "pixel_samples": pixel_records, "renderer": renderer, "gl_version": gl_version,
                  "max_position_m": max(pos), "max_rotation_rad": max(rot), "max_joint": max(joint),
                  "max_gripper": max(grip), "max_flat_restore": max(flat), "wrong_shift_position_mean_m": float(np.mean(wrong_pos)),
                  "position_mean_m": float(np.mean(pos)), "seconds": time.monotonic() - started,
                  "obs_fields": list(demo["obs"])}
        write_json(out / (key + ".json"), record)
        print({k: record[k] for k in ("suite", "task", "max_position_m", "max_joint", "seconds")}, flush=True)
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    root = Path(os.environ["AG_DATA"]) / "libero-official-hdf5"
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    started = time.monotonic()
    records = [check(path, out) for path in [p for s in SUITES for p in sorted((root / s).glob("*.hdf5"))][:args.limit]]
    best = {p["best"] for r in records for p in r["pixel_samples"]}
    passed = (len(records) == 40 and len(best) == 1 and all(r["max_joint"] == r["max_gripper"] == r["max_flat_restore"] == 0
              and r["max_position_m"] < .002 and r["max_rotation_rad"] < .005 for r in records))
    write_json(out / "alignment.json", {"run_id": Path(os.environ["AG_RUN_DIR"]).name,
               "snapshot": os.environ.get("AG_SNAPSHOT_ID"), "mujoco": mujoco.__version__, "records": records,
               "uniform_raw_render_to_stored": sorted(best), "passed": passed, "seconds": time.monotonic() - started})
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
