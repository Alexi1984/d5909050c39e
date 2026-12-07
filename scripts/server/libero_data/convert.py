"""Convert official HDF5 demonstrations to lossless images, actions and simulator sidecars."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common import make_env, load_demo, eef_pose, object_poses, demos
from geometry import Distances
from scripts.server.libero_data.format import CAMERAS, SUITES, aligned_rows, save_npy, sha256, write_json
from scripts.server.libero_data.preflight import budget_blockers, plain_file


def export_task(job):
    path, destination, task_id, source_sha = job
    path, destination = Path(path), Path(destination)
    started = time.monotonic()
    records = []
    with h5py.File(plain_file(path), "r") as h:
        data = h["data"]
        assert json.loads(data.attrs["env_args"])["env_kwargs"]["control_freq"] == 20
        env = make_env(data, path.parent.name, path.name)
        prompt = json.loads(data.attrs["problem_info"])["language_instruction"]
        assert isinstance(prompt, str) and prompt.strip()
        for demo_id, name in enumerate(demos(data)):
            demo = data[name]
            if budget_blockers(200_000_000, shutil.disk_usage(destination).free):
                raise RuntimeError("Insufficient free space for the next output block")
            state, action = aligned_rows(demo)
            n = len(action)
            episode = task_id * 50 + demo_id
            scene_dir = destination / "scene" / f"task-{task_id:03d}"
            scene_dir.mkdir(exist_ok=True)
            xml_path = scene_dir / f"{name}.xml"
            xml = demo.attrs["model_file"]
            if isinstance(xml, bytes):
                xml = xml.decode()
            with xml_path.open("x") as f:
                f.write(xml)
            changes = load_demo(env, demo)
            distance = Distances(env)
            names = sorted(env.obj_body_id)
            sim = demo["states"][1:]
            positions, rotations, objects, held, fingers = [], [], [], [], []
            restore_error = 0.
            free_object_error = 0.
            # Every exported scene is restored independently, never integrated.
            for x in sim:
                env.sim.set_state_from_flattened(x)
                env.sim.forward()
                restore_error = max(restore_error, float(np.abs(env.sim.get_state().flatten() - x).max()))
                p, r = eef_pose(env)
                positions.append(p)
                rotations.append(r)
                poses = object_poses(env)
                objects.append(poses)
                distance.context()  # exactly the L1c/L2 _check_grasp rule
                held.append([s in distance.held for s in names])
                fingers.append(env.sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes].copy())
                # Independent direct free-joint qpos -> root-body pose check.
                model = env.sim.model._model
                for j, obj in enumerate(names):
                    body = env.obj_body_id[obj]
                    adr = int(model.body_jntadr[body])
                    if adr >= 0 and int(model.jnt_type[adr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                        qa = int(model.jnt_qposadr[adr])
                        qp = env.sim.data.qpos[qa:qa + 7]
                        err = max(float(np.abs(poses[j, :3] - qp[:3]).max()),
                                  min(float(np.abs(poses[j, 3:] - qp[3:]).max()), float(np.abs(poses[j, 3:] + qp[3:]).max())))
                        free_object_error = max(free_object_error, err)
            assert restore_error == 0
            recorded_p = demo["obs/ee_pos"][()]
            recorded_r = Rotation.from_rotvec(demo["obs/ee_ori"][()]).as_matrix()
            positions, rotations = np.asarray(positions), np.asarray(rotations)
            scene_path = scene_dir / f"{name}.npz"
            with scene_path.open("xb") as f:
                np.savez_compressed(f, sim_state=sim, eef_position=positions, eef_rotation=rotations,
                    recorded_eef_position=recorded_p, recorded_eef_rotation=recorded_r,
                    object_names=np.array(names), object_position_quaternion_wxyz=np.asarray(objects),
                    held_mask=np.asarray(held, dtype=bool), gripper_qpos=np.asarray(fingers),
                    observation_frame=np.arange(n, dtype=np.int64), action_frame=np.arange(1, n + 1, dtype=np.int64),
                    sim_state_frame=np.arange(1, n + 1, dtype=np.int64), action=action, observation_state=state,
                    official_action=demo["actions"][1:], done=demo["dones"][1:], reward=demo["rewards"][1:])
            image_hashes = {}
            for camera, field in CAMERAS.items():
                folder = destination / "images" / camera / f"chunk-{task_id:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                image_path = folder / f"file-{demo_id:03d}.npy"
                raw = demo[f"obs/{field}"][:-1]
                assert raw.shape == (n, 128, 128, 3) and raw.dtype == np.uint8
                save_npy(image_path, raw)
                reread = np.load(image_path, mmap_mode="r", allow_pickle=False)
                assert np.array_equal(reread, raw)
                image_hashes[camera] = hashlib.sha256(raw.tobytes()).hexdigest()
            records.append({"episode_index": episode, "task_index": task_id, "length": n,
                "suite": path.parent.name, "task": path.stem.removesuffix("_demo"), "official_hdf5": str(path),
                "official_hdf5_sha256": source_sha, "demo": name, "prompt": prompt,
                "sidecar": str(scene_path.relative_to(destination)), "model_xml": str(xml_path.relative_to(destination)),
                "model_xml_sha256": sha256(xml_path), "asset_path_changes": changes,
                "original_frames": n + 1, "dropped_action_frames": [0], "dropped_observation_frames": [n],
                "dropped_sim_state_frames": [0], "dropped_training_pairs": 1, "other_dropped_frames": 0,
                "image_array_sha256": image_hashes, "scene_sha256": sha256(scene_path),
                "state_restore_max_abs": restore_error, "free_object_qpos_pose_max_abs": free_object_error,
                "eef_position_max_m": float(np.linalg.norm(positions - recorded_p[:-1], axis=1).max()),
                "eef_rotation_max_rad": float(Rotation.from_matrix(rotations @ recorded_r[:-1].transpose(0, 2, 1)).magnitude().max()),
                "nq": int(env.sim.model.nq), "nv": int(env.sim.model.nv), "na": int(env.sim.model.na),
                "sim_state_layout": "time[1],qpos[nq],qvel[nv],act[na] (robosuite MjSimState.flatten)",
                "object_names": names, "held_rule": "scripts/server/libero_scene/geometry.py:Distances.context",
                "data/chunk_index": 0, "data/file_index": task_id,
                "image_chunk_index": task_id, "image_file_index": demo_id})
        env.close()
    write_json(destination / "meta" / f"task-{task_id:03d}.json", records)
    print({"task": path.stem, "episodes": len(records), "frames": sum(r["length"] for r in records),
           "seconds": time.monotonic() - started}, flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--estimated-bytes", type=int, default=34_888_003_544)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("Use at most four CPU workers")
    started = time.monotonic()
    alignment = json.loads(args.alignment.read_text())
    if not alignment["passed"] or len(alignment["records"]) != 40:
        raise ValueError("A passed 40-demo alignment run is mandatory")
    root = Path(os.environ["AG_DATA"]) / "libero-official-hdf5"
    free = shutil.disk_usage(root).free
    blockers = budget_blockers(args.estimated_bytes, free)
    if blockers:
        raise RuntimeError(blockers)
    if args.output.parent.resolve() != root.parent.resolve() or args.output.is_symlink():
        raise ValueError("Output must be a NEW sibling of the official dataset")
    args.output.mkdir()  # deliberately fail on any existing destination
    (args.output / "meta").mkdir()
    (args.output / "scene").mkdir()
    source = json.loads((root / "SOURCE.json").read_text())
    hashes = {f["rfilename"]: f["lfs"]["sha256"] for f in source["files"]}
    suites = [args.suite] if args.suite else SUITES
    paths = [p for s in suites for p in sorted((root / s).glob("*.hdf5"))]
    jobs = [(str(p), str(args.output), i, hashes[str(p.relative_to(root))]) for i, p in enumerate(paths)]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(export_task, jobs):
            records.extend(batch)
    write_json(args.output / "meta/source.json", {"official_source": source, "source_json_sha256": sha256(root / "SOURCE.json"),
        "alignment_path": str(args.alignment), "alignment_sha256": sha256(args.alignment),
        "raw_render_to_stored": alignment["uniform_raw_render_to_stored"][0],
        "mujoco_version": mujoco.__version__, "run_id": Path(os.environ["AG_RUN_DIR"]).name})
    write_json(args.output / "meta/scene_index.json", {"complete": True, "episodes": records,
               "window_contract": {"horizon": 16, "n_obs_steps": 8, "n_action_steps": 8, "count_per_episode": "length-1"}})
    size = sum(p.stat().st_size for p in args.output.rglob("*") if p.is_file())
    frames = sum(r["length"] for r in records)
    projected = int(size / frames * (338575 - 2000) * 1.02) + 100_000_000
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/export.json", {"dataset": str(args.output), "episodes": len(records),
        "frames": frames, "seconds": time.monotonic() - started, "bytes": size, "free_before": free,
        "free_after": shutil.disk_usage(root).free, "projected_full_bytes_with_2pct_plus_100MB": projected,
        "projected_blockers": budget_blockers(projected, shutil.disk_usage(root).free)})


if __name__ == "__main__":
    main()
