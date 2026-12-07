"""State restoration and open-loop action replay, two deterministic demos/task."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common import ROOT, OUT, SUITES, demos, eef_pose, load_demo, make_env, object_poses, save_npz, summary, write_json


def check(path, limit, download_run=None):
    deadline = time.monotonic() + 2 * 3600
    while not path.is_file():
        if download_run is None or time.monotonic() > deadline:
            raise FileNotFoundError(path)
        exit_file = Path(download_run) / "logs/exit_code"
        if exit_file.is_file():
            raise RuntimeError(f"Download ended before file was available: {path}; exit={exit_file.read_text()}")
        time.sleep(5)
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        env = make_env(data, path.parent.name, path.name)
        records = []
        names = demos(data)
        for name in [names[0], names[len(names) // 2]][:limit]:
            start = time.perf_counter()
            demo = data[name]
            changes = load_demo(env, demo)
            states, actions = demo["states"][()], demo["actions"][()]
            positions, rotations, objects, joints, fingers = [], [], [], [], []
            restore = []
            for state in states:
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                restore.append(np.max(np.abs(env.sim.get_state().flatten() - state)))
                p, r = eef_pose(env)
                positions.append(p)
                rotations.append(r)
                objects.append(object_poses(env))
                joints.append(env.sim.data.qpos[env.robots[0]._ref_joint_pos_indexes].copy())
                fingers.append(env.sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes].copy())
            positions, rotations, objects = map(np.asarray, (positions, rotations, objects))
            assert np.isfinite(objects).all()
            load_demo(env, demo)
            nq = env.sim.model.nq
            rollout, rollout_eef = [], []
            for t, action in enumerate(actions[:-1]):
                env.step(action)
                rollout.append(env.sim.get_state().flatten() - states[t + 1])
                env.sim.forward()
                rollout_eef.append(np.linalg.norm(eef_pose(env)[0] - positions[t + 1]))
            rollout = np.asarray(rollout)
            obs_pos = demo["obs/ee_pos"][()]
            obs_rot = Rotation.from_rotvec(demo["obs/ee_ori"][()]).as_matrix()
            record = {"suite": path.parent.name, "task": path.stem, "demo": name,
                      "frames": len(states), "state_restore_max_abs": max(restore),
                      "action_rollout_flat_max_abs": float(np.max(np.abs(rollout))),
                      "action_rollout_state_l2": summary(np.linalg.norm(rollout, axis=1)),
                      "action_rollout_qpos_max_abs": float(np.max(np.abs(rollout[:, 1:1+nq]))),
                      "action_rollout_qvel_max_abs": float(np.max(np.abs(rollout[:, 1+nq:]))),
                      "action_rollout_time_max_abs": float(np.max(np.abs(rollout[:, 0]))),
                      "action_rollout_eef_position_m": summary(rollout_eef),
                      "obs_same_index_position_m": summary(np.linalg.norm(obs_pos - positions, axis=1)),
                      "obs_previous_index_position_m": summary(np.linalg.norm(obs_pos[:-1] - positions[1:], axis=1)),
                      "obs_same_index_rotation_rad": summary(Rotation.from_matrix(obs_rot @ rotations.transpose(0, 2, 1)).magnitude()),
                      "obs_previous_index_rotation_rad": summary(Rotation.from_matrix(obs_rot[:-1] @ rotations[1:].transpose(0, 2, 1)).magnitude()),
                      "obs_previous_robot_joint_max_abs": float(np.max(np.abs(demo["obs/joint_states"][:-1] - np.asarray(joints)[1:]))),
                      "obs_previous_gripper_joint_max_abs": float(np.max(np.abs(demo["obs/gripper_states"][:-1] - np.asarray(fingers)[1:]))),
                      "eef_frame": "grip-site position and eef-body orientation, matching robosuite observables",
                      "model_enableflags": int(env.sim.model.opt.enableflags),
                      "object_names": sorted(env.obj_body_id), "asset_path_changes": changes,
                      "controller_scaling": {key: getattr(env.robots[0].controller, key)
                                             for key in ("input_min", "input_max", "output_min", "output_max")},
                      "gripper_contact_geoms": env.robots[0].gripper.contact_geoms,
                      "seconds": time.perf_counter() - start}
            prefix = path.parent.name + "__" + path.stem + "__" + name
            save_npz(OUT / (prefix + ".npz"), eef_position=positions, eef_rotation=rotations,
                     object_position_quaternion_wxyz=objects, action_rollout_state_error=rollout)
            write_json(OUT / (prefix + ".json"), record)
            records.append(record)
            print({k: record[k] for k in ("suite", "task", "demo", "frames", "state_restore_max_abs",
                                         "action_rollout_flat_max_abs", "seconds")}, flush=True)
        env.close()
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file")
    parser.add_argument("--demos", type=int, default=2, choices=[1, 2])
    parser.add_argument("--download-run", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    paths = [ROOT / args.file] if args.file else [p for s in SUITES for p in sorted((ROOT / s).glob("*.hdf5"))]
    if args.download_run:
        with (args.download_run / "outputs/download_plan.json").open() as handle:
            plan = json.load(handle)
        paths = [ROOT / f["rfilename"] for f in plan["files"]]
        assert len(paths) == 40
    records = []
    if args.workers == 1:
        for path in paths:
            records.extend(check(path, args.demos, args.download_run))
    else:
        assert 1 < args.workers <= 8
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for batch in pool.map(check, paths, [args.demos] * len(paths), [args.download_run] * len(paths)):
                records.extend(batch)
    write_json(OUT / "replay_summary.json", {"mujoco_version": mujoco.__version__, "records": records})


if __name__ == "__main__":
    main()
