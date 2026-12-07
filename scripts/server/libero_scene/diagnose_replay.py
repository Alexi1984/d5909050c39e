"""Diagnose recorded-state/observation timing and missing controller state."""
import argparse
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from common import ROOT, OUT, eef_pose, load_demo, make_env, save_npz, summary, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    args = parser.parse_args()
    path = ROOT / args.file
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        demo = data["demo_0"]
        env = make_env(data, path.parent.name, path.name)
        load_demo(env, demo)
        states, actions = demo["states"][()], demo["actions"][()]
        pos, rot, joints, fingers = [], [], [], []
        robot = env.robots[0]
        for state in states:
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            p, r = eef_pose(env)
            pos.append(p)
            rot.append(r)
            joints.append(env.sim.data.qpos[robot._ref_joint_pos_indexes].copy())
            fingers.append(env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes].copy())
        pos, rot, joints, fingers = map(np.asarray, (pos, rot, joints, fingers))
        obs_pos = demo["obs/ee_pos"][()]
        obs_rot = Rotation.from_rotvec(demo["obs/ee_ori"][()]).as_matrix()
        result = {"state_timestep_seconds": summary(np.diff(states[:, 0])),
                  "model_timestep_seconds": env.sim.model.opt.timestep,
                  "model_enableflags": int(env.sim.model.opt.enableflags),
                  "obs_previous_position_m": summary(np.linalg.norm(obs_pos[:-1] - pos[1:], axis=1)),
                  "obs_previous_body_rotation_rad": summary(Rotation.from_matrix(obs_rot[:-1] @ rot[1:].transpose(0, 2, 1)).magnitude()),
                  "obs_previous_robot_joint_max_abs": float(np.max(np.abs(demo["obs/joint_states"][:-1] - joints[1:]))),
                  "obs_previous_gripper_joint_max_abs": float(np.max(np.abs(demo["obs/gripper_states"][:-1] - fingers[1:]))),
                  "variants": {}}
        for variant in ("original_reset", "reset_goal_and_gripper_position", "one_step_state_reset"):
            load_demo(env, demo)
            robot = env.robots[0]
            if variant != "original_reset":
                robot.controller.update(force=True)
                robot.controller.reset_goal()
                # Panda gripper uses position actuators: invert grip_action's
                # affine current_action -> actuator_ctrlrange target mapping.
                ids = robot._ref_joint_gripper_actuator_indexes
                ranges = env.sim.model.actuator_ctrlrange[ids]
                robot.gripper.current_action = np.clip(2 * (fingers[0] - ranges[:, 0]) / np.diff(ranges, axis=1)[:, 0] - 1, -1, 1)
            errors, eef_errors = [], []
            for t, action in enumerate(actions[:-1]):
                if variant == "one_step_state_reset":
                    env.sim.set_state_from_flattened(states[t])
                    env.sim.forward()
                    robot.controller.update(force=True)
                env.step(action)
                errors.append(env.sim.get_state().flatten() - states[t + 1])
                env.sim.forward()
                eef_errors.append(np.linalg.norm(eef_pose(env)[0] - pos[t + 1]))
            errors = np.asarray(errors)
            nq = env.sim.model.nq
            result["variants"][variant] = {"state_l2": summary(np.linalg.norm(errors, axis=1)),
                "qpos_max_abs": float(np.max(np.abs(errors[:, 1:1+nq]))),
                "qvel_max_abs": float(np.max(np.abs(errors[:, 1+nq:]))),
                "first_step_state_l2": float(np.linalg.norm(errors[0])),
                "eef_position_m": summary(eef_errors)}
            save_npz(OUT / (variant + ".npz"), state_error=errors, eef_error=np.asarray(eef_errors))
        env.close()
    write_json(OUT / "replay_diagnosis.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
