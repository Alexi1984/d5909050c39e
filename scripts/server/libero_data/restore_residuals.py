"""Localize full-corpus EEF residuals; recheck the worst demos' time mapping."""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from common import make_env, load_demo, eef_pose
from scripts.server.libero_data.format import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    episodes = json.loads((args.dataset / "meta/scene_index.json").read_text())["episodes"]
    selected = {}
    for metric in ("eef_position_max_m", "eef_rotation_max_rad"):
        for e in sorted(episodes, key=lambda x: x[metric], reverse=True)[:3]:
            selected[e["episode_index"]] = e
    records = []
    for e in selected.values():
        with h5py.File(e["official_hdf5"], "r") as h, np.load(args.dataset / e["sidecar"], allow_pickle=False) as s:
            demo = h["data"][e["demo"]]
            env = make_env(h["data"], e["suite"], Path(e["official_hdf5"]).name)
            load_demo(env, demo)
            qp = s["sim_state"][:, 1:1 + e["nq"]]
            joint_error = float(np.abs(qp[:, env.robots[0]._ref_joint_pos_indexes] - demo["obs/joint_states"][:-1]).max())
            grip_error = float(np.abs(qp[:, env.robots[0]._ref_gripper_joint_pos_indexes] - demo["obs/gripper_states"][:-1]).max())
            p = s["recorded_eef_position"][:-1]
            r = s["recorded_eef_rotation"][:-1]
            perr = np.linalg.norm(s["eef_position"] - p, axis=-1)
            rerr = Rotation.from_matrix(s["eef_rotation"] @ r.transpose(0, 2, 1)).magnitude()
            worst = []
            for k in sorted({int(perr.argmax()), int(rerr.argmax())}):
                env.sim.set_state_from_flattened(demo["states"][k + 1])
                env.sim.forward()
                pp, rr = eef_pose(env)
                np.testing.assert_array_equal(pp, s["eef_position"][k])
                np.testing.assert_array_equal(rr, s["eef_rotation"][k])
                worst.append({"observation_frame": k, "action_frame": k + 1, "sim_state_frame": k + 1,
                    "position_error_m": float(perr[k]), "rotation_error_rad": float(rerr[k]),
                    "recorded_position": p[k].tolist(), "restored_position": pp.tolist()})
            env.close()
        records.append({"episode_index": e["episode_index"], "suite": e["suite"], "task": e["task"],
            "demo": e["demo"], "official_hdf5": e["official_hdf5"], "frames_checked": e["length"],
            "joint_max_abs": joint_error, "gripper_max_abs": grip_error, "worst_frames": worst})
    report = {"run_id": Path(os.environ["AG_RUN_DIR"]).name, "episodes": len(episodes),
        "episodes_above_40demo_admission_position_2mm": sum(e["eef_position_max_m"] >= .002 for e in episodes),
        "episodes_above_40demo_admission_rotation_5mrad": sum(e["eef_rotation_max_rad"] >= .005 for e in episodes),
        "records": records, "note": "40-demo EEF thresholds are not a universal full-corpus guarantee; no data filtered or changed"}
    write_json(Path(os.environ["AG_RUN_DIR"]) / "outputs/restore_residuals.json", report)
    print(json.dumps(report))
    assert all(e["joint_max_abs"] == e["gripper_max_abs"] == 0 for e in records)


if __name__ == "__main__":
    main()
