"""Real-window M4 self-consistency through the actual OpenWAM history encoder."""
import argparse
import importlib.util
from pathlib import Path
import sys
import time
import types

import numpy as np

from common import OUT, SUITES, save_npz, summary, write_json
from l2_calibrate import read
from l2_mapping import A2AScale, history, increments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    cal = read(args.calibration)
    report = read(cal["l1c_report"])
    a2a = A2AScale(cal["M4"]["path"])
    root = Path(__file__).resolve().parents[3] / "third_party/OpenWAM/openwam"
    for suffix in ("", ".dataloader", ".dataloader.transforms", ".dataloader.utils"):
        module = types.ModuleType("openwam" + suffix)
        module.__path__ = [str(root.joinpath(*suffix.strip(".").split("."))) if suffix else str(root)]
        sys.modules[module.__name__] = module
    spec = importlib.util.spec_from_file_location("l2_upstream_history", root / "model/action_flow/history.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    from openwam.dataloader.transforms.rotation import _matrix_to_axis_angle, _rotation_6d_to_matrix
    stats = upstream.materialize_history_stats(a2a.raw, "min-max", history_rotation_scale="command_range")
    result = {"calibration": str(args.calibration), "suites": {}, "demos": 0,
        "definition": "Actual upstream history_measured_delta on every restored 8-pose window (eef10 cast to float32, GS, differences, md clipping, command-range alignment, Exp and float32 rot6d); decode xyz as md and undo command alignment on Log(GS(rot6d)), denorm md and multiply [.05,.5]. Compare with float64 physical L1c history. Gripper coordinate ignored because geometry freezes aperture."}
    all_errors, all_approx = [], []
    for suite in SUITES:
        source = Path(report["analysis"][suite]["run"]) / "outputs" / suite
        errors, approximations = [], []
        for path in sorted(source.glob("*/*.npz")):
            with np.load(path, allow_pickle=False) as values:
                pos, rot = values["eef_position"], values["eef_rotation"]
            states = np.c_[pos, rot[:, :, :2].transpose(0, 2, 1).reshape(-1, 6), np.zeros(len(pos))]
            delta = increments(pos, rot)
            for t in range(len(pos) - 1):
                ids = np.maximum(np.arange(t - 7, t + 1), 0)
                encoded = upstream.history_measured_delta(states[ids], stats["measured_delta"], stats["eef_state"], "min-max",
                    history_rotation_scale="command_range", command_stats=stats["command_rotvec"])
                h = _matrix_to_axis_angle(_rotation_6d_to_matrix(encoded[:, 3:9].astype(float)))
                z = np.c_[encoded[:, :3], 2 * (h - a2a.act_low[3:]) / a2a.act_span[3:] - 1]
                decoded = a2a.decode_normalized(z)
                past = history(delta, t)
                diff = decoded - past
                approx = decoded - a2a.history_center(past)[0]
                errors.append(np.stack((np.linalg.norm(diff[:, :3], axis=1), np.linalg.norm(diff[:, 3:], axis=1)), axis=1))
                approximations.append(np.stack((np.linalg.norm(approx[:, :3], axis=1), np.linalg.norm(approx[:, 3:], axis=1)), axis=1))
            result["demos"] += 1
        errors, approximations = np.concatenate(errors), np.concatenate(approximations)
        save_npz(OUT / (suite + ".npz"), history_error_xyz_m_rotvec_rad=errors,
                 difference_from_affine_equivalent_xyz_m_rotvec_rad=approximations)
        result["suites"][suite] = {"position_m": summary(errors[:, 0]), "rotvec_rad": summary(errors[:, 1]),
            "affine_equivalent_difference_position_m": summary(approximations[:, 0]),
            "affine_equivalent_difference_rotvec_rad": summary(approximations[:, 1])}
        all_errors.append(errors)
        all_approx.append(approximations)
        print("HISTORY_SUITE", suite, len(errors), flush=True)
    errors, approximations = np.concatenate(all_errors), np.concatenate(all_approx)
    result["suites"]["ALL"] = {"position_m": summary(errors[:, 0]), "rotvec_rad": summary(errors[:, 1]),
        "affine_equivalent_difference_position_m": summary(approximations[:, 0]),
        "affine_equivalent_difference_rotvec_rad": summary(approximations[:, 1])}
    assert result["demos"] == 650 and len(errors) == cal["history_consistency"]["history_rows"]
    result["wall_seconds"] = time.perf_counter() - started
    write_json(OUT / "history_audit.json", result)
    print("L2_HISTORY_AUDIT_OK", result["demos"], result["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
