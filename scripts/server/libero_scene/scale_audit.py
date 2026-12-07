"""All 2,000 demos: measured one-step magnitudes divided by OSC nominal magnitudes."""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
import inspect
import json
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from common import ROOT, OUT, SUITES, demos, eef_pose, load_demo, make_env, save_npz, summary, write_json


def step_magnitudes(pos, rot, actions, controller):
    nominal = np.stack([controller.scale_action(a[:6]) for a in actions[:len(pos) - 1]])
    actual = np.c_[np.diff(pos, axis=0), Rotation.from_matrix(rot[1:] @ rot[:-1].transpose(0, 2, 1)).as_rotvec()]
    return (np.stack([np.linalg.norm(actual[:, :3], axis=1), np.linalg.norm(actual[:, 3:], axis=1)], axis=1),
            np.stack([np.linalg.norm(nominal[:, :3], axis=1), np.linalg.norm(nominal[:, 3:], axis=1)], axis=1))


def scaling_metadata(controller):
    return {"ranges": {key: getattr(controller, key) for key in ("input_min", "input_max", "output_min", "output_max")},
            "scale_action_source_file": inspect.getsourcefile(controller.scale_action),
            "scale_action_source": inspect.getsource(controller.scale_action),
            "controller_type": type(controller).__name__}


def one_file(filename):
    path = Path(filename)
    start = time.perf_counter()
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        env = make_env(data, path.parent.name, path.name)
        actuals, nominals, demo_names = [], [], []
        restore_max = 0.
        for name in demos(data):
            demo = data[name]
            load_demo(env, demo)
            pos, rot = [], []
            for state in demo["states"]:
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                restore_max = max(restore_max, float(np.max(np.abs(env.sim.get_state().flatten() - state))))
                p, r = eef_pose(env)
                pos.append(p)
                rot.append(r)
            actual, nominal = step_magnitudes(np.asarray(pos), np.asarray(rot), demo["actions"][()], env.robots[0].controller)
            actuals.append(actual)
            nominals.append(nominal)
            demo_names.extend([name] * len(actual))
        prefix = path.parent.name + "__" + path.stem
        save_npz(OUT / (prefix + ".npz"), actual=np.concatenate(actuals), nominal=np.concatenate(nominals),
                 demo=np.asarray(demo_names))
        record = {"suite": path.parent.name, "task": path.stem, "demos": len(actuals),
                  "transitions": len(demo_names), "state_restore_max_abs": restore_max,
                  "scaling": scaling_metadata(env.robots[0].controller), "seconds": time.perf_counter() - start}
        write_json(OUT / (prefix + ".json"), record)
        env.close()
    print(json.dumps({k: record[k] for k in ("suite", "task", "demos", "transitions", "seconds")}), flush=True)
    return record


def ratio_summary(actual, nominal):
    result = {}
    for j, name in enumerate(("position", "rotation")):
        result[name] = {"actual_magnitude": summary(actual[:, j]), "nominal_magnitude": summary(nominal[:, j])}
        for epsilon in (1.e-12, .0001 if j == 0 else .001):
            valid = nominal[:, j] > epsilon
            result[name][f"nominal_gt_{epsilon}"] = {
                "valid_count": int(valid.sum()), "excluded_count": int((~valid).sum()),
                "ratio": summary(actual[valid, j] / nominal[valid, j]) if valid.any() else None,
                "excluded_actual_magnitude": summary(actual[~valid, j]) if (~valid).any() else None}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--file")
    args = parser.parse_args()
    assert 1 <= args.workers <= (os.cpu_count() or 1)
    paths = [ROOT / args.file] if args.file else [p for s in SUITES for p in sorted((ROOT / s).glob("*.hdf5"))]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(one_file, map(str, paths)))
    result = {"definition": "For each t=0..T-2, norm(p[t+1]-p[t]) / norm(scale_action(a[t])[:3]); rotation uses norm(Log(R[t+1] R[t]^T)) / norm(scale_action(a[t])[3:6]). No obs used.",
              "zero_policy": "Do not divide by nominal <= 1e-12. Also report nominal > 0.1 mm or 0.001 rad sensitivity subsets.",
              "suites": {}, "records": records, "wall_seconds": time.perf_counter() - started}
    all_actual, all_nominal = [], []
    for suite in SUITES:
        files = sorted(OUT.glob(suite + "__*.npz"))
        if not files:
            continue
        actual, nominal = [], []
        for file in files:
            with np.load(file, allow_pickle=False) as values:
                actual.append(values["actual"])
                nominal.append(values["nominal"])
        actual, nominal = np.concatenate(actual), np.concatenate(nominal)
        result["suites"][suite] = ratio_summary(actual, nominal)
        all_actual.append(actual)
        all_nominal.append(nominal)
    result["all_suites"] = ratio_summary(np.concatenate(all_actual), np.concatenate(all_nominal))
    write_json(OUT / "scale_summary.json", result)
    print("SCALE_SUMMARY_OK", len(records), flush=True)


if __name__ == "__main__":
    main()
