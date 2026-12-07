"""Fit on whole demos, evaluate held-out eight-step trajectories, audit M4."""
import argparse
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np

from common import OUT, ROOT, SUITES, save_npz, summary, write_json
from l2_mapping import (A2AScale, NAMES, SCALE, command_blocks, fit_models, history,
                        increments, integrate_batch, pose_error, predict, previous_delta)

DEFAULT_REPORT = os.environ.get("AG_LIBERO_REPORT")
DEFAULT_STATS = os.environ.get("AG_LIBERO_STATS")


def read(path):
    return json.loads(Path(path).read_text())


def load_episodes(report):
    episodes = []
    for suite in SUITES:
        source = Path(report["analysis"][suite]["run"]) / "outputs" / suite
        for task_dir in sorted(source.iterdir()):
            if not task_dir.is_dir():
                continue
            with h5py.File(ROOT / suite / (task_dir.name + ".hdf5"), "r") as h5:
                for path in sorted(task_dir.glob("*.npz")):
                    with np.load(path, allow_pickle=False) as arr:
                        pos, rot = arr["eef_position"], arr["eef_rotation"]
                    actions = h5["data"][path.stem]["actions"][()]
                    scaling = read(path.with_suffix(".json"))["controller_scaling"]
                    np.testing.assert_allclose(scaling["input_min"], -np.ones(6), atol=0, rtol=0)
                    np.testing.assert_allclose(scaling["input_max"], np.ones(6), atol=0, rtol=0)
                    np.testing.assert_allclose(scaling["output_max"], SCALE, atol=0, rtol=0)
                    np.testing.assert_allclose(scaling["output_min"], -SCALE, atol=0, rtol=0)
                    assert np.max(np.abs(actions[:, :6])) <= 1 + 1e-12
                    episodes.append({"suite": suite, "task": task_dir.name, "demo": path.stem,
                        "source": str(path), "pos": pos, "rot": rot, "delta": increments(pos, rot),
                        "u": np.clip(actions[:, :6], -1, 1) * SCALE,
                        "heldout": int(path.stem.split("_")[-1]) % 5 == 0})
    return episodes


def error_summary(p, r):
    return {"windows": len(p), "position_error_m_by_step": [summary(v) for v in p.T],
            "orientation_error_rad_by_step": [summary(v) for v in r.T]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=DEFAULT_REPORT, required=not DEFAULT_REPORT)
    parser.add_argument("--stats", default=DEFAULT_STATS, required=not DEFAULT_STATS)
    args = parser.parse_args()
    started = time.perf_counter()
    source = read(args.report)
    a2a = A2AScale(args.stats)
    episodes = load_episodes(source)
    assert len(episodes) == 650
    counts = {s: {split: sum(e["suite"] == s and e["heldout"] == val for e in episodes)
                  for split, val in (("fit", False), ("heldout", True))} for s in SUITES}
    assert counts["libero_spatial"] == {"fit": 400, "heldout": 100}
    assert all(counts[s] == {"fit": 40, "heldout": 10} for s in SUITES[1:])
    print("DATA_READY", counts, flush=True)
    models = fit_models([e for e in episodes if not e["heldout"]])
    result = {"l1c_report": args.report, "split": counts,
              "split_rule": "demo integer % 5 == 0 held out; whole demos; no fitted coefficient uses heldout data",
              "evaluation": "Every heldout t with t+8<T (same denominator for k=1..8); history may be left-padded. Pooled descriptive sample, spatial 100 demos, other suites 10 each. Select smallest step-8 position P50, P95 tie-break.",
              "models": models, "M4": a2a.metadata(), "heldout": {}, "history_consistency": {}}
    errors = {name: {s: [[], []] for s in SUITES} for name in NAMES}
    hist_errors, clip_counts, command_counts = [], np.zeros(6, int), np.zeros(6, int)
    hist_rows = command_rows = 0
    for e in episodes:
        past = np.stack([history(e["delta"], t) for t in range(len(e["delta"]))])
        center, _ = a2a.history_center(past)
        hist_errors.append((e["suite"], center - past))
        raw_md = past / SCALE
        clip_counts += np.sum((raw_md < a2a.md_low) | (raw_md > a2a.md_low + a2a.md_span), axis=(0, 1))
        hist_rows += np.prod(past.shape[:2])
        cmd = e["u"] / SCALE
        command_counts += np.sum((cmd < a2a.act_low) | (cmd > a2a.act_low + a2a.act_span), axis=0)
        command_rows += len(cmd)
        if not e["heldout"]:
            continue
        starts = np.arange(len(e["pos"]) - 8)
        u = command_blocks(e["u"], starts)
        prev = previous_delta(e["delta"], starts)
        ids = starts[:, None] + np.arange(1, 9)
        ps, rs = [], []
        for name in NAMES:
            block = predict(name, u, prev, models, a2a)
            p, r = integrate_batch(block, e["pos"][starts], e["rot"][starts])
            ep, er = pose_error(p, r, e["pos"][ids], e["rot"][ids])
            errors[name][e["suite"]][0].append(ep)
            errors[name][e["suite"]][1].append(er)
            ps.append(ep)
            rs.append(er)
        prefix = e["suite"] + "__" + e["task"] + "__" + e["demo"]
        save_npz(OUT / (prefix + ".npz"), starts=starts, models=np.asarray(NAMES),
                 position_error_m=np.asarray(ps), orientation_error_rad=np.asarray(rs))
    for name in NAMES:
        result["heldout"][name] = {}
        all_p, all_r = [], []
        for s in SUITES:
            p, r = map(np.concatenate, errors[name][s])
            result["heldout"][name][s] = error_summary(p, r)
            all_p.append(p)
            all_r.append(r)
        result["heldout"][name]["ALL"] = error_summary(np.concatenate(all_p), np.concatenate(all_r))
    def score(name):
        q = result["heldout"][name]["ALL"]["position_error_m_by_step"][7]["quantiles"]
        return q["0.5"], q["0.95"]
    result["selected"] = min(NAMES, key=score)
    for suite in (*SUITES, "ALL"):
        err = np.concatenate([x.reshape(-1, 6) for s, x in hist_errors if suite == "ALL" or s == suite])
        result["history_consistency"][suite] = {
            "position_norm_m": summary(np.linalg.norm(err[:, :3], axis=1)),
            "rotvec_norm_rad": summary(np.linalg.norm(err[:, 3:], axis=1)),
            "max_abs_by_axis_xyz_m_rotvec_rad": np.abs(err).max(0)}
    result["history_consistency"]["definition"] = "Decode normalized history using md scale (equivalently undo command-range alignment for rotation then denorm_md*.5); compare to restored-state physical history, all rows including padding. Upstream float32 normalization and clipping retained; not a second norm_act of already normalized history."
    result["history_consistency"]["clipped_axis_counts"] = clip_counts
    result["history_consistency"]["history_rows"] = int(hist_rows)
    result["M4"]["command_outside_range_counts_by_axis"] = command_counts
    result["M4"]["command_rows"] = command_rows
    result["wall_seconds"] = time.perf_counter() - started
    write_json(OUT / "calibration.json", result)
    print("CALIBRATION_OK", json.dumps({"selected": result["selected"], "k8_position_m_p50_p95": {n: score(n) for n in NAMES},
                                      "M1": models["M1_gain_position_rotation"].tolist(), "seconds": result["wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
