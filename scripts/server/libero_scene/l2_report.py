"""Audit completed L2 artifacts and write machine-readable and compact tables."""
import argparse
from pathlib import Path

import numpy as np

from common import OUT, SUITES, write_json
from l2_calibrate import read
from l2_mapping import NAMES

CHANNELS = ("gripper", "gripper_plus_held")
DEFINITIONS = ("default", "exclude_target_fixtures")


def rates(values):
    # A negative witness proves <0, but does not estimate penetration depth.
    values = np.asarray(values)
    return {str(t): {"count": int(np.sum(values < t)), "fraction": float(np.mean(values < t))}
            for t in (0., .001, .002, .005, .01, .02, .05)}


def summarize(clean, noisy, frames, mask, names):
    result = {"frames": len(frames), "pairs": len(clean), "full_pairs": int(mask.sum()), "clean": {}, "noise": {}}
    for definition_index, definition in enumerate(DEFINITIONS):
        result["clean"][definition] = {}
        for j, model in enumerate(names if definition == "default" else names[:1]):
            result["clean"][definition][model] = {}
            for ch, channel in enumerate(CHANNELS):
                stats = {"a_frame_thresholds_m": rates(frames[:, definition_index, ch])}
                for scope, sub in (("all", np.ones(len(mask), bool)), ("full", mask)):
                    x = clean[sub, j, :, definition_index, ch]
                    stats[scope] = {"count": int(sub.sum()),
                        "b_start_thresholds_m": rates(x[:, 0]), "b_end_thresholds_m": rates(x[:, 1]),
                        "b_either_endpoint_thresholds_m": rates(x[:, :2].min(axis=1)),
                        "e_middle_thresholds_m": rates(x[:, 2])}
                result["clean"][definition][model][channel] = stats
    for ch, channel in enumerate(CHANNELS):
        result["noise"][channel] = {}
        for scope, sub in (("all", np.ones(len(mask), bool)), ("full", mask)):
            x = noisy[sub, :, :, ch]
            result["noise"][channel][scope] = {"draws": int(sub.sum()) * 8, "pairs": int(sub.sum()),
                "b_noisy_start_thresholds_m": rates(x[:, :, 0].reshape(-1)),
                "e_middle_thresholds_m": rates(x[:, :, 1].reshape(-1)),
                "any_of_eight_start_thresholds_m": rates(x[:, :, 0].min(axis=1)),
                "any_of_eight_middle_thresholds_m": rates(x[:, :, 1].min(axis=1))}
    return result


def percent(stats, thresholds):
    return "/".join(f"{100 * stats[str(t)]['fraction']:.2f}" for t in thresholds)


def quantile(value, scale=1):
    return "/".join(f"{scale * value['quantiles'][q]:.5g}" for q in ("0.5", "0.95"))


def verify_error_artifacts(run, published, expected_demos):
    arrays = {s: [[], []] for s in SUITES}
    paths = sorted((run / "outputs").glob("*.npz"))
    assert len(paths) == expected_demos
    for path in paths:
        suite, _, demo = path.stem.split("__")
        assert int(demo.split("_")[-1]) % 5 == 0
        with np.load(path, allow_pickle=False) as values:
            np.testing.assert_array_equal(values["models"], NAMES)
            for i, key in enumerate(("position_error_m", "orientation_error_rad")):
                a = values[key]
                assert a.shape == (5, len(values["starts"]), 8) and np.isfinite(a).all()
                arrays[suite][i].append(a)
    pooled = {s: [np.concatenate(a, axis=1) for a in arrays[s]] for s in SUITES}
    pooled["ALL"] = [np.concatenate([pooled[s][i] for s in SUITES], axis=1) for i in range(2)]
    for j, model in enumerate(NAMES):
        for suite, values in pooled.items():
            assert published[model][suite]["windows"] == values[0].shape[1]
            for i, key in enumerate(("position_error_m_by_step", "orientation_error_rad_by_step")):
                for k in range(8):
                    actual = np.quantile(values[i][j, :, k], [.5, .95])
                    expected = [published[model][suite][key][k]["quantiles"][p] for p in ("0.5", "0.95")]
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    return {"demos": len(paths), "windows": pooled["ALL"][0].shape[1], "all_P50_P95_recomputed": True}


def verify_smokes(reference_run, native_run):
    files = sorted((reference_run / "outputs").glob("*/*/demo_*.npz"))
    assert len(files) == 4
    count = 0
    for path in files:
        other = native_run / "outputs" / path.relative_to(reference_run / "outputs")
        with np.load(path, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
            for key in ("clean_threshold_witness_m", "noisy_threshold_witness_m", "a_threshold_witness_m"):
                for threshold in (0., .001, .002, .005, .01, .02, .05):
                    np.testing.assert_array_equal(a[key] < threshold, b[key] < threshold)
                    count += a[key].size
    return {"demos": len(files), "identical_threshold_decisions": count,
            "reference_run": str(reference_run), "native_run": str(native_run)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-run", type=Path, required=True)
    parser.add_argument("--scene-run", type=Path, required=True)
    parser.add_argument("--replay-run", type=Path, required=True)
    parser.add_argument("--fixture-run", type=Path, required=True)
    parser.add_argument("--history-run", type=Path, required=True)
    parser.add_argument("--reference-smoke", type=Path, required=True)
    parser.add_argument("--native-smoke", type=Path, required=True)
    args = parser.parse_args()
    for run in (args.calibration_run, args.scene_run, args.replay_run, args.fixture_run, args.history_run):
        assert (run / "logs/exit_code").read_text().strip() == "0", run
    cal = read(args.calibration_run / "outputs/calibration.json")
    replay = read(args.replay_run / "outputs/replay.json")
    runtime = read(args.scene_run / "outputs/scene_runtime.json")
    assert not runtime["smoke"]
    fixtures = read(args.fixture_run / "outputs/fixtures.json")
    assert not fixtures["smoke"] and fixtures["selected"] == cal["selected"]
    fixture_tasks = {t["suite"] + "/" + t["task"]: t for t in fixtures["tasks"] if t["targets"]}
    report = read(cal["l1c_report"])
    names = list(dict.fromkeys((cal["selected"], "M1", "M4")))
    result = {"calibration": cal, "replay": replay, "scene_runtime": runtime, "suites": {},
              "fixture_control": fixtures, "target_fixture_tasks": fixture_tasks, "validation": {}, "provenance": {}}
    result["fixture_control_source"] = "Only the separately verified l2_fixtures pass is used. The direct-name-only exploratory axis in scene NPZ files is discarded."
    result["M4_upstream_history_audit"] = read(args.history_run / "outputs/history_audit.json")
    result["error_artifact_checks"] = {
        "heldout": verify_error_artifacts(args.calibration_run, cal["heldout"], 130),
        "replay": verify_error_artifacts(args.replay_run, replay["models"], 80),
        "native_vs_python": verify_smokes(args.reference_smoke, args.native_smoke)}
    pools = []
    noise_n = 0
    noise_sum, noise_sumsq = np.zeros((8, 6)), np.zeros((8, 6))
    max_angle = 0.
    for suite in SUITES:
        paths = sorted((args.scene_run / "outputs" / suite).glob("*/*.npz"))
        assert len(paths) == (500 if suite == "libero_spatial" else 50)
        clean, noisy, frames, masks = [], [], [], []
        checks = disagreements = 0
        for path in paths:
            record = read(path.with_suffix(".json"))
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["models"], names)
                t = data["starts"]
                np.testing.assert_array_equal(t, np.arange(record["frames"] - 1))
                np.testing.assert_array_equal(data["full_window_mask"], (t >= 7) & (t + 8 < record["frames"]))
                for key in ("clean_threshold_witness_m", "noisy_threshold_witness_m", "a_threshold_witness_m"):
                    assert np.isfinite(data[key]).all()
                c, f = data["clean_threshold_witness_m"], data["a_threshold_witness_m"]
                # Discard the superseded direct-name-only exploratory control.
                c[:, :, :, 1] = c[:, :, :, 0]
                f[:, 1] = f[:, 0]
                task_key = suite + "/" + record["task"]
                if task_key in fixture_tasks:
                    alternate_path = args.fixture_run / "outputs" / suite / record["task"] / path.name
                    with np.load(alternate_path, allow_pickle=False) as alt:
                        np.testing.assert_array_equal(alt["starts"], t)
                        np.testing.assert_array_equal(alt["full_window_mask"], data["full_window_mask"])
                        c[:, 0, :, 1] = alt["clean_threshold_witness_m"]
                        f[:, 1] = alt["a_threshold_witness_m"]
                clean.append(c)
                noisy.append(data["noisy_threshold_witness_m"])
                frames.append(f)
                masks.append(data["full_window_mask"])
            checks += record["reference_pose_checks"]
            disagreements += record["l1c_start_threshold_disagreements"]
            noise_n += record["noise_samples_per_step"]
            noise_sum += record["noise_sum_by_step"]
            noise_sumsq += record["noise_sumsq_by_step"]
            max_angle = max(max_angle, record["max_noisy_network_rotvec_norm"])
        clean, noisy, frames, mask = map(np.concatenate, (clean, noisy, frames, masks))
        pooled = summarize(clean, noisy, frames, mask, names)
        expected = report["analysis"][suite]["statistics"]
        assert (len(frames), len(clean), int(mask.sum())) == (expected["frames"], expected["pairs"], expected["full_window_pairs"])
        # Excluding obstacles can never create a threshold violation.
        for threshold in (0., .002, .005, .01, .02, .05):
            assert np.all((clean[:, :, :, 1] < threshold) <= (clean[:, :, :, 0] < threshold))
            assert np.all((frames[:, 1] < threshold) <= (frames[:, 0] < threshold))
        result["suites"][suite] = pooled
        result["validation"][suite] = {"demos": len(paths), "frames": len(frames), "pairs": len(clean),
             "full_pairs": int(mask.sum()), "reference_pose_checks": checks, "l1c_start_threshold_disagreements": disagreements}
        pools.append((clean, noisy, frames, mask))
    result["suites"]["ALL"] = summarize(*(np.concatenate([p[i] for p in pools]) for i in range(4)), names)
    result["noise_physical"] = {"samples_per_step": noise_n,
        "mean_by_step_xyz_m_rotvec_rad": noise_sum / noise_n,
        "std_by_step_xyz_m_rotvec_rad": np.sqrt(noise_sumsq / noise_n - (noise_sum / noise_n) ** 2),
        "pooled_std_xyz_m_rotvec_rad": np.sqrt(noise_sumsq.sum(axis=0) / (8 * noise_n) - (noise_sum.sum(axis=0) / (8 * noise_n)) ** 2),
        "theoretical_std_xyz_m_rotvec_rad": cal["M4"]["physical_noise_std_xyz_m_rotvec_rad"],
        "maximum_noisy_network_rotvec_norm": max_angle}
    for run in (args.calibration_run, args.scene_run, args.replay_run, args.fixture_run, args.history_run):
        result["provenance"][str(run)] = {"commit": (run / "COMMIT").read_text().strip(), "snapshot": (run / "SNAPSHOT_ID").read_text().strip()}
    write_json(OUT / "l2_report.json", result)
    lines = ["L2 measured results. Percentages; strict <. P50/P95. G=gripper, U=gripper+held.",
             "All/full window counts below. ALL is the analyzed sample pooled, not an equal-suite or population estimate.",
             "CALIBRATION pooled heldout: k model position_mm_P50/P95 rotation_rad_P50/P95"]
    for k in range(8):
        for model, values in cal["heldout"].items():
            v = values["ALL"]
            lines.append(f"{k+1} {model} {quantile(v['position_error_m_by_step'][k], 1000)} {quantile(v['orientation_error_rad_by_step'][k])}")
    lines.append("CALIBRATION step8 per suite: suite model windows pos_mm_P50/P95 rot_rad_P50/P95")
    for suite in SUITES:
        for model, values in cal["heldout"].items():
            v = values[suite]
            lines.append(f"{suite} {model} {v['windows']} {quantile(v['position_error_m_by_step'][7], 1000)} {quantile(v['orientation_error_rad_by_step'][7])}")
    lines.append("REPLAY pooled f: k model position_mm_P50/P95 rotation_rad_P50/P95")
    for k in range(8):
        for model, values in replay["models"].items():
            v = values["ALL"]
            lines.append(f"{k+1} {model} {quantile(v['position_error_m_by_step'][k], 1000)} {quantile(v['orientation_error_rad_by_step'][k])}")
    for definition in DEFINITIONS:
        for model in (names if definition == "default" else [cal["selected"]]):
            lines.append(f"CLEAN {definition} {model}: suite channel scope N | b_start <0/2/5mm | b_end | b_either | e <0/1/2/5cm")
            for suite in (*SUITES, "ALL"):
                for channel in CHANNELS:
                    stats = result["suites"][suite]["clean"][definition][model][channel]
                    for scope in ("all", "full"):
                        s = stats[scope]
                        lines.append(f"{suite} {channel} {scope} {s['count']} | " + " | ".join([
                            percent(s[k], (0., .002, .005)) for k in ("b_start_thresholds_m", "b_end_thresholds_m", "b_either_endpoint_thresholds_m")]
                            + [percent(s['e_middle_thresholds_m'], (0., .01, .02, .05))]))
    lines.append("NOISE default selected: suite channel scope draws | start<0 | e<0/1/2/5cm | any-of-eight start<0 | any-of-eight e<0/1/2/5cm")
    for suite in (*SUITES, "ALL"):
        for channel in CHANNELS:
            for scope, s in result["suites"][suite]["noise"][channel].items():
                lines.append(f"{suite} {channel} {scope} {s['draws']} | " + " | ".join([
                    percent(s['b_noisy_start_thresholds_m'], (0.,)), percent(s['e_middle_thresholds_m'], (0., .01, .02, .05)),
                    percent(s['any_of_eight_start_thresholds_m'], (0.,)), percent(s['any_of_eight_middle_thresholds_m'], (0., .01, .02, .05))]))
    lines.append("a: suite channel frames | default <0/1/2/5cm | excluded <0/1/2/5cm")
    for suite in (*SUITES, "ALL"):
        for channel in CHANNELS:
            s = result["suites"][suite]
            lines.append(f"{suite} {channel} {s['frames']} | " + " | ".join(percent(s['clean'][d][cal['selected']][channel]['a_frame_thresholds_m'], (0., .01, .02, .05)) for d in DEFINITIONS))
    import json
    lines.append("target_fixture_tasks " + json.dumps({task: info["targets"] for task, info in fixture_tasks.items()}))
    for key in ("noise_physical", "validation", "error_artifact_checks", "provenance"):
        lines.append(key + " " + json.dumps(result[key], default=lambda x: x.tolist()))
    lines.append("M4_history " + json.dumps(cal["history_consistency"]))
    lines.append("M4_full_upstream_history " + json.dumps(result["M4_upstream_history_audit"]["suites"]["ALL"]))
    lines.append("M4_stats " + json.dumps(cal["M4"]))
    with (OUT / "handoff.txt").open("x") as file:
        file.write("\n".join(lines) + "\n")
    print("L2_REPORT_OK", cal["selected"], result["validation"], flush=True)


if __name__ == "__main__":
    main()
