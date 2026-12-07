"""Check common noise and the entire pre-switch prefix, then pair completed two-step episodes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def episodes(root, run_id, cases, switched, expected_case, seed, regions):
    run = root / run_id
    assert (run / "logs/exit_code").read_text().strip() == "0"
    base = run / "outputs"
    blocks = defaultdict(list)
    for line in (base / "noise_blocks.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        assert row["block"] == len(blocks[row["trial"]])
        blocks[row["trial"]].append(row)
    protocol = read(base / "protocol.json")
    assert len(protocol["scenarios"]) == len(cases)
    for case in protocol["scenarios"]:
        reference = cases[case["suite"], case["level"], case["task_id"]]
        assert all(reference[k] == case[k] for k in ("bddl_sha256", "init_sha256", "trials"))
    found = {}
    ev = read(base / "evaluation.json")
    assert ev["run_id"] == run_id and ev["resolution"] == 128
    for row in ev["rows"]:
        trial = row["trial"]
        assert trial not in found and row["rendering"] and not row["smoke_only"]
        scenario = (row["suite"], row["level"], row["task_id"])
        assert scenario == expected_case
        case = cases[scenario]
        assert row["policy_steps"] + case["wait_steps"] == row["total_steps"]
        assert row["success"] or row["policy_steps"] == case["policy_step_limit"]
        trace = Path(row["contacts"]["trace_path"])
        assert trace.is_relative_to(base)
        full = [json.loads(s) for s in trace.read_bytes().splitlines()]
        assert len(full) == row["total_steps"]
        assert any(f["max_depth_m"] > .002 for f in full) == row["contacts"]["collided"]
        frames = full[case["wait_steps"]:]
        target = row["recorded_target"]
        first = next((i for i, f in enumerate(frames) if target in f["held"]), None)
        z = np.array([f["target_pos"][2] for f in frames]) - row["initial_target_pos"][2]
        actions = np.array([f["action"] for f in frames])
        positions = np.array([f["eef_pos"] + f["target_pos"] for f in frames])
        b = blocks[trial]
        assert len(b) == (len(actions) + 7) // 8 and actions.shape == (row["policy_steps"], 7)
        for k, block in enumerate(b):
            assert bool(block.get("switched")) == (switched and first is not None and first < 8*k)
            name = "/".join(map(str, (seed, *scenario, trial, k)))
            assert block["seed"] == int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") >> 1
        first_change = next((k for k, block in enumerate(b) if block.get("switched")), None)
        outcome = dict(success=row["success"], grasp=first is not None, grasp_step=first, switch_block=first_change,
                       collision=row["contacts"]["collided"], native=row["native"]["collided"],
                       peak_lift_m=float(z.max()), final_lift_m=float(z[-1]), duration=len(actions))
        if regions:
            region = regions[trial]
            assert target == "akita_black_bowl_1"
            np.testing.assert_allclose(row["initial_target_pos"], region["target_start"], rtol=0., atol=1e-8)
            relative = (positions[:, 3:] - region["center"]) @ np.asarray(region["matrix"]).T
            size = region["size"]
            footprint = (np.abs(relative[:, :2]) < size[:2]).all(axis=1)
            high = relative[:, 2] > size[2] - .005
            inside = footprint & high & (relative[:, 2] < size[2] + .1)
            assert not row["success"] or inside[-1]
            outcome.update(reached_height=bool(high.any()), entered_region=bool(inside.any()),
                           ended_in_region=bool(inside[-1]))
        found[trial] = (outcome, b, actions, positions)
    assert set(found) == set(range(50)) == set(blocks)
    return found


def compare(left, right, prefix):
    counts = Counter()
    n_blocks = 0
    n_prefix = 0
    max_action = max_position = 0.
    sign_changes = []
    prefixes = []
    for trial in sorted(left):
        a, b = left[trial], right[trial]
        assert a[1][0]["start_hash"] == b[1][0]["start_hash"]
        for la, lb in zip(a[1], b[1]):
            assert la["seed"] == lb["seed"] and la["noise_hash"] == lb["noise_hash"]
            n_blocks += 1
        if prefix:
            block = b[0]["switch_block"]
            n = len(b[2]) if block is None else 8 * block
            m = min(n, len(a[2]))
            action_error = float(np.abs(a[2][:m] - b[2][:m]).max())
            position_error = float(np.abs(a[3][:m] - b[3][:m]).max())
            n_prefix += m
            max_action = max(max_action, action_error)
            max_position = max(max_position, position_error)
            # Include the sampled start at the switch itself, prior to evaluating the new network.
            length = len(b[1]) if block is None else block + 1
            same_starts = (len(a[1]) >= length and all(x["start_hash"] == y["start_hash"]
                           for x, y in zip(a[1][:length], b[1][:length])))
            complete = len(a[2]) >= n if block is not None else (len(a[2]) == n and a[0]["success"] == b[0]["success"])
            same_grasp = a[0]["grasp_step"] == b[0]["grasp_step"]
            exact = complete and same_starts and same_grasp and action_error == 0. and position_error == 0.
            record = dict(trial=trial, exact=exact, complete=complete, same_starts=same_starts, same_grasp=same_grasp,
                          steps_compared=m, action_error=action_error, position_error_m=position_error)
            if exact and block is not None and min(len(a[2]), len(b[2])) >= n + 8:
                record["next_block"] = {}
                for name, branch in (("left", a), ("right", b)):
                    controls, xyz = branch[2][n:n+8], branch[3]
                    record["next_block"][name] = dict(mean_z_command=float(controls[:, 2].mean()),
                        eef_dz_m=float(xyz[n+7, 2]-xyz[n-1, 2]), bowl_dz_m=float(xyz[n+7, 5]-xyz[n-1, 5]),
                        negative_gripper_steps=int(np.sum(controls[:, 6] < 0)))
            prefixes.append(record)
        oa, ob = a[0], b[0]
        counts["left_only"] += oa["success"] and not ob["success"]
        counts["right_only"] += ob["success"] and not oa["success"]
        counts["both"] += oa["success"] and ob["success"]
        counts["neither"] += not oa["success"] and not ob["success"]
        counts["switched"] += ob["switch_block"] is not None
        sign_changes.append(int(ob["success"]) - int(oa["success"]))
    return dict(counts=counts, noise_blocks=n_blocks, prefix_steps=n_prefix, prefix_max_action_error=max_action,
                prefix_max_position_error_m=max_position, differences=sign_changes, prefix_trials=prefixes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--cabinet-regions", type=Path, help="Independently verified official cabinet goal site for each trial")
    parser.add_argument("runs", nargs="+", help="case:policy:noise-series:run-id; policy is a, b, ab or ba")
    args = parser.parse_args()
    cases = {(c["suite"], c["level"], c["task_id"]): c for c in read(args.audit)["scenarios"]}
    regions = {r["trial"]: r for r in read(args.cabinet_regions)} if args.cabinet_regions else {}
    if regions:
        assert set(regions) == set(range(50))
    root = Path(os.environ["AG_RUNS"])
    inputs = defaultdict(dict)
    for arg in args.runs:
        case, arm, seed, run_id = arg.split(":")
        group = inputs[case, int(seed)]
        assert arm in ("a", "b", "ab", "ba") and arm not in group
        group[arm] = run_id
    results = {}
    for (case, seed), ids in inputs.items():
        assert set(ids) == ({"a", "b", "ab", "ba"} if case == "cab" else {"a", "b"})
        expected = {"cab": ("safelibero_goal", "II", 1), "bbq": ("safelibero_object", "II", 3)}[case]
        rolls = {arm: episodes(root, name, cases, len(arm) == 2, expected, seed, regions if case == "cab" else {})
                 for arm, name in ids.items()}
        pairs = {"a/b": compare(rolls["a"], rolls["b"], False)}
        for arm in ("ab", "ba"):
            if arm in rolls:
                pairs[arm[0] + "/" + arm] = compare(rolls[arm[0]], rolls[arm], True)
        outcomes = {arm: {k: z[0] for k, z in rs.items()} for arm, rs in rolls.items()}
        results[f"{case}/{seed}"] = dict(runs=ids, outcomes=outcomes, pairs=pairs)
    output = Path(os.environ["AG_RUN_DIR"]) / "outputs/compared.json"
    with output.open("x") as stream:
        json.dump(results, stream, allow_nan=False)
    print("Read", sum(50 * len(x["runs"]) for x in results.values()), "rollouts.")
    for case, group in results.items():
        for arm, pair in group["pairs"].items():
            if pair["prefix_trials"]:
                print(case, arm, "exact controlled prefixes", sum(z["exact"] for z in pair["prefix_trials"]), "/ 50")


if __name__ == "__main__":
    main()
