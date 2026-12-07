"""Resolve BDDL target regions to fixed fixtures and recompute the control.

This separate pass supersedes the direct-name-only exploratory control saved
by l2_scene. Default geometry/noisy results from that run remain unchanged.
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import h5py
import numpy as np

from common import OUT, ROOT, SUITES, load_demo, make_env, save_npz, write_json
from l2_calibrate import read
from l2_distance import ThresholdDistances
from l2_mapping import A2AScale, command_blocks, history, increments, integrate_batch, predict, previous_delta
from l2_native import build_native
from l2_scene import evaluate_pair


def fixture_targets(problem):
    categories = {name: category for category, names in problem["fixtures"].items() for name in names}
    result = {}
    for entry in problem["obj_of_interest"]:
        owner = problem["regions"].get(entry, {}).get("target", entry)
        if owner in categories:
            result[entry] = {"fixture": owner, "category": categories[owner],
                             "via_region": entry in problem["regions"]}
    return result


def belongs_to_body(model, geom, root):
    body = int(model.geom_bodyid[geom])
    while body:
        if body == root:
            return True
        body = int(model.body_parentid[body])
    return body == root


class FixtureDistances(ThresholdDistances):
    def __init__(self, env):
        super().__init__(env)
        self.resolved = fixture_targets(env.parsed_problem)
        self.removed = {}
        for info in self.resolved.values():
            owner = info["fixture"]
            if owner in self.removed:
                continue
            if owner in env.fixtures_dict:
                root = env.obj_body_id[owner]
                assert root > 0
                ids = [int(g) for g in self.obstacles if belongs_to_body(self.model, int(g), root)]
                assert set(self.groups[owner]).issubset(ids)
            else:
                # LIBERO_Tabletop_Manipulation skips arena table construction
                # in fixtures_dict. Its BDDL main_table is the L1c table group.
                assert owner == "main_table" and info["category"] == "table", info
                ids = list(map(int, self.groups["table"]))
            assert ids, info
            self.removed[owner] = ids
        removed = {g for ids in self.removed.values() for g in ids}
        self.groups = {name: np.asarray([g for g in ids if int(g) not in removed], int)
                       for name, ids in self.groups.items() if any(int(g) not in removed for g in ids)}
        self.group_names = list(self.groups)
        self.obstacles = np.concatenate(list(self.groups.values()))
        self.removed_names = {name: [self.names[g] for g in ids] for name, ids in self.removed.items()}


def one_task(job):
    filename, source_dir, calibration_file, smoke = job
    started = time.perf_counter()
    path, source_dir = Path(filename), Path(source_dir)
    cal = read(calibration_file)
    a2a = A2AScale(cal["M4"]["path"])
    records = []
    with h5py.File(path, "r") as handle:
        env = make_env(handle["data"], path.parent.name, path.name)
        targets = fixture_targets(env.parsed_problem)
        if not targets:
            env.close()
            return {"suite": path.parent.name, "task": path.stem, "targets": {}, "demos": 0}
        directory = OUT / path.parent.name / path.stem
        directory.mkdir(parents=True)
        files = sorted(source_dir.glob("*.npz"), key=lambda p: int(p.stem.split("_")[-1]))
        if smoke:
            files = files[:1]
        for source in files:
            begin = time.perf_counter()
            demo = handle["data"][source.stem]
            load_demo(env, demo)
            distance = FixtureDistances(env)
            with np.load(source, allow_pickle=False) as prior:
                pos, rot = prior["eef_position"], prior["eef_rotation"]
            states, actions = demo["states"][()], demo["actions"][()]
            delta = increments(pos, rot)
            u = np.stack([env.robots[0].controller.scale_action(a[:6]) for a in actions])
            starts = np.arange(len(pos) - 1)
            if smoke:
                starts = np.unique(np.linspace(0, len(pos) - 2, 9, dtype=int))
            future = predict(cal["selected"], command_blocks(u, starts), previous_delta(delta, starts), cal["models"], a2a)
            clean = np.empty((len(starts), 3, 2))
            frames = np.empty((len(pos), 2))
            checks = 0
            for row, t in enumerate(starts):
                env.sim.set_state_from_flattened(states[t])
                env.sim.forward()
                distance.context()
                past = history(delta, t)
                for j, block in enumerate((past, future[row])):
                    pp, rr = integrate_batch(block, pos[t], rot[t])
                    value = distance.classify(pp, rr, alternate=False)
                    clean[row, j] = value[0]
                    if row in {0, len(starts) // 2, len(starts) - 1}:
                        checks += distance.verify(pp, rr, value)
                value, pp, rr = evaluate_pair(distance, past, future[row], pos[t], rot[t], alternate=False)
                clean[row, 2] = value[0]
                if row == len(starts) // 2:
                    checks += distance.verify(pp, rr, value)
            for t, state in enumerate(states):
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                distance.context()
                groups, carried = distance.query(by_group=True)
                frames[t] = np.min(groups), carried
            save_npz(directory / (source.stem + ".npz"), starts=starts,
                     clean_threshold_witness_m=clean, a_threshold_witness_m=frames,
                     full_window_mask=(starts >= 7) & (starts + 8 < len(pos)))
            record = {"suite": path.parent.name, "task": path.stem, "demo": source.stem,
                      "targets": targets, "removed_collision_geoms": distance.removed_names,
                      "pairs": len(starts), "frames": len(pos), "reference_pose_checks": checks,
                      "seconds": time.perf_counter() - begin}
            write_json(directory / (source.stem + ".json"), record)
            records.append(record)
            print("FIXTURE_DEMO", path.parent.name, path.stem, source.stem, record["seconds"], flush=True)
        env.close()
    return {"suite": path.parent.name, "task": path.stem, "targets": targets,
            "demos": len(records), "seconds": time.perf_counter() - started,
            "removed_collision_geoms": records[0]["removed_collision_geoms"],
            "reference_pose_checks": sum(r["reference_pose_checks"] for r in records)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert 1 <= args.workers <= (os.cpu_count() or 1)
    build_native()
    cal = read(args.calibration)
    report = read(cal["l1c_report"])
    jobs = []
    for suite in SUITES:
        root = Path(report["analysis"][suite]["run"]) / "outputs" / suite
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            jobs.append((str(ROOT / suite / (directory.name + ".hdf5")), str(directory), str(args.calibration), args.smoke))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = list(pool.map(one_task, jobs))
    write_json(OUT / "fixtures.json", {"calibration": str(args.calibration), "smoke": args.smoke,
        "selected": cal["selected"], "workers": args.workers, "tasks": tasks,
        "wall_seconds": time.perf_counter() - started,
        "definition": "Resolve obj_of_interest region names through parsed_problem.regions[entry].target; use BDDL fixtures, including main_table when its region is a target. Remove all default-obstacle collision geoms in the fixture root-body subtree, including collision-enabled visual geoms in fixed_world. main_table maps to the unchanged L1c table group. Default obstacle definition is unchanged. No name-prefix heuristic."})
    print("L2_FIXTURES_OK", sum(t["demos"] for t in tasks), flush=True)


if __name__ == "__main__":
    main()
