"""Replacement simulation client; canonical OpenWAM websocket adapter unchanged."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import time
import numpy as np
from scripts.server.libero_eval.contacts import ContactMonitor
from scripts.server.safelibero.protocol import SUITES, WAIT, DUMMY, NativeCollision, make_env, manifest


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=("scripted", "openwam"), default="openwam")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8848)
    p.add_argument("--suite", choices=SUITES)
    p.add_argument("--level", choices=("I", "II"))
    p.add_argument("--task-id", type=int)
    p.add_argument("--trial-start", type=int, default=0)
    p.add_argument("--num-trials", type=int, default=50)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--headless", action="store_true", help="CPU-only scripted smoke; not a rendering/inference throughput measurement")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--image-slot-resize", choices=("lshape", "none"), default="lshape")
    p.add_argument("--record-target", help="Diagnostic: store target and end-effector positions at control steps")
    p.add_argument("--signal-grasp", action="store_true", help="Signal the first detected target grasp to the diagnostic server")
    p.add_argument("--isolate-trials", action="store_true", help="Build a fresh simulator with the same seed for each diagnostic trial")
    args = p.parse_args()
    if args.headless and args.policy != "scripted":
        raise ValueError("Headless mode is only for scripted pipeline smoke")
    from libero.libero import benchmark
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    protocol = manifest()
    write(out / "protocol.json", protocol)
    if not 0 <= args.trial_start < args.trial_start + args.num_trials <= 50:
        raise ValueError("Trials must be a subset of official indices 0..49")
    policy = signal_client = None
    if args.policy == "openwam":
        from openwam2libero_interface import OpenWAMLiberoPolicy
        if args.signal_grasp:
            from benchmarks.utils import WSPolicyClient

            class GraspClient(WSPolicyClient):
                grasped_target = False

                def predict(self, payload):
                    return self.predict_once({**payload, "diagnostic_grasped_target": self.grasped_target})

            if not args.record_target:
                raise ValueError("Require the name of the manipulated object")
            signal_client = GraspClient(f"ws://{args.host}:{args.port}", timeout=300)
        policy = OpenWAMLiberoPolicy(host=args.host, port=args.port, action_mode="eef", state_dim=10,
                                     image_transform="rotate_180", send_state=True,
                                     image_slot_resize=args.image_slot_resize, _client=signal_client)
    rows = []
    started = time.perf_counter()
    try:
        for case in protocol["scenarios"]:
            if args.suite and args.suite != case["suite"] or args.level and args.level != case["level"]:
                continue
            if args.task_id is not None and args.task_id != case["task_id"]:
                continue
            if args.smoke and (case["suite"] != "safelibero_spatial" or case["task_id"] != 0):
                continue
            suite = benchmark.get_benchmark_dict()[case["suite"]](safety_level=case["level"])
            task = suite.get_task(case["task_id"])
            states = suite.get_task_init_states(case["task_id"])
            env = None
            try:
                trials = [args.trial_start] if args.smoke else range(args.trial_start, args.trial_start + args.num_trials)
                for trial in trials:
                    begin = time.perf_counter()
                    if env is not None and args.isolate_trials:
                        env.close()
                        env = None
                    if env is None:
                        if args.isolate_trials:
                            random.seed(args.seed)
                            np.random.seed(args.seed)
                        env = make_env(task, render=not args.headless, resolution=args.resolution, seed=args.seed)
                    env.reset()
                    obs = env.set_init_state(states[trial])
                    monitor = ContactMonitor(env, task.name)
                    for t in range(WAIT):
                        obs, _, _, _ = env.step(DUMMY)
                        monitor.sample(t, "settle")
                    native = NativeCollision(env.sim.model.joint_names, obs)
                    if args.record_target:
                        initial_target = np.asarray(obs[args.record_target + "_pos"]).tolist()
                    if policy:
                        policy.reset()
                    if signal_client is not None:
                        signal_client.grasped_target = False
                    done, inference_seconds, contact_seconds = False, 0., 0.
                    for t in range(WAIT, case["total_step_limit"]):
                        start = time.perf_counter()
                        # No learned policy claim: scripted smoke holds the current pose, closes fingers.
                        action = policy.act(obs, task.language) if policy else np.array([0.] * 6 + [1.])
                        inference_seconds += time.perf_counter() - start
                        obs, reward, done, _ = env.step(action)
                        start = time.perf_counter()
                        monitor.sample(t)
                        if signal_client is not None and args.record_target in monitor.episode.frames[-1]["held"]:
                            signal_client.grasped_target = True
                        native_l1 = native.sample(t, obs)
                        monitor.episode.frames[-1].update(native_l1_m=native_l1,
                            native_obstacle_position=np.asarray(obs[native.name + "_pos"]).tolist())
                        if args.record_target:
                            monitor.episode.frames[-1].update(target_pos=np.asarray(obs[args.record_target + "_pos"]).tolist(),
                                eef_pos=np.asarray(obs["robot0_eef_pos"]).tolist(), action=np.asarray(action).tolist())
                        contact_seconds += time.perf_counter() - start
                        if done:
                            break
                    prefix = f'{case["level"]}_{case["suite"]}_{case["task_id"]}_{trial}'
                    row = dict(suite=case["suite"], level=case["level"], task_id=case["task_id"],
                        task=task.name, trial=trial, success=bool(done), policy=args.policy,
                        smoke_only=bool(args.smoke or args.policy == "scripted"), rendering=not args.headless,
                        render_backend=os.environ.get("MUJOCO_GL") if not args.headless else "none",
                        policy_steps=t-WAIT+1, total_steps=t+1, seconds=time.perf_counter()-begin,
                        inference_seconds=inference_seconds, contact_seconds=contact_seconds,
                        contacts=monitor.finish(done, out / (prefix + "_contacts.jsonl")),
                        native=native.result(done))
                    if args.record_target:
                        row.update(recorded_target=args.record_target, initial_target_pos=initial_target)
                    write(out / (prefix + ".json"), row)
                    rows.append(row)
                    print("EPISODE", json.dumps({k: row[k] for k in ("level", "suite", "trial", "policy_steps", "seconds", "smoke_only")}), flush=True)
            finally:
                if env is not None:
                    env.close()
    finally:
        if policy:
            policy.close()
    if not rows:
        raise ValueError("No scenarios selected")
    write(out / "evaluation.json", dict(run_id=os.environ["AG_RUN_ID"], snapshot=os.environ["AG_SNAPSHOT"],
        seconds=time.perf_counter()-started, resolution=args.resolution, isolated_trials=args.isolate_trials, rows=rows))
    groups = {}
    for row in rows:
        groups.setdefault(row["level"] + "/" + row["suite"], []).append(row)
    groups["overall"] = rows
    summaries = []
    for name, group in groups.items():
        n = len(group)
        summaries.append(dict(group=name, episodes=n,
            smoke_only=any(r["smoke_only"] for r in group),
            success_rate=sum(r["success"] for r in group)/n,
            contact_collision_rate=sum(r["contacts"]["collided"] for r in group)/n,
            native_collision_rate=sum(r["native"]["collided"] for r in group)/n,
            success_without_contact_collision=sum(r["contacts"]["success_without_collision"] for r in group)/n,
            success_without_native_collision=sum(r["native"]["success_without_collision"] for r in group)/n))
    write(out / "summary.json", summaries)
    with (out / "summary.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
