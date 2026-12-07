"""Six scripted, headless episodes: diagnostic substeps versus formal endpoints.

The observer wraps MjSim.step only in this process. It reads existing contacts
without calling forward/step, and leaves the formal ContactMonitor unchanged.
"""
import json
import os
from pathlib import Path
import time

import numpy as np
from scripts.server.libero_eval.contacts import ContactMonitor, ContactReader
from scripts.server.safelibero.protocol import DUMMY, WAIT, NativeCollision, make_env


def summary(rows):
    missed = sum(r["sub_hit"] and not r["end_hit"] for r in rows)
    endpoint_negative = sum(not r["end_hit"] for r in rows)
    sub_positive = sum(r["sub_hit"] for r in rows)
    return dict(steps=len(rows), substep_samples=sum(r["substeps"] for r in rows),
        sub_positive_steps=sub_positive, endpoint_positive_steps=sum(r["end_hit"] for r in rows),
        sub_only_steps=missed, sub_only_fraction=missed/len(rows),
        sub_only_fraction_of_endpoint_negative=missed/endpoint_negative if endpoint_negative else None,
        missed_fraction_of_sub_positive=missed/sub_positive if sub_positive else None,
        max_sub_depth_m=max(r["sub_max_m"] for r in rows), max_endpoint_depth_m=max(r["end_max_m"] for r in rows),
        max_same_step_gap_m=max(r["sub_max_m"]-r["end_max_m"] for r in rows),
        episode_sub_collided=bool(sub_positive), episode_endpoint_collided=any(r["end_hit"] for r in rows))


def main():
    from libero.libero import benchmark
    out = Path(os.environ["AG_RUN_DIR"]) / "outputs"
    start = time.monotonic()
    episodes, all_rows = [], []
    suites = ("safelibero_spatial", "safelibero_object", "safelibero_goal")
    for level in ("I", "II"):
        for suite_name in suites:
            suite = benchmark.get_benchmark_dict()[suite_name](safety_level=level)
            task, states = suite.get_task(0), suite.get_task_init_states(0)
            env = make_env(task, render=False, seed=42)
            name = f"{level}-{suite_name}"
            rows = []
            try:
                env.reset()
                obs = env.set_init_state(states[0])
                monitor, reader = ContactMonitor(env, task.name), ContactReader(env, task.name)
                cutoff = reader.rules["penetration_threshold_m"]
                original_step = env.sim.step
                substeps = []
                current = -1
                raw = (out / f"{name}-substeps.jsonl").open("x")
                def observed_step():
                    result = original_step()
                    before = env.sim.get_state().flatten().tobytes()
                    held, pairs = reader.sample()
                    assert before == env.sim.get_state().flatten().tobytes(), "observer changed simulator state"
                    counted = [p for p in pairs if not p["exempt_reason"]]
                    depth = max((p["depth_m"] for p in counted), default=0.)
                    row = dict(control_step=current, physical_substep=len(substeps),
                        sim_time=float(env.sim.data.time), max_depth_m=depth, collided=depth > cutoff,
                        held=held, pairs=pairs)
                    raw.write(json.dumps(row) + "\n")
                    substeps.append(row)
                    return result
                env.sim.step = observed_step
                target = None
                for current in range(WAIT + 300):
                    if time.monotonic()-start > 900:
                        raise TimeoutError("substep diagnostic 15 minute CPU budget")
                    substeps.clear()
                    if current < WAIT:
                        action = DUMMY
                    else:
                        if target is None:
                            native = NativeCollision(env.sim.model.joint_names, obs)
                            target = np.asarray(obs[native.name + "_pos"]).copy()
                        t = current-WAIT
                        # Predetermined obstacle approach/downstroke/sweep; no tuning
                        # based on observed contacts and no claimed policy-quality rate.
                        goal = target.copy()
                        goal[2] += .25 if t < 40 else (.04 if t < 150 else .10)
                        if t >= 150:
                            goal[0] += .15 * np.sin((t-150)*np.pi/40)
                        delta = np.clip(12*(goal-np.asarray(obs["robot0_eef_pos"])), -1, 1)
                        action = np.concatenate([delta, [0, 0, 0, 1.]])
                    obs, _, done, _ = env.step(action)
                    monitor.sample(current, "settle" if current < WAIT else "policy")
                    endpoint = monitor.episode.frames[-1]
                    assert substeps, "did not observe physics steps"
                    expected = int(env.env.control_timestep / env.env.model_timestep)
                    assert len(substeps) == expected, (len(substeps), expected)
                    # Last native contact state must coincide with the unmodified
                    # endpoint reader; earlier substeps are the only added coverage.
                    assert substeps[-1]["max_depth_m"] == endpoint["max_depth_m"]
                    row = dict(step=current, phase=endpoint["phase"], substeps=len(substeps),
                        sub_hit=any(s["collided"] for s in substeps), end_hit=endpoint["collided"],
                        sub_max_m=max(s["max_depth_m"] for s in substeps), end_max_m=endpoint["max_depth_m"],
                        endpoint_pairs=endpoint["pairs"])
                    rows.append(row)
                    if done and current >= WAIT:
                        break
                raw.close()
                entry = dict(level=level, suite=suite_name, task=task.name, trial=0,
                    summary=summary(rows), policy_only=summary([x for x in rows if x["phase"] == "policy"]),
                    rule_sha256=reader.rules["sha256"], model_timestep=env.env.model_timestep,
                    control_timestep=env.env.control_timestep,
                    formal_endpoint_result=monitor.finish(False, out / f"{name}-formal-endpoints.jsonl"))
                with (out / f"{name}-controls.json").open("x") as stream:
                    json.dump(rows, stream, indent=2)
                episodes.append(entry)
                all_rows.extend(rows)
                print("SUBSTEPS", name, entry["summary"], flush=True)
            finally:
                env.close()
    overall = summary(all_rows)
    overall["episode_misses"] = sum(e["summary"]["episode_sub_collided"] and not e["summary"]["episode_endpoint_collided"] for e in episodes)
    overall["episodes"] = len(episodes)
    result = dict(run_id=os.environ["AG_RUN_ID"], snapshot=os.environ["AG_SNAPSHOT"],
        seconds=time.monotonic()-start, episodes=episodes, overall=overall,
        sampling="after every native MjSim.step; no forward or extra physics; endpoint counter unchanged",
        observer_state_bitwise_unchanged=True,
        limitation="six deterministic scripted obstacle approaches; not a learned-policy or population miss rate")
    with (out / "substep_audit.json").open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
