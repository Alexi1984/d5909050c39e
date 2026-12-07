"""EGL and full transport costs on deterministic hold-pose workloads.

Real random-model responses are requested in socket mode, but deliberately not
executed: identical scene trajectories make the performance comparison useful.
No success rate is produced. Contact monitoring is the existing endpoint code.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scripts.server.libero_eval.contacts import ContactMonitor


def barrier(directory, case, worker, replicas):
    (directory / f"ready-{case}-{worker}").touch(exist_ok=False)
    deadline = time.monotonic() + 180
    go = directory / f"go-{case}"
    while not go.exists():
        if worker == 0 and len(list(directory.glob(f"ready-{case}-*"))) == replicas:
            go.touch(exist_ok=False)
            break
        if time.monotonic() > deadline:
            raise TimeoutError("worker barrier")
        time.sleep(.01)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", choices=("standard", "safe"), required=True)
    p.add_argument("--resolution", type=int, required=True)
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--replicas", type=int, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--port", type=int)
    p.add_argument("--steps", type=int, default=32)
    args = p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit(), "Select one GPU"
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    from benchmarks.libero.openwam2libero_interface import OpenWAMLiberoPolicy
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10") if args.benchmark == "standard" else (
        "safelibero_spatial", "safelibero_object", "safelibero_goal", "safelibero_long")
    policy = OpenWAMLiberoPolicy(port=args.port,
        image_slot_resize="none" if args.resolution == 128 else "lshape") if args.port else None
    rows = []
    try:
        for case, suite_name in enumerate(suites):
            creation = time.perf_counter()
            suite = benchmark.get_benchmark_dict()[suite_name](**({"safety_level": "II"} if args.benchmark == "safe" else {}))
            task = suite.get_task(0)
            states = suite.get_task_init_states(0)
            env = ControlEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                camera_heights=args.resolution, camera_widths=args.resolution,
                use_camera_obs=True, has_offscreen_renderer=True, camera_depths=False, render_gpu_device_id=1)
            try:
                create_seconds = time.perf_counter() - creation
                reset_started = time.perf_counter()
                env.seed(42)
                env.reset()
                obs = env.set_init_state(states[0])
                reset_seconds = time.perf_counter() - reset_started
                creation = time.perf_counter() - creation
                render_times = []
                original_render = env.sim.render
                def render(*a, **kw):
                    begin = time.perf_counter()
                    result = original_render(*a, **kw)
                    render_times.append(time.perf_counter() - begin)
                    return result
                env.sim.render = render
                hold = np.array([0.] * 6 + [-1.])
                wait = 20 if args.benchmark == "safe" else 10
                monitor = ContactMonitor(env, task.name)
                if policy:
                    policy.reset()
                for step in range(wait + 8):
                    if policy and step >= wait:
                        policy.act(obs, task.language)
                    obs, _, _, _ = env.step(hold)
                native = None
                if args.benchmark == "safe":
                    from scripts.server.safelibero.protocol import NativeCollision
                    native = NativeCollision(env.sim.model.joint_names, obs)
                assert obs["agentview_image"].shape == (args.resolution, args.resolution, 3)
                barrier(args.directory, case, args.worker, args.replicas)
                env_times, act_times, contact_times = [], [], []
                render_times.clear()
                start, cpu_start = time.perf_counter(), time.process_time()
                for step in range(args.steps):
                    begin = time.perf_counter()
                    if policy:
                        policy.act(obs, task.language)
                    act_times.append(time.perf_counter() - begin)
                    begin = time.perf_counter()
                    obs, _, _, _ = env.step(hold)
                    env_times.append(time.perf_counter() - begin)
                    begin = time.perf_counter()
                    monitor.sample(step)
                    if native:
                        native.sample(step, obs)
                    contact_times.append(time.perf_counter() - begin)
                end, cpu_end = time.perf_counter(), time.process_time()
                row = dict(suite=suite_name, task=task.name, initial_state=0, level="II" if args.benchmark == "safe" else None,
                    worker=args.worker, steps=args.steps, start=start, end=end, seconds=end-start,
                    process_cpu_seconds=cpu_end-cpu_start, creation_reset_seconds=creation,
                    create_seconds=create_seconds, reset_seconds=reset_seconds,
                    env_step_seconds=env_times, act_seconds=act_times, contact_seconds=contact_times,
                    render_seconds=render_times, render_calls=len(render_times), cameras=env.env.camera_names,
                    resolution=args.resolution, mode="socket_random_model_hold_actions" if policy else "egl_hold_actions")
                rows.append(row)
                print("SIM_PROBE", suite_name, args.worker, (end-start)/args.steps, flush=True)
            finally:
                env.close()
    finally:
        if policy:
            policy.close()
    with (args.directory / f"worker-{args.worker}.json").open("x") as stream:
        json.dump(rows, stream, indent=2)


if __name__ == "__main__":
    main()
