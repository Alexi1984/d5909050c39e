"""Run one SafeLIBERO suite and level with a trained policy and the official 128px camera."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf
from benchmarks.libero.scheduler import ServerProcess, _wait_for_servers
from protocol import SUITES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weight", type=Path)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("level", choices=("I", "II"))
    parser.add_argument("port", type=int)
    parser.add_argument("--task-id", type=int, choices=range(4))
    parser.add_argument("--num-trials", type=int, default=50)
    parser.add_argument("--trial-start", type=int, default=0)
    parser.add_argument("--paired-noise-seed", type=int, help="Diagnostic: match the noise at each replan by scenario and trial")
    parser.add_argument("--record-target", help="Record task-object and end-effector positions in the control trace")
    parser.add_argument("--after-grasp-weight", type=Path, help="Diagnostic: switch the EMA velocity network at the next replan after grasp")
    parser.add_argument("--isolate-trials", action="store_true", help="Use a freshly initialized simulator for each paired trial")
    parser.add_argument("--hold-next-grasp-block", action="store_true",
                        help="Keep the gripper closed for the first newly generated block after target grasp")
    args = parser.parse_args()
    if not args.weight.is_file() or not args.weight.name.startswith("checkpoint_step_"):
        parser.error(f"Missing policy checkpoint {args.weight}")
    card = os.environ["CUDA_VISIBLE_DEVICES"]
    if not card.isascii() or not card.isdigit():
        parser.error("Select one GPU")
    ckpt_dir = args.weight.parent
    cfg = OmegaConf.load(ckpt_dir / "config.yaml")
    steps = cfg.model.architecture.num_sampling_steps
    code = Path(__file__).resolve().parent
    cli = Path(os.environ["OPENWAM_CODE"]) / "scripts/deploy.py"
    command = [sys.executable, str(cli), "--ckpt-dir", str(ckpt_dir),
               "--ckpt-name", args.weight.name, "--device", "cuda:0",
               "--host", "127.0.0.1", "--port", str(args.port), "--denoise-steps", str(steps),
               "--denoise-mode", "sync", "--inference-mode", "sync", "--inference-horizon", "8",
               "--compile-enabled", "false", "optimization.dit_cache.enabled=false", "optimization.decode_video=false"]
    if args.paired_noise_seed is not None:
        if args.task_id is None or steps != 2:
            parser.error("Paired replay requires a single task and a two-step checkpoint")
        command[1:2] = [str(code / "paired_noise_server.py"), str(args.paired_noise_seed),
                        args.suite, args.level, str(args.task_id), str(args.trial_start)]
    data = ["bash", str(code / "run.sh"), str(code / "evaluate.py"), "--policy", "openwam",
            "--suite", args.suite, "--level", args.level, "--port", str(args.port),
            "--resolution", "128", "--image-slot-resize", "none",
            "--trial-start", str(args.trial_start), "--num-trials", str(args.num_trials)]
    if args.task_id is not None:
        data.extend(["--task-id", str(args.task_id)])
    if args.record_target:
        data.extend(["--record-target", args.record_target])
    if args.isolate_trials:
        if args.paired_noise_seed is None:
            parser.error("--isolate-trials is only for matched-noise diagnostics")
        data.append("--isolate-trials")
    server_env = os.environ.copy()
    if args.hold_next_grasp_block:
        if args.after_grasp_weight or not args.record_target or not args.isolate_trials:
            parser.error("The gripper intervention requires an isolated single-policy target-grasp replay")
        server_env["AG_HOLD_NEXT_GRASP_BLOCK"] = "1"
        data.append("--signal-grasp")
    if args.after_grasp_weight:
        if not args.record_target or args.paired_noise_seed is None or not args.after_grasp_weight.is_file():
            parser.error("--after-grasp-weight requires a valid weight, --paired-noise-seed and --record-target")
        server_env["AG_AFTER_GRASP_WEIGHT"] = str(args.after_grasp_weight)
        data.append("--signal-grasp")
    logfile = Path(os.environ["AG_RUN_DIR"]) / "logs/policy.log"
    with logfile.open("x") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=server_env)
        try:
            _wait_for_servers([ServerProcess(int(card), 0, args.port, server, log)], "127.0.0.1", 300)
            subprocess.run(data, check=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
