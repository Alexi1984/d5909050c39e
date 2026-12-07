"""Use the production two-step policy with trial- and block-matched source noise."""
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
import sys

import torch
from openwam.deploy.server import PolicyServer, _build_argparser, build_server_from_config, resolve_deploy_args
from openwam.deploy.model_loader import load_from_checkpoint_dir


class PairedNoiseServer(PolicyServer):
    def __init__(self, server, series, scenario, trial_start, trace, after_grasp=None, gripper_trace=None):
        super().__init__(server.engine, server.cfg)
        self.trial = trial_start - 1
        self.block = 0
        self.series = series
        self.scenario = scenario
        self.trace = trace
        model = self.engine.architecture
        self.initial_net = model.ema_net
        self.after_grasp = after_grasp
        self.gripper_trace = gripper_trace
        self.hold_block = None
        if (model.variant, model.flow_geometry, model.solver, model.num_sampling_steps) != ("a2a_dit", "so3", "euler", 2):
            raise ValueError("Expected the original two-step A2A model")
        if tuple(model.source.noise_dims) != (9,):
            raise ValueError("Expected the independent gripper noise channel used by both policies")
        original = model.source.sample_state

        def sample(target, history):
            key = f"{self.series}/{self.scenario}/{self.trial}/{self.block}"
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") >> 1
            with torch.cuda.device(target.device):
                torch.cuda.manual_seed(seed)
                state = original(target, history)
            state_bytes = [v.detach().contiguous().cpu().numpy().tobytes() for v in state]
            row = dict(trial=self.trial, block=self.block, seed=seed, switched=model.ema_net is not self.initial_net,
                       noise_hash=hashlib.sha256(state_bytes[2]).hexdigest(),
                       start_hash=hashlib.sha256(b"".join(state_bytes)).hexdigest())
            self.trace.write(json.dumps(row) + "\n")
            self.block += 1
            return state

        model.source.sample_state = sample

    def reset(self):
        super().reset()
        self.trial += 1
        self.block = 0
        self.hold_block = None
        self.engine.architecture.ema_net = self.initial_net

    def predict(self, obs):
        grasped = obs.pop("diagnostic_grasped_target") if self.after_grasp is not None or self.gripper_trace else False
        if grasped and self.after_grasp is not None:
            self.engine.architecture.ema_net = self.after_grasp
        step = self._request_count
        if self.gripper_trace and grasped and self.hold_block is None:
            self.hold_block = (step + 7) // 8
        response = super().predict(obs)
        if self.gripper_trace and step // 8 == self.hold_block:
            action = response["action"]
            raw = action[9]
            history = self._policy._action_history[-1]
            assert len(action) == 10 and math.isfinite(raw) and history[9] == raw
            # The native open-scale channel is continuous. Reverse only opening commands;
            # preserve the magnitude of the original and the history of executed actions.
            if raw > 0.:
                action[9] = -raw
                history[9] = -raw
            self.gripper_trace.write(json.dumps(dict(trial=self.trial, step=step, raw_open=raw > 0.)) + "\n")
        return response


def main():
    series, suite, level, task, first = sys.argv[1:6]
    args = _build_argparser().parse_args(sys.argv[6:])
    cfg, directory = resolve_deploy_args(args)
    model_server = build_server_from_config(cfg, directory, device=args.device, ckpt_name=args.ckpt_name)
    after_grasp = None
    if os.environ.get("AG_AFTER_GRASP_WEIGHT"):
        other = Path(os.environ["AG_AFTER_GRASP_WEIGHT"])
        if other.name != args.ckpt_name or other.parent == Path(directory):
            raise ValueError("Expected the other group's final checkpoint")
        _, model = load_from_checkpoint_dir(str(other.parent), device=args.device, ckpt_name=other.name)
        if (not model.use_ema or not model_server.engine.architecture.use_ema or model.variant != "a2a_dit"
                or model.num_sampling_steps != 2 or model.flow_geometry != "so3" or model.solver != "euler"):
            raise ValueError("The two-stage replay requires two original EMA two-step policies")
        after_grasp = model.ema_net
        del model
    trace_path = Path(os.environ["AG_RUN_DIR"]) / "outputs/noise_blocks.jsonl"
    with ExitStack() as stack:
        trace = stack.enter_context(trace_path.open("x", buffering=1))
        gripper_trace = None
        if os.environ.get("AG_HOLD_NEXT_GRASP_BLOCK"):
            gripper_trace = stack.enter_context(trace_path.with_name("gripper_override.jsonl").open("x", buffering=1))
        server = PairedNoiseServer(model_server, int(series), f"{suite}/{level}/{task}", int(first),
                                   trace, after_grasp, gripper_trace)
        server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
