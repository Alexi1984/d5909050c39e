"""CPU scripted engine inside the UNMODIFIED OpenWAM PolicyServer.

This is a transport/preprocessing smoke, never a learned-policy result.
"""
import argparse
import logging
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from omegaconf import OmegaConf
from openwam.deploy.model_loader import repr_contract_from_cfg
from openwam.deploy.server import PolicyServer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18941)
    args = p.parse_args()
    import openwam
    root = Path(openwam.__file__).resolve().parent.parent
    cfg = OmegaConf.load(root / "configs/deploy.yaml")
    cfg.dataloader = OmegaConf.load(root / "configs/dataloader/libero_history.yaml")
    cfg.model = OmegaConf.load(root / "configs/model/action_policy.yaml")
    cfg.inference.inference_mode = "sync"
    cfg.inference.inference_horizon = 8
    class Engine:
        architecture = SimpleNamespace(binary_command_dims=(9,), observation_history_steps=8,
                                        repr_contract=repr_contract_from_cfg(cfg))
        def generate(self, conditions):
            actions = np.zeros((8, 10), np.float32)
            actions[:, 3] = actions[:, 7] = 1.
            actions[:, 9] = -1.
            return dict(video=None, actions=actions)
    logging.basicConfig(level=logging.INFO)
    print("SCRIPTED ENGINE: no trained weights; no model-quality result", flush=True)
    PolicyServer(Engine(), cfg).run(host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
