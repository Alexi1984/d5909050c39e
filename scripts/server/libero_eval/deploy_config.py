"""Construct the LIBERO synchronous deployment configuration."""
from pathlib import Path

from omegaconf import OmegaConf


def deploy_config():
    import openwam
    root = Path(openwam.__file__).resolve().parent.parent
    cfg = OmegaConf.load(root / "configs/deploy.yaml")
    cfg.inference.inference_mode = "sync"
    cfg.inference.inference_horizon = 8
    cfg.optimization.compile.enabled = False
    cfg.optimization.dit_cache.enabled = False
    return cfg
