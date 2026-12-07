"""Write a reference checkpoint with an adjusted number of integration steps and verify its weights."""

import sys
from pathlib import Path

import dill
import torch


def load(path):
    with open(path, "rb") as stream:
        return torch.load(stream, map_location="cpu", pickle_module=dill, weights_only=False)


def main():
    source, target, steps = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    if steps < 1:
        raise ValueError("步数必须是正整数")
    payload = load(source)
    policy = payload["cfg"].policy_config
    if not str(policy._target_).endswith("FlowMatchingDiTImagePolicy"):
        raise ValueError(f"只用于参考 FM-DiT：{policy._target_}")
    if policy.num_inference_steps != 10:
        raise ValueError(f"源 checkpoint 的步数应为 10：{policy.num_inference_steps}")
    policy.num_inference_steps = steps
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as stream:
        torch.save(payload, stream, pickle_module=dill)

    original, copied = load(source), load(target)
    if copied["cfg"].policy_config.num_inference_steps != steps:
        raise RuntimeError("写入后的步数不对")
    compared = 0
    for name, state in original["state_dicts"].items():
        if state.keys() != copied["state_dicts"][name].keys():
            raise RuntimeError(f"{name} 的键不同")
        for key, value in state.items():
            if torch.is_tensor(value):
                if not torch.equal(value, copied["state_dicts"][name][key]):
                    raise RuntimeError(f"{name}.{key} 不同")
                compared += 1
    print(f"REFERENCE_STEPS_OK steps={steps} tensors_compared={compared} target={target}")


if __name__ == "__main__":
    main()
