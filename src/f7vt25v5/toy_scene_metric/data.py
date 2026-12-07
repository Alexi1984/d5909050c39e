"""Demonstration windows with true executed history and explicit pair identity."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch

from .geometry import observation


def history_block(executed_actions, horizon=8):
    history = np.zeros((horizon, 2), dtype=np.float32)
    recent = np.asarray(executed_actions, dtype=np.float32).reshape(-1, 2)[-horizon:]
    if len(recent):
        history[-len(recent):] = recent
    return history


@dataclass
class TrainingPairs:
    a0: torch.Tensor
    a1: torch.Tensor
    condition: torch.Tensor
    sample_ids: np.ndarray
    layout_ids: np.ndarray
    positions: np.ndarray
    steps: np.ndarray
    history: torch.Tensor = None
    pair_ids: np.ndarray = None
    noise_ids: np.ndarray = None

    def save(self, destination):
        extra = {} if self.history is None else dict(history=self.history.numpy(),
                    pair_ids=self.pair_ids, noise_ids=self.noise_ids)
        with Path(destination).open("xb") as handle:
            np.savez_compressed(handle, a0=self.a0.numpy(), a1=self.a1.numpy(),
                                condition=self.condition.numpy(), sample_ids=self.sample_ids,
                                layout_ids=self.layout_ids, positions=self.positions, steps=self.steps, **extra)

    @classmethod
    def load(cls, source):
        with np.load(source, allow_pickle=False) as archive:
            values = {key: archive[key] for key in archive.files}
        for key in ("a0", "a1", "condition", "history"):
            if key in values:
                values[key] = torch.from_numpy(values[key])
        return cls(**values)


def identity_rng(seed, identity):
    """Stable across processes, network seeds, input ordering and Python hashes."""
    digest = hashlib.sha256(str(identity).encode("utf-8")).digest()
    words = np.frombuffer(digest[:16], dtype="<u4").tolist()
    return np.random.default_rng(np.random.SeedSequence([int(seed), *words]))


def noise_library(pairs, action_scale, sigma=0.5, count=8, seed=6174):
    """Expand each pair into M uniformly sampleable, independently seeded sources.

    History stays separate from the noisy source. The seed is deliberately not
    the network seed. A sample ID identifies both the pair and noise index.
    """
    if sigma < 0 or action_scale <= 0 or count < 1 or int(count) != count:
        raise ValueError("Invalid source noise configuration")
    if pairs.history is not None:
        raise ValueError("Noise library expects unexpanded base pairs")
    noise = np.stack([identity_rng(seed, identity).standard_normal((count, *pairs.a0.shape[1:]))
                      for identity in pairs.sample_ids]).astype(np.float32)
    history = pairs.a0.repeat_interleave(count, dim=0)
    a0 = history + float(sigma * action_scale) * torch.from_numpy(noise.reshape(history.shape))
    ids = np.asarray([f"{identity}:noise={m}" for identity in pairs.sample_ids for m in range(count)])
    return TrainingPairs(a0, pairs.a1.repeat_interleave(count, dim=0),
        pairs.condition.repeat_interleave(count, dim=0), ids,
        np.repeat(pairs.layout_ids, count), np.repeat(pairs.positions, count, axis=0),
        np.repeat(pairs.steps, count), history, np.repeat(pairs.sample_ids, count),
        np.tile(np.arange(count), len(pairs.a0)))


def build_pairs(scenes, demonstrations, horizon=8, max_obstacles=3):
    if len(scenes) != len(demonstrations) or horizon < 1 or not scenes:
        raise ValueError("Expected matching nonempty scenes and demonstrations")
    a0, a1, conditions, ids, layout_ids, positions, steps = [], [], [], [], [], [], []
    for scene, trajectory in zip(scenes, demonstrations):
        trajectory = np.asarray(trajectory, dtype=np.float64)
        if not np.allclose(trajectory[0], scene.start) or not np.allclose(trajectory[-1], scene.goal):
            raise ValueError("Demonstration endpoints differ from the scene")
        actions = np.diff(trajectory, axis=0).astype(np.float32)
        for t in range(len(actions) + 1):
            future = np.zeros((horizon, 2), dtype=np.float32)
            available = actions[t:t + horizon]
            future[:len(available)] = available
            a0.append(history_block(actions[:t], horizon))
            a1.append(future)
            conditions.append(observation(scene, trajectory[t], max_obstacles))
            ids.append(f"{scene.layout_id}:t={t}")
            layout_ids.append(scene.layout_id)
            positions.append(trajectory[t])
            steps.append(t)
    return TrainingPairs(torch.from_numpy(np.stack(a0)), torch.from_numpy(np.stack(a1)),
                         torch.from_numpy(np.stack(conditions)), np.asarray(ids),
                         np.asarray(layout_ids), np.asarray(positions), np.asarray(steps))
