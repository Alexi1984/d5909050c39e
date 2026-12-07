"""Closed-loop evaluation. A collision is any swept segment with gap <= 0.

Endpoint blocks use all H predicted displacements at s=1. Executed prefixes
contain only the displacements actually attempted, stopping on collision or
goal. Generated intermediate blocks use the Euler trajectory in action space,
always reinterpreted as a spatial trajectory from the SAME current position.
Offline reference-path diagnostics are separately named and never substituted
for generated-policy metrics. Policy metrics include walls; the affected-pair
diagnostic explicitly measures only circle obstacles.
"""

import numpy as np
import torch

from .data import history_block, identity_rng
from .geometry import observation, segment_clearance, trajectory_clearance
from .model import euler_sample
from .paths import LinearPath


def rollout(scene, policy, horizon, max_obstacles, execute_steps, max_steps, goal_tolerance,
            probe_times=(0.25, 0.5, 0.75)):
    if not 1 <= execute_steps <= horizon or max_steps < 1 or goal_tolerance <= 0:
        raise ValueError("Invalid rollout configuration")
    position = scene.start.copy()
    executed, blocks = [], []
    min_clearance = segment_clearance(scene, position, position)
    collision = min_clearance <= 1e-10
    reached = not collision and np.linalg.norm(position - scene.goal) <= goal_tolerance
    while not collision and not reached and len(executed) < max_steps:
        history = history_block(executed, horizon)
        condition = observation(scene, position, max_obstacles)
        endpoint, probes = policy(history, condition)
        endpoint = np.asarray(endpoint, dtype=np.float64)
        if endpoint.shape != (horizon, 2):
            raise ValueError("Policy endpoint has incorrect shape")
        block = dict(position=position.tolist(), history=history.tolist(), endpoint=endpoint.tolist(),
                     endpoint_collision=trajectory_clearance(scene, position, endpoint) <= 1e-10,
                     intermediate_collision={}, intermediate_blocks={})
        if hasattr(policy, "last_source"):
            block["noisy_source"] = policy.last_source.tolist()
        for s in probe_times:
            actions = np.asarray(probes[s], dtype=np.float64)
            if actions.shape != (horizon, 2):
                raise ValueError("Policy intermediate block has incorrect shape")
            block["intermediate_collision"][str(s)] = trajectory_clearance(scene, position, actions) <= 1e-10
            block["intermediate_blocks"][str(s)] = actions.tolist()
        attempted = 0
        for action in endpoint[:min(execute_steps, max_steps - len(executed))]:
            following = position + action
            clearance = segment_clearance(scene, position, following)
            min_clearance = min(min_clearance, clearance)
            collision = clearance <= 1e-10
            position = following
            executed.append(action.copy())
            attempted += 1
            reached = not collision and np.linalg.norm(position - scene.goal) <= goal_tolerance
            if collision or reached:
                break
        block["executed_steps"] = attempted
        block["executed_prefix_collision"] = bool(collision)
        blocks.append(block)
    result = dict(layout_id=scene.layout_id, collision=bool(collision), reached=bool(reached),
                  min_clearance=float(min_clearance), steps_to_goal=len(executed) if reached else None,
                  executed_steps=len(executed), final_distance=float(np.linalg.norm(position - scene.goal)),
                  block_count=len(blocks),
                  endpoint_collision_count=sum(b["endpoint_collision"] for b in blocks),
                  executed_prefix_collision_count=sum(b["executed_prefix_collision"] for b in blocks),
                  intermediate_collision_count={str(s): sum(b["intermediate_collision"][str(s)] for b in blocks)
                                                for s in probe_times})
    trace = dict(layout_id=scene.layout_id, start=scene.start.tolist(), goal=scene.goal.tolist(),
                 executed_actions=np.asarray(executed).reshape(-1, 2).tolist(), blocks=blocks)
    return result, trace


def aggregate(episodes, probe_times=(0.25, 0.5, 0.75)):
    if not episodes:
        raise ValueError("Cannot aggregate an empty evaluation")
    blocks = sum(row["block_count"] for row in episodes)
    reached_steps = [row["steps_to_goal"] for row in episodes if row["reached"]]
    rate = lambda count: count / blocks if blocks else None
    endpoint = sum(row["endpoint_collision_count"] for row in episodes)
    prefix = sum(row["executed_prefix_collision_count"] for row in episodes)
    intermediate = {str(s): sum(row["intermediate_collision_count"][str(s)] for row in episodes)
                    for s in probe_times}
    return dict(episodes=len(episodes), collision_episodes=sum(row["collision"] for row in episodes),
                reached_episodes=len(reached_steps),
                episode_collision_rate=float(np.mean([row["collision"] for row in episodes])),
                reach_rate=len(reached_steps) / len(episodes),
                mean_min_clearance=float(np.mean([row["min_clearance"] for row in episodes])),
                worst_min_clearance=min(row["min_clearance"] for row in episodes),
                mean_steps_to_goal=float(np.mean(reached_steps)) if reached_steps else None,
                mean_executed_steps=float(np.mean([row["executed_steps"] for row in episodes])),
                generated_blocks=blocks, endpoint_collision_count=endpoint,
                endpoint_block_collision_rate=rate(endpoint),
                executed_prefix_collision_count=prefix, executed_prefix_collision_rate=rate(prefix),
                intermediate_collision_count=intermediate,
                intermediate_block_collision_rate={s: rate(count) for s, count in intermediate.items()})


def model_policy(model, steps, probe_times, sigma=0.0, seed=0, layout_id=""):
    rng = identity_rng(seed, layout_id)
    def policy(history, condition):
        source = history + sigma * model.action_scale * rng.standard_normal(history.shape).astype(np.float32)
        policy.last_source = source.copy()
        endpoint, probes = euler_sample(model, torch.from_numpy(source[None]),
                                       torch.from_numpy(condition[None]), steps, probe_times)
        return endpoint[0].numpy(), {s: value[0].numpy() for s, value in probes.items()}
    return policy


def reference_path_diagnostics(pairs, scenes, path, limit=512):
    indices = np.linspace(0, len(pairs.a0) - 1, min(limit, len(pairs.a0)), dtype=int)
    by_id = {scene.layout_id: scene for scene in scenes}
    rows = []
    for s in (0.0, 0.25, 0.5, 0.75, 1.0):
        actions, _ = path.sample(indices, np.full(len(indices), s))
        clearances = [trajectory_clearance(by_id[pairs.layout_ids[i]], pairs.positions[i], block.numpy())
                      for i, block in zip(indices, actions)]
        rows.append(dict(s=s, blocks=len(indices), collision_count=int(np.sum(np.asarray(clearances) <= 1e-10)),
                         collision_rate=float(np.mean(np.asarray(clearances) <= 1e-10)),
                         min_clearance=float(min(clearances))))
    return dict(kind="offline_reference_training_path", sample_ids=pairs.sample_ids[indices].tolist(), rows=rows)


def affected_training_pairs(pairs, scenes, probe_times=tuple(i / 10 for i in range(1, 10))):
    """Count pairs affected at ANY sampled time on their straight action path.

    Every block is integrated spatially from pairs.positions[i], including all
    swept segments and the current position. r is the gripper/disc radius,
    distinct from the obstacle radius used by the shifted-layout suite.
    Near-obstacle fractions include penetration and use strict < r and < 2r.
    Returns a JSON summary and NPZ-ready evidence for every pair and probe.
    This is a nine-time diagnostic, not a continuous-in-s collision guarantee.
    """
    times = np.asarray(probe_times, dtype=np.float64)
    if (not len(pairs.a0) or times.ndim != 1 or not len(times)
            or not np.isfinite(times).all() or np.any(times <= 0) or np.any(times >= 1)):
        raise ValueError("Expected nonempty pairs and interior probe times")
    by_id = {scene.layout_id: scene for scene in scenes}
    paired_scenes = [by_id[layout_id] for layout_id in pairs.layout_ids]
    radii = np.asarray([scene.robot_radius for scene in paired_scenes])
    path = LinearPath(pairs.a0, pairs.a1)
    indices = torch.arange(len(pairs.a0))
    gaps = np.empty((len(indices), len(times)), dtype=np.float64)
    for j, s in enumerate(times):
        blocks, _ = path.sample(indices, np.full(len(indices), s))
        for i, (scene, block) in enumerate(zip(paired_scenes, blocks.numpy())):
            gaps[i, j] = trajectory_clearance(scene, pairs.positions[i], block, include_walls=False)
    minimum = gaps.min(axis=1)
    flags = dict(collision=minimum <= 1e-10,
                 within_r=minimum < radii, within_2r=minimum < 2 * radii)
    summary = dict(kind="affected_training_pairs_on_linear_path", path_source="linear",
                   pair_count=len(indices), sampled_blocks=int(gaps.size), probe_times=times.tolist(),
                   robot_radii=np.unique(radii).tolist(),
                   definitions=dict(denominator="All saved training pairs, including terminal zero-future pairs",
                       distance="Minimum swept disc-to-circle surface gap; workspace walls excluded",
                       radius="r is the gripper/disc radius, not the obstacle radius",
                       collision="Any sampled intermediate block has gap <= 1e-10 (tangency included)",
                       within_r="Any sampled intermediate block has gap < r, including penetration",
                       within_2r="Any sampled intermediate block has gap < 2*r, including penetration",
                       sampling="Nine interior times by default; no guarantee between sampled times"),
                   **{name: dict(count=int(mask.sum()), fraction=float(mask.mean()))
                      for name, mask in flags.items()})
    evidence = dict(sample_ids=pairs.sample_ids, layout_ids=pairs.layout_ids, steps=pairs.steps,
                    positions=pairs.positions, probe_times=times, robot_radii=radii,
                    obstacle_clearances=gaps, min_obstacle_clearance=minimum, **flags)
    return summary, evidence
