"""Seeded, disjoint layout generation; paired obstacle displacement suites."""

import numpy as np

from .geometry import Scene, point_segment_distance
from .planning import plan, resample_polyline


def random_scene(rng, config, layout_id):
    start = rng.uniform(config["start_low"], config["start_high"])
    goal = rng.uniform(config["goal_low"], config["goal_high"])
    count = int(rng.integers(config["min_obstacles"], config["max_obstacles"] + 1))
    if config.get("distribution") == "unblocked_habit":
        tangent = goal - start
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        circles = []
        low, high = config["bounds"]
        for _ in range(count):
            for _attempt in range(1000):
                radius = float(rng.uniform(*config["obstacle_radius"]))
                gap = float(rng.uniform(*config["gap"]))
                anchor = start + rng.uniform(0.2, 0.8) * (goal - start)
                center = anchor + rng.choice([-1, 1]) * (radius + config["robot_radius"] + gap) * normal
                if np.any(center - radius < low) or np.any(center + radius > high):
                    continue
                if any(np.linalg.norm(center - old[:2]) <= radius + old[2] for old in circles):
                    continue
                if min(np.linalg.norm(center - p) for p in (start, goal)) <= radius + config["robot_radius"]:
                    continue
                circles.append(np.r_[center, radius])
                break
            else:
                raise ValueError("Could not place nonoverlapping near-route circles")
        return Scene(start, goal, circles, config["robot_radius"], tuple(config["bounds"]), layout_id)
    centers = rng.uniform(config["center_low"], config["center_high"], size=(count, 2))
    radii = rng.uniform(*config["obstacle_radius"], size=(count, 1))
    return Scene(start, goal, np.concatenate((centers, radii), axis=1),
                 config["robot_radius"], tuple(config["bounds"]), layout_id)


def make_split(name, seed, count, scene_config, planner_config):
    rng, scenes, demonstrations, rejected = np.random.default_rng(seed), [], [], 0
    for attempt in range(count * 200):
        try:
            scene = random_scene(rng, scene_config, f"{name}:{seed}:{attempt}")
            positions = plan(scene, **planner_config)
        except ValueError:
            rejected += 1
            continue
        scenes.append(scene)
        demonstrations.append(positions)
        if len(scenes) == count:
            return scenes, demonstrations, rejected
    raise RuntimeError(f"Could not generate {count} feasible {name} layouts")


def make_shifted(name, seed, count, levels, scene_config, planner_config):
    """Place a circle at signed normal distance level * obstacle_radius.

    Each family shares start/goal/radius/anchor/side across all severity levels.
    Its reference route is an obstacle-free demonstration, never a test-tuned
    policy. All levels must be feasible; rejection is at whole-family level.
    """
    rng = np.random.default_rng(seed)
    groups = {str(level): [] for level in levels}
    references, rejected = [], 0
    for attempt in range(count * 200):
        # Keep the T1 displacement construction/RNG unchanged by training distribution.
        base = random_scene(rng, dict(scene_config, distribution="uniform"), "reference")
        radius = float(rng.uniform(*scene_config["obstacle_radius"]))
        tangent = base.goal - base.start
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]]) * rng.choice([-1, 1])
        fraction = float(rng.uniform(0.4, 0.6))
        anchor = base.start + fraction * (base.goal - base.start)
        family, valid = {}, True
        for level in levels:
            center = anchor + float(level) * radius * normal
            low, high = base.bounds
            if np.any(center - radius < low) or np.any(center + radius > high):
                valid = False
                break
            scene = Scene(base.start, base.goal, [[*center, radius]], base.robot_radius,
                          base.bounds, f"{name}:{seed}:{attempt}:offset={level}")
            try:
                plan(scene, **planner_config)
            except ValueError:
                valid = False
                break
            family[str(level)] = scene
        if not valid:
            rejected += 1
            continue
        for level, scene in family.items():
            groups[level].append(scene)
        route = resample_polyline([base.start, base.goal], planner_config["step_size"])
        references.append(dict(family_id=f"{name}:{seed}:{attempt}", route=route.tolist(),
                               anchor=anchor.tolist(), radius=radius, normal=normal.tolist(),
                               levels={key: dict(layout_id=scene.layout_id,
                                   measured_center_distance=float(point_segment_distance(
                                       scene.circles[0, :2], base.start, base.goal)))
                                   for key, scene in family.items()}))
        if len(references) == count:
            return groups, references, rejected
    raise RuntimeError("Could not generate paired obstacle displacement suite")


def assert_disjoint(partitions):
    seen = {}
    for partition, scenes in partitions.items():
        for scene in scenes:
            fingerprint = scene.fingerprint()
            if fingerprint in seen:
                raise ValueError(f"Duplicate layout in {partition} and {seen[fingerprint]}")
            seen[fingerprint] = partition
    return len(seen)
