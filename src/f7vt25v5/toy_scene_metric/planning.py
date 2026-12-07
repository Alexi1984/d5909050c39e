"""A* with exact edge clearance, visibility shortcuts, and arc-length sampling."""

import heapq
import math

import numpy as np

from .geometry import segment_clearance, trajectory_clearance


def resample_polyline(vertices, step_size):
    """Uniform arc-length samples; the last remainder is shorter than step_size."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    keep = np.concatenate(([True], lengths > 1e-12))
    vertices = vertices[keep]
    if len(vertices) == 1:
        return vertices.copy()
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))))
    distances = np.concatenate((np.arange(0.0, arc[-1], step_size), [arc[-1]]))
    return np.stack([np.interp(distances, arc, vertices[:, d]) for d in range(2)], axis=1)


def plan(scene, grid_size=41, margin=0.025, step_size=0.035):
    """Return collision-free positions, including start and goal.

    A full action step of extra planning clearance protects chords introduced
    by arc-length resampling at corners. The final demonstration is checked
    against the requested margin, including swept segments, before returning.
    """
    if grid_size < 3 or margin < 0 or step_size <= 0:
        raise ValueError("Invalid planner configuration")
    guard = margin + step_size
    if min(segment_clearance(scene, p, p) for p in (scene.start, scene.goal)) <= guard:
        raise ValueError("Start or goal has insufficient planning clearance")
    if segment_clearance(scene, scene.start, scene.goal) > guard:
        vertices = np.stack((scene.start, scene.goal))
    else:
        low, high = scene.bounds
        axis = np.linspace(low, high, grid_size)
        xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
        free = np.minimum(xy - low, high - xy).min(axis=-1) - scene.robot_radius > guard
        for cx, cy, radius in scene.circles:
            free &= np.linalg.norm(xy - [cx, cy], axis=-1) > radius + scene.robot_radius + guard

        def attach(point):
            candidates = np.argwhere(free)
            distances = np.linalg.norm(xy[free] - point, axis=1)
            for candidate in candidates[np.argsort(distances)]:
                node = tuple(candidate)
                if segment_clearance(scene, point, xy[node]) > guard:
                    return node
            raise ValueError("No free grid connection")

        origin, target = attach(scene.start), attach(scene.goal)
        queue = [(0.0, 0.0, origin)]
        costs, parents = {origin: 0.0}, {}
        while queue:
            _, cost, node = heapq.heappop(queue)
            if cost > costs[node] + 1e-12:
                continue
            if node == target:
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                other = (node[0] + dx, node[1] + dy)
                if not (0 <= other[0] < grid_size and 0 <= other[1] < grid_size and free[other]):
                    continue
                if segment_clearance(scene, xy[node], xy[other]) <= guard:
                    continue
                next_cost = cost + math.hypot(dx, dy) * (high - low) / (grid_size - 1)
                if next_cost + 1e-12 < costs.get(other, math.inf):
                    costs[other], parents[other] = next_cost, node
                    heuristic = float(np.linalg.norm(xy[other] - xy[target]))
                    heapq.heappush(queue, (next_cost + heuristic, next_cost, other))
        else:
            raise ValueError("No collision-free grid path")
        nodes, cursor = [target], target
        while cursor != origin:
            cursor = parents[cursor]
            nodes.append(cursor)
        raw = np.vstack((scene.start, [xy[node] for node in reversed(nodes)], scene.goal))
        vertices, index = [raw[0]], 0
        while index < len(raw) - 1:
            following = len(raw) - 1
            while segment_clearance(scene, raw[index], raw[following]) <= guard:
                following -= 1
            vertices.append(raw[following])
            index = following
        vertices = np.asarray(vertices)
    positions = resample_polyline(vertices, step_size)
    clearance = trajectory_clearance(scene, positions[0], np.diff(positions, axis=0))
    if clearance < margin - 1e-9:
        raise ValueError(f"Resampled demonstration violates margin: {clearance}")
    return positions
