"""Exact swept-segment geometry for a disc in a bounded 2-D scene."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np


def point_segment_distance(points, start, end):
    points, start, end = (np.asarray(x, dtype=np.float64) for x in (points, start, end))
    delta = end - start
    denominator = float(delta @ delta)
    t = np.zeros(points.shape[:-1]) if denominator == 0 else np.clip(
        ((points - start) @ delta) / denominator, 0.0, 1.0
    )
    return np.linalg.norm(points - (start + t[..., None] * delta), axis=-1)


@dataclass
class Scene:
    start: np.ndarray
    goal: np.ndarray
    circles: np.ndarray
    robot_radius: float = 0.015
    bounds: tuple = (0.0, 1.0)
    layout_id: str = ""

    def __post_init__(self):
        self.start = np.asarray(self.start, dtype=np.float64).reshape(2).copy()
        self.goal = np.asarray(self.goal, dtype=np.float64).reshape(2).copy()
        self.circles = np.asarray(self.circles, dtype=np.float64).reshape(-1, 3).copy()
        self.bounds = tuple(self.bounds)
        if not all(np.isfinite(x).all() for x in (self.start, self.goal, self.circles)):
            raise ValueError("Scene parameters must be finite")
        if self.robot_radius < 0 or not np.isfinite(self.robot_radius):
            raise ValueError("Invalid robot radius")
        if len(self.bounds) != 2 or not np.isfinite(self.bounds).all() or self.bounds[0] >= self.bounds[1]:
            raise ValueError("Invalid bounds")
        if np.any(self.circles[:, 2] <= 0):
            raise ValueError("Obstacle radii must be positive")

    def to_dict(self):
        return dict(start=self.start.tolist(), goal=self.goal.tolist(),
                    circles=self.circles.tolist(), robot_radius=self.robot_radius,
                    bounds=list(self.bounds), layout_id=self.layout_id)

    def fingerprint(self):
        payload = self.to_dict()
        payload.pop("layout_id")
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def segment_clearance(scene, start, end):
    """Signed surface gap; includes workspace walls. Tangency is collision."""
    start, end = np.asarray(start), np.asarray(end)
    endpoints = np.stack((start, end))
    low, high = scene.bounds
    wall = min(float(np.min(endpoints - low)), float(np.min(high - endpoints))) - scene.robot_radius
    if len(scene.circles) == 0:
        return wall
    obstacle = np.min(point_segment_distance(scene.circles[:, :2], start, end)
                      - scene.circles[:, 2] - scene.robot_radius)
    return min(wall, float(obstacle))


def trajectory_clearance(scene, start, actions, include_walls=True):
    """Minimum surface gap over the initial point and all swept segments.

    Set include_walls=False for obstacle-only diagnostics. An obstacle-free
    scene then has infinite clearance. Vectorization preserves segment tests,
    including stationary moves; checking only the vertices would miss tunneling.
    """
    actions = np.asarray(actions, dtype=np.float64).reshape(-1, 2)
    position = np.asarray(start, dtype=np.float64).reshape(2)
    if not np.isfinite(actions).all() or not np.isfinite(position).all():
        raise ValueError("Nonfinite action or starting position")
    vertices = np.vstack((position, position + np.cumsum(actions, axis=0)))
    clearance = np.inf
    if include_walls:
        low, high = scene.bounds
        clearance = min(np.min(vertices - low), np.min(high - vertices)) - scene.robot_radius
    if len(scene.circles):
        starts = vertices[:-1] if len(actions) else vertices
        deltas = np.diff(vertices, axis=0) if len(actions) else np.zeros((1, 2))
        squared_lengths = np.sum(deltas * deltas, axis=-1)[:, None]
        centers = scene.circles[None, :, :2]
        numerator = np.sum((centers - starts[:, None]) * deltas[:, None], axis=-1)
        fractions = np.divide(numerator, squared_lengths, out=np.zeros_like(numerator),
                              where=squared_lengths > 0).clip(0, 1)
        closest = starts[:, None] + fractions[..., None] * deltas[:, None]
        gaps = np.linalg.norm(centers - closest, axis=-1) - scene.circles[:, 2] - scene.robot_radius
        clearance = min(clearance, np.min(gaps))
    return float(clearance)


def collides(scene, start, actions):
    return trajectory_clearance(scene, start, actions) <= 1e-10


def observation(scene, position, max_obstacles):
    """[px, py, gx, gy, (cx, cy, radius, present) * M], in physical units.

    Circle slots have deterministic lexicographic order; unused slots are zero.
    The network receives obstacle parameters as the toy substitute for images.
    """
    if len(scene.circles) > max_obstacles:
        raise ValueError("Too many obstacles for condition vector")
    slots = np.zeros((max_obstacles, 4), dtype=np.float32)
    order = np.lexsort((scene.circles[:, 1], scene.circles[:, 0]))
    slots[:len(order), :3] = scene.circles[order]
    slots[:len(order), 3] = 1
    return np.concatenate((np.asarray(position), scene.goal, slots.ravel())).astype(np.float32)
