"""Signed distances on MuJoCo collision geoms and physical 8-step blocks."""
from __future__ import annotations

import time
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from common import eef_pose


def blocks(positions, rotations, actions, t, controller):
    # Match A2A measured_delta's 8-pose, window-local first-row repetition.
    indices = np.maximum(np.arange(t - 7, t + 1), 0)
    p, r = positions[indices], rotations[indices]
    past = np.zeros((8, 6))
    past[1:, :3] = np.diff(p, axis=0)
    past[1:, 3:] = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec()
    past[0] = past[1]
    indices = np.minimum(np.arange(t, t + 8), len(actions) - 1)
    future = np.stack([controller.scale_action(a[:6]) for a in actions[indices]])
    return past, future


def integrate(block, position, rotation):
    positions = position + np.cumsum(block[:, :3], axis=0)
    delta_r = Rotation.from_rotvec(block[:, 3:]).as_matrix()
    rotations = []
    for delta in delta_r:
        rotation = delta @ rotation
        rotations.append(rotation)
    return positions, np.asarray(rotations)


class Distances:
    """Native CCD narrow-phase, bounding-sphere pruning, no approximate SDF."""
    def __init__(self, env):
        self.env = env
        self.model = model = env.sim.model._model
        self.data = env.sim.data._data
        self.original_enableflags = int(model.opt.enableflags)
        self.original_disableflags = int(model.opt.disableflags)
        # MuJoCo 3.3.2 enables native CCD by default; the switch is a disable bit.
        model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        self.names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"
                      for i in range(model.ngeom)]
        collision = set(np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        grip = env.robots[0].gripper
        self.gripper = np.array([env.sim.model.geom_name2id(n) for n in grip.contact_geoms], dtype=int)
        assert len(self.gripper) >= 3 and set(self.gripper).issubset(collision)
        self.object_geoms = {name: np.array([env.sim.model.geom_name2id(n) for n in obj.contact_geoms], dtype=int)
                             for name, obj in env.objects_dict.items()}
        fixtures = {name: np.array([env.sim.model.geom_name2id(n) for n in obj.contact_geoms], dtype=int)
                    for name, obj in env.fixtures_dict.items()}
        targets = set(env.obj_of_interest)
        groups = {name: ids for name, ids in self.object_geoms.items() if name not in targets}
        groups.update(fixtures)
        assigned = set(self.gripper)
        for ids in list(self.object_geoms.values()) + list(fixtures.values()):
            assigned.update(ids)
        excluded_robot = {i for i in collision if self.names[i].startswith(("robot0_", "gripper0_", "mount0_"))}
        remaining = sorted(collision - assigned - excluded_robot)
        for i in remaining:
            name = self.names[i]
            group = "table" if "table" in name else "fixed_world"
            groups.setdefault(group, [])
            groups[group].append(i)
        self.groups = {k: np.asarray(v, dtype=int) for k, v in sorted(groups.items()) if len(v)}
        self.group_names = list(self.groups)
        self.obstacles = np.concatenate(list(self.groups.values()))
        self.native_calls = 0
        self.native_seconds = 0.
        self.queries = 0
        self.query_seconds = 0.
        self.metadata = {"target_objects_bddl_obj_of_interest": sorted(targets),
                         "excluded_movable_targets": sorted(targets & set(self.object_geoms)),
                         "fixtures_retained_even_if_targets": sorted(fixtures),
                         "target_rule": "Exclude movable BDDL obj_of_interest; retain all fixtures and table/world collision geoms",
                         "gripper_geoms": [self.names[i] for i in self.gripper],
                         "obstacle_groups": {k: [self.names[i] for i in ids] for k, ids in self.groups.items()},
                         "original_enableflags": self.original_enableflags,
                         "distance_enableflags": int(model.opt.enableflags),
                         "original_disableflags": self.original_disableflags,
                         "distance_disableflags": int(model.opt.disableflags),
                         "distance_method": "mj_geomDistance with nativeccd; signed geometric distance, no contact margin subtraction",
                         "gripper_shape": "All collision geoms, with finger joints frozen at each context t",
                         "held_object_rule": "robosuite _check_grasp: both fingerpad groups contact object; rigidly attached at t",
                         "carried_metric": "Secondary gripper+held-object union; held non-target removed from obstacles",
                         "ccd_tolerance": float(model.opt.ccd_tolerance),
                         "geom_types": sorted(set(int(model.geom_type[i]) for i in collision))}

    def context(self):
        self.p0, self.r0 = eef_pose(self.env)
        held = [name for name, obj in self.env.objects_dict.items()
                if self.env._check_grasp(self.env.robots[0].gripper, obj)]
        self.held = held
        ids = list(self.gripper)
        for name in held:
            ids.extend(self.object_geoms[name])
        self.moving = np.unique(ids)
        self.original_pos = self.data.geom_xpos[self.moving].copy()
        self.original_rot = self.data.geom_xmat[self.moving].reshape(-1, 3, 3).copy()
        self.local_pos = (self.original_pos - self.p0) @ self.r0
        self.local_rot = self.r0.T @ self.original_rot
        self.carried = np.array(sorted(set(self.moving) - set(self.gripper)), dtype=int)
        self.carried_indices = np.searchsorted(self.moving, self.carried)
        self.carried_obstacles = np.array(sorted(set(self.obstacles) - set(self.carried)), dtype=int)

    def place(self, position, rotation):
        self.data.geom_xpos[self.moving] = position + self.local_pos @ rotation.T
        self.data.geom_xmat[self.moving] = (rotation @ self.local_rot).reshape(-1, 9)

    def restore(self):
        self.data.geom_xpos[self.moving] = self.original_pos
        self.data.geom_xmat[self.moving] = self.original_rot.reshape(-1, 9)

    def minimum(self, moving, obstacles, brute=False):
        if not len(moving) or not len(obstacles):
            return 10.
        positions, radii = self.data.geom_xpos, self.model.geom_rbound
        bound = np.linalg.norm(positions[moving, None] - positions[obstacles], axis=-1)
        bound -= radii[moving, None] + radii[obstacles]
        # A plane is unbounded, so its rbound=0 cannot be used for culling.
        bound[:, self.model.geom_type[obstacles] == int(mujoco.mjtGeom.mjGEOM_PLANE)] = -np.inf
        order = np.argsort(bound, axis=None)
        best = 10.
        start = time.perf_counter()
        count = 0
        for flat in order:
            i, j = divmod(int(flat), len(obstacles))
            if not brute and bound[i, j] >= best:
                break
            distance = mujoco.mj_geomDistance(self.model, self.data, int(moving[i]), int(obstacles[j]),
                                             10. if brute else max(best, 1.e-6), None)
            best = min(best, distance)
            count += 1
        self.native_seconds += time.perf_counter() - start
        self.native_calls += count
        assert best < 10., "Distance cap reached; no exact minimum found"
        return best

    def query(self, by_group=False, brute=False):
        start = time.perf_counter()
        # The gripper-only channel sees every obstacle at context t. A held
        # non-target object moves only for the gripper+held channel.
        if len(self.carried):
            carried_pos = self.data.geom_xpos[self.carried].copy()
            carried_rot = self.data.geom_xmat[self.carried].copy()
            self.data.geom_xpos[self.carried] = self.original_pos[self.carried_indices]
            self.data.geom_xmat[self.carried] = self.original_rot[self.carried_indices].reshape(-1, 9)
        if by_group:
            values = [self.minimum(self.gripper, ids, brute) for ids in self.groups.values()]
            result = np.asarray(values)
        else:
            result = self.minimum(self.gripper, self.obstacles, brute)
        if len(self.carried):
            self.data.geom_xpos[self.carried] = carried_pos
            self.data.geom_xmat[self.carried] = carried_rot
        carried = self.minimum(self.moving, self.carried_obstacles, brute) if self.held else float(np.min(result))
        self.queries += 1
        self.query_seconds += time.perf_counter() - start
        return result, carried

    def timing(self):
        return {"native_calls": self.native_calls, "native_loop_seconds": self.native_seconds,
                "native_loop_seconds_per_call": self.native_seconds / max(1, self.native_calls),
                "queries": self.queries, "query_seconds": self.query_seconds,
                "seconds_per_query": self.query_seconds / max(1, self.queries)}
