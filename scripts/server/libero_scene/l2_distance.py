"""Exact threshold classification of whole pose sets using native MuJoCo CCD.

Only thresholds >=0 and <=5 cm are supported. A negative witness ends a
search; positive minima are exact up to a 5 cm cap. These are threshold
witnesses, NOT penetration-depth estimates or uncapped clearance values.
"""
import time

import mujoco
import numpy as np

from geometry import Distances
from l2_native import native_loop

CAP = .05


class ThresholdDistances(Distances):
    def __init__(self, env):
        super().__init__(env)
        self.target_fixtures = sorted(set(env.obj_of_interest) & set(env.fixtures_dict))
        self.excluded_ids = {int(i) for name in self.target_fixtures for i in self.groups.get(name, [])}
        self.threshold_calls = 0
        self.threshold_seconds = 0.

    def minimum_poses(self, positions, rotations, moving, obstacles, alternate):
        """Global broad phase over all poses, then exact narrow phase as needed."""
        result = np.full(2 if alternate else 1, CAP)
        if not len(moving) or not len(obstacles):
            return result
        loc_ids = np.searchsorted(self.moving, moving)
        gp = positions[:, None] + np.einsum("pij,mj->pmi", rotations, self.local_pos[loc_ids])
        gr = rotations[:, None] @ self.local_rot[loc_ids]
        # Always use original context obstacle positions, including held objects
        # in the gripper-only channel. The union excludes those objects entirely.
        op = self.data.geom_xpos[obstacles].copy()
        bounds = np.linalg.norm(gp[:, :, None] - op[None, None], axis=-1)
        bounds -= self.model.geom_rbound[moving, None] + self.model.geom_rbound[obstacles]
        # MuJoCo mjmodel.h: geom_aabb is local (center, size), ngeom x 6.
        # Tight world AABBs remove the large table/fixture sphere false positives.
        # Signed separation along any world axis is a conservative lower bound;
        # if disjoint in several axes, Euclidean box separation is also a bound.
        aabb = self.model.geom_aabb
        gc = gp + np.einsum("pmij,mj->pmi", gr, aabb[moving, :3])
        gh = np.einsum("pmij,mj->pmi", np.abs(gr), aabb[moving, 3:])
        obs_r = self.data.geom_xmat[obstacles].reshape(-1, 3, 3)
        oc = op + np.einsum("oij,oj->oi", obs_r, aabb[obstacles, :3])
        oh = np.einsum("oij,oj->oi", np.abs(obs_r), aabb[obstacles, 3:])
        gap = np.abs(gc[:, :, None] - oc) - gh[:, :, None] - oh
        box_bound = np.where(np.any(gap > 0, axis=-1),
                             np.linalg.norm(np.maximum(gap, 0), axis=-1), np.max(gap, axis=-1))
        bounds = np.maximum(bounds, box_bound) - 1e-12
        bounds[:, :, self.model.geom_type[obstacles] == int(mujoco.mjtGeom.mjGEOM_PLANE)] = -np.inf
        flat = bounds.ravel()
        candidates = np.flatnonzero(flat < CAP)
        candidates = candidates[np.argsort(flat[candidates])]
        included = np.array([int(i) not in self.excluded_ids for i in obstacles])
        native = native_loop()
        if native is not None:
            self.threshold_calls += native(self.model._address, self.data._address,
                np.ascontiguousarray(gp), np.ascontiguousarray(gr), moving.astype(np.int32), obstacles.astype(np.int32),
                len(moving), len(obstacles), candidates.astype(np.int64), len(candidates), np.ascontiguousarray(flat),
                included.astype(np.int32), len(result), result)
            self.restore()
            return result
        for index in candidates:
            active = result >= 0
            if not active.any() or flat[index] >= np.max(result[active]):
                break
            p, m, o = np.unravel_index(index, bounds.shape)
            eligible = active.copy()
            if alternate:
                eligible[1] &= included[o]
            eligible &= flat[index] < result
            if not eligible.any():
                continue
            gid = int(moving[m])
            self.data.geom_xpos[gid] = gp[p, m]
            self.data.geom_xmat[gid] = gr[p, m].reshape(9)
            d = mujoco.mj_geomDistance(self.model, self.data, gid, int(obstacles[o]),
                                      float(np.max(result[eligible])), None)
            result[eligible] = np.minimum(result[eligible], d)
            self.threshold_calls += 1
        self.restore()
        return result

    def classify(self, positions, rotations, alternate=True):
        started = time.perf_counter()
        p = np.asarray(positions).reshape(-1, 3)
        r = np.asarray(rotations).reshape(-1, 3, 3)
        direct = self.minimum_poses(p, r, self.gripper, self.obstacles, alternate)
        carried = self.minimum_poses(p, r, self.moving, self.carried_obstacles, alternate) if self.held else direct.copy()
        self.threshold_seconds += time.perf_counter() - started
        return np.stack((direct, carried), axis=-1)

    def context_values(self):
        # Frame a is measured at the original geom_xpos/xmat, with no identity
        # transform roundtrip. This is precisely L1c's by-group query sequence.
        groups, carried = self.query(by_group=True)
        direct = float(np.min(groups))
        keep = [i for i, name in enumerate(self.group_names) if name not in self.target_fixtures]
        alt_direct = float(np.min(groups[keep])) if keep else 10.
        alt_obstacles = np.array([i for i in self.carried_obstacles if int(i) not in self.excluded_ids], int)
        alt_carried = self.minimum(self.moving, alt_obstacles) if self.held else alt_direct
        return np.array([[direct, carried], [alt_direct, alt_carried]])

    def verify(self, positions, rotations, values, thresholds=(0., .001, .002, .005, .01, .02, .05)):
        """Independent comparison with L1c's per-pose, uncapped distance queries."""
        refs = []
        original_obs = self.obstacles
        for alt in range(len(values)):
            if alt:
                self.obstacles = np.array([i for i in original_obs if int(i) not in self.excluded_ids], int)
                self.carried_obstacles = np.array(sorted(set(self.obstacles) - set(self.carried)), int)
            per_pose = []
            for p, r in zip(np.asarray(positions).reshape(-1, 3), np.asarray(rotations).reshape(-1, 3, 3)):
                self.place(p, r)
                per_pose.append(self.query())
            self.restore()
            refs.append(np.min(per_pose, axis=0))
        self.obstacles = original_obs
        self.carried_obstacles = np.array(sorted(set(self.obstacles) - set(self.carried)), int)
        thresholds = np.asarray(thresholds)
        np.testing.assert_array_equal(np.asarray(refs)[..., None] < thresholds, values[..., None] < thresholds)
        return len(np.asarray(positions).reshape(-1, 3)) * len(values)
