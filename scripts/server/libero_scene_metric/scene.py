"""L1c exact geometry and conservative primitive/sphere export (CPU only)."""
import numpy as np
from geometry import Distances
from l2_distance import ThresholdDistances
from scripts.server.libero_eval.contacts import ContactReader, exempt_reason


class MetricGeometry(ThresholdDistances):
    def __init__(self, env, task):
        super().__init__(env)
        self.rules = ContactReader(env, task)
        # Reuse the complete body-subtree ownership from L4, with task rules.
        self.groups = {name: np.asarray([g for g,o in self.rules.owner.items() if o == name], int)
                       for name in sorted(self.rules.kinds) if name not in self.rules.targets}
        self.group_names = list(self.groups)
        self.obstacles = np.concatenate(list(self.groups.values()))

    def context(self):
        super().context()
        self.pairs = []
        for name, obs in self.groups.items():
            if name in self.held:
                continue
            target = name in self.rules.target_fixtures
            for kind, moving in (('gripper', self.gripper), ('held', self.carried)):
                if len(moving) and not exempt_reason(kind, target, self.rules.mode):
                    self.pairs.append((name, moving, obs))

    def exact(self, positions, rotations):
        minimum = 10.
        try:
            for p,r in zip(np.asarray(positions).reshape(-1,3),np.asarray(rotations).reshape(-1,3,3)):
                self.place(p,r)
                for _,moving,obs in self.pairs:
                    minimum = min(minimum, self.minimum(moving,obs))
        finally:
            self.restore()
        return minimum

    def threshold_set(self,positions,rotations):
        """L2 native threshold witnesses (not penetration magnitudes)."""
        values=[self.minimum_poses(np.asarray(positions).reshape(-1,3),
            np.asarray(rotations).reshape(-1,3,3),moving,obstacles,False)[0]
            for _,moving,obstacles in self.pairs]
        return min(values,default=.05)

    def export(self, cell=.025):
        """Meshes/ellipsoids -> local AABB. Balls cover each AABB cell.

        Coarse OBBs fill mesh cavities. This bias is audited; no accuracy claim
        is made from the fact that the cover contains the collision shape.
        """
        obs = sorted({int(g) for _,_,gg in self.pairs for g in gg})
        moving = sorted({int(g) for _,gg,_ in self.pairs for g in gg})
        groups = sorted({n for n,_,_ in self.pairs})
        balls, radii, owners = [], [], []
        model, data = self.model, self.data
        for gid in moving:
            if model.geom_type[gid] == 2:
                centers = np.zeros((1,3)); radius = float(model.geom_size[gid,0])
            else:
                center, half = model.geom_aabb[gid,:3],model.geom_aabb[gid,3:]
                n = np.maximum(1,np.ceil(2*half/cell).astype(int))
                grid = [(np.arange(k)+.5)/k*2-1 for k in n]
                centers = np.stack(np.meshgrid(*grid,indexing='ij'),-1).reshape(-1,3)*half+center
                radius = float(np.linalg.norm(half/n))
            rr = data.geom_xmat[gid].reshape(3,3)
            world = centers@rr.T+data.geom_xpos[gid]
            balls.extend((world-self.p0)@self.r0);radii.extend([radius]*len(centers));owners.extend([gid]*len(centers))
        centers, rotations, sizes, kinds, group_ids = [],[],[],[],[]
        for gid in obs:
            kind = int(model.geom_type[gid]);r = data.geom_xmat[gid].reshape(3,3)
            c = data.geom_xpos[gid].copy();size=model.geom_size[gid].copy()
            if kind not in (0,2,3,5,6):
                c += r@model.geom_aabb[gid,:3];size=model.geom_aabb[gid,3:].copy();kind=6
            centers.append(c);rotations.append(r);sizes.append(size);kinds.append(kind)
            group_ids.append(next(groups.index(n) for n,_,gg in self.pairs if gid in gg))
        allowed = np.zeros((len(balls),len(obs)),bool)
        for _,ms,os in self.pairs:
            allowed |= np.isin(owners,ms)[:,None]&np.isin(obs,os)[None]
        return dict(centers=np.asarray(centers),rotations=np.asarray(rotations),sizes=np.asarray(sizes),
            kinds=np.asarray(kinds),balls=np.asarray(balls),radii=np.asarray(radii),allowed=allowed,
            groups=np.asarray(group_ids),group_count=np.asarray(len(groups)),
            held_count=np.asarray(len(self.held)),sphere_geom=np.asarray(owners),obstacle_geom=np.asarray(obs))
