"""Pruned, flattened scene queries and a preconditioned batched geodesic solver.

Objective, endpoints, geometry and quadrature are those of metric.py / solver.py, which stay the
reference implementation. This module evaluates the same numbers with less work:

1. Atlas: every SDF asset is flattened into leaves (one trilinear grid or one analytic primitive);
   all grid values share one buffer, so a batch of queries needs no loop over assets.
2. Rows: the geometry of B problems as flat lists of moving balls and obstacle elements, plus ball
   clusters used only for pruning.
3. candidates(): the (pose, ball, element) triples that come within `cutoff` of given path points;
   cluster lower bounds first (a distance field is 1-Lipschitz), then the balls themselves.
4. FlatScene: distances of those triples only. Each action step is swept at f=0,1/2,1; the end of a
   step and the start of the next are one pose, so a path point has 2H+1 poses instead of 3H.
5. FastMetric.energy(): knots and midpoints once each (2K-1 points instead of 3(K-1)).
6. optimize(): L-BFGS preconditioned by the path Laplacian of the current conformal weights.
7. solve(): screens the straight path, optimises from two starts, and verifies every solution
   against the unpruned geometry; a solution that comes within ell of a dropped triple is continued
   with that geometry added, until nothing within ell is missing.

Energy: E = (K-1)/2 sum_i wbar_i |Delta_i|_g^2 with wbar_i the Simpson average of 1+beta*Phi on
interval i, which is SceneMetric.energy exactly. Queries run in float32, everything else in float64.
"""
import torch

from .manifold import Product, interpolate, so3
from .metric import barrier, pullback_energy
from .paths import reparameterize

INF = float('inf')


class Atlas:
    """All SDF leaves of a set of assets, with asset -> [(leaf, center, rotation)] in CSR form.

    `assets` maps 0..n-1 to the dicts understood by grid.asset_distance. `slack` is twice the largest
    trilinear interpolation error of a 1-Lipschitz function (half a voxel diagonal); pruning by
    cluster lower bounds must allow for it.
    """

    def __init__(self, assets, device, dtype=torch.float32):
        self.dtype, self.device = dtype, torch.device(device)
        if sorted(assets) != list(range(len(assets))):
            raise ValueError('Asset keys must be 0..n-1')
        leaves, parts, start = [], [], [0]
        for key in range(len(assets)):
            parts.extend(self._flatten(assets[key], torch.zeros(3, dtype=torch.double), torch.eye(3, dtype=torch.double), leaves))
            start.append(len(parts))

        def stack(values, kind=dtype):
            return torch.stack([torch.as_tensor(v, dtype=torch.double).cpu() for v in values]).to(device=device, dtype=kind)

        integer = lambda values: torch.tensor(values, dtype=torch.long, device=device)
        self.part_start, self.part_count = integer(start[:-1]), integer([b - a for a, b in zip(start[:-1], start[1:])])
        self.part_leaf = integer([p[0] for p in parts])
        self.part_center, self.part_rotation = stack([p[1] for p in parts], torch.double), stack([p[2] for p in parts], torch.double)
        self.kind = [leaf['kind'] for leaf in leaves]
        for name in ('size', 'low', 'high', 'shape_low', 'shape_high', 'error'):
            setattr(self, name, stack([leaf[name] for leaf in leaves]))
        self.volume = {i: leaf['values'].to(device=device, dtype=dtype) for i, leaf in enumerate(leaves) if leaf['values'] is not None}
        self.slack = max([float(((leaf['high'] - leaf['low']) / (torch.tensor(leaf['count']) - 1)).norm())
                          for leaf in leaves if leaf['values'] is not None], default=0.)

    @classmethod
    def _flatten(cls, asset, center, rotation, leaves):
        double = lambda v: torch.as_tensor(v, dtype=torch.double).cpu()
        if 'pieces' in asset:
            for piece in asset['pieces']:
                yield from cls._flatten(piece['asset'], center + rotation @ double(piece['center']),
                                        rotation @ double(piece['rotation']), leaves)
        elif 'primitives' in asset:
            p = asset['primitives']
            for c, r, size, kind in zip(p['centers'], p['rotations'], p['sizes'], p['kinds']):
                yield cls._analytic(leaves, int(kind), size), center + rotation @ double(c), rotation @ double(r)
        elif 'kind' in asset:
            yield cls._analytic(leaves, int(asset['kind']), asset['size']), center, rotation
        else:
            low, high, values = double(asset['low']), double(asset['high']), asset['values']
            leaves.append(dict(kind=-1, size=torch.zeros(3), low=low, high=high, error=float(asset['error']), values=values,
                               shape_low=double(asset.get('shape_low', low)), shape_high=double(asset.get('shape_high', high)),
                               count=[values.shape[2], values.shape[1], values.shape[0]]))
            yield len(leaves) - 1, center, rotation

    @staticmethod
    def _analytic(leaves, kind, size):
        zero, one = torch.zeros(3), torch.ones(3)
        leaves.append(dict(kind=kind, size=size, low=zero, high=one, shape_low=zero, shape_high=one, error=0.,
                           count=[2, 2, 2], values=None))
        return len(leaves) - 1

    def leaf_distance(self, leaf, local):
        """Distance to one leaf (an int), same arithmetic as grid.asset_distance; local [...,3], leaf frame."""
        if self.kind[leaf] >= 0:
            return primitive_distance(local, self.size[leaf], self.kind[leaf])
        low, high = self.low[leaf], self.high[leaf]
        clamp = local.maximum(low).minimum(high)
        offset = (local - clamp).norm(dim=-1)
        grid = 2 * (clamp - low) / (high - low) - 1
        value = torch.nn.functional.grid_sample(self.volume[leaf][None, None], grid.reshape(1, 1, 1, -1, 3), mode='bilinear',
                                                padding_mode='border', align_corners=True).reshape(local.shape[:-1])
        lower = torch.maximum(self.shape_low[leaf] - local, local - self.shape_high[leaf]).clamp_min(0).norm(dim=-1)
        bound = torch.where(offset > 0, lower, torch.full_like(offset, -INF))
        return torch.maximum(bound, value - offset - self.error[leaf])

    def distance(self, leaf, local):
        """leaf [m], local [m,...,3] -> [m,...]; entries are grouped by leaf."""
        if not len(leaf):
            return local.new_zeros(local.shape[:-1])
        order = torch.argsort(leaf)
        present, count = torch.unique_consecutive(leaf[order], return_counts=True)
        values, begin = [], 0
        for k, n in zip(present.tolist(), count.tolist()):
            values.append(self.leaf_distance(k, local[order[begin:begin + n]]))
            begin += n
        back = torch.empty_like(order)
        back[order] = torch.arange(len(order), device=order.device)
        return torch.cat(values)[back]


def primitive_distance(p, size, kind):
    """The distance of geometry.primitive_sdf for one shape; MuJoCo kinds: 0 plane, 2 sphere, 3 capsule, 5 cylinder, 6 box."""
    if kind == 0:
        return p[..., 2]
    if kind == 2:
        return p.norm(dim=-1).clamp_min(1e-30) - size[0]
    if kind == 3:
        axial = p[..., 2] - p[..., 2].clamp(-size[1], size[1])
        return torch.cat((p[..., :2], axial[..., None]), -1).norm(dim=-1).clamp_min(1e-30) - size[0]
    if kind == 5:
        q = torch.stack((p[..., :2].norm(dim=-1).clamp_min(1e-30) - size[0], p[..., 2].abs() - size[1]), -1)
    elif kind == 6:
        q = p.abs() - size
    else:
        raise ValueError(f'Unsupported shape {kind}')
    return q.clamp_min(0).norm(dim=-1).clamp_min(1e-30) + q.max(-1).values.clamp_max(0)


def _expand(start, count):
    """Concatenated ranges start_i..start_i+count_i-1, and the index i that owns each entry."""
    owner = torch.repeat_interleave(torch.arange(len(count), device=count.device), count)
    first = torch.cumsum(count, 0) - count
    return start[owner] + torch.arange(len(owner), device=count.device) - first[owner], owner


class Rows:
    """Flattened geometry of B problems. Balls are in the end-effector frame, elements in the world.

    ball_key / element_key survive select(), so triples found on different selections compare equal.
    """

    def __init__(self, atlas, size, groups, ball_row, ball, radius, allowed, element_row, leaf, group,
                 center, rotation, cluster=.04):
        self.atlas, self.size, self.groups = atlas, size, groups
        order = torch.argsort(element_row, stable=True)
        self.element_row, self.leaf, self.group = element_row[order], leaf[order], group[order]
        self.center, self.rotation = center[order].to(atlas.dtype), rotation[order].to(atlas.dtype)
        self.element_key = torch.arange(len(order), device=order.device)
        cell = torch.floor(ball / cluster).long() + 512
        if len(cell) and (int(cell.min()) < 0 or int(cell.max()) >= 1024):
            raise ValueError('Moving geometry exceeds the clustering range')
        key = ((ball_row * 1024 + cell[:, 0]) * 1024 + cell[:, 1]) * 1024 + cell[:, 2]
        unique, inverse = torch.unique(key, return_inverse=True)
        order = torch.argsort(inverse, stable=True)
        self.ball_row, self.ball = ball_row[order], ball[order].to(atlas.dtype)
        self.radius, self.allowed = radius[order].to(atlas.dtype), allowed[order]
        self.ball_key = torch.arange(len(order), device=order.device)
        owner, n = inverse[order], len(unique)
        self.cluster_count = torch.bincount(owner, minlength=n)
        self.cluster_row = torch.zeros(n, dtype=torch.long, device=ball.device).scatter_(0, owner, self.ball_row)
        index = owner[:, None].expand(-1, 3)
        low = self.ball.new_full((n, 3), INF).scatter_reduce(0, index, self.ball, 'amin')
        high = self.ball.new_full((n, 3), -INF).scatter_reduce(0, index, self.ball, 'amax')
        self.cluster_center = .5 * (low + high)
        reach = (self.ball - self.cluster_center[owner]).norm(dim=-1) + self.radius
        self.cluster_radius = self.ball.new_zeros(n).scatter_reduce(0, owner, reach, 'amax')
        self.keys = (len(self.ball), len(self.leaf))
        self._index()

    def _index(self):
        self.element_count = torch.bincount(self.element_row, minlength=self.size)
        self.element_start = torch.cumsum(self.element_count, 0) - self.element_count
        self.cluster_start = torch.cumsum(self.cluster_count, 0) - self.cluster_count

    @classmethod
    def from_scene(cls, scene, atlas, cluster=.04):
        """From a GridScene whose asset ids are the atlas keys."""
        row, n = torch.where(scene.allowed.any(-1))
        er, eg = torch.where((scene.asset_ids >= 0) & scene.allowed.any(1))
        asset = scene.asset_ids[er, eg]
        part, owner = _expand(atlas.part_start[asset], atlas.part_count[asset])
        c, r = scene.centers[er, eg][owner], scene.rotations[er, eg][owner]
        center = c + torch.einsum('nij,nj->ni', r, atlas.part_center[part].to(c.dtype))
        rotation = r @ atlas.part_rotation[part].to(r.dtype)
        return cls(atlas, len(scene.balls), scene.group_count, row, scene.balls[row, n], scene.radii[row, n],
                   scene.allowed[row, n], er[owner], atlas.part_leaf[part], eg[owner], center, rotation, cluster)

    def select(self, ids):
        """Distinct rows, in the given order."""
        inverse = torch.full((self.size,), -1, device=ids.device)
        inverse[ids] = torch.arange(len(ids), device=ids.device)
        out = object.__new__(Rows)
        out.atlas, out.size, out.groups, out.keys = self.atlas, len(ids), self.groups, self.keys

        def keep(row):
            """Entries of the chosen rows, sorted by new row (the CSR layouts below rely on it)."""
            index = torch.where(inverse[row] >= 0)[0]
            return index[torch.argsort(inverse[row[index]], stable=True)]

        e, b, c = keep(self.element_row), keep(self.ball_row), keep(self.cluster_row)
        for name in ('leaf', 'group', 'center', 'rotation', 'element_key'):
            setattr(out, name, getattr(self, name)[e])
        for name in ('ball', 'radius', 'allowed', 'ball_key'):
            setattr(out, name, getattr(self, name)[b])
        for name in ('cluster_count', 'cluster_center', 'cluster_radius'):
            setattr(out, name, getattr(self, name)[c])
        out.element_row, out.ball_row, out.cluster_row = (inverse[v] for v in
            (self.element_row[e], self.ball_row[b], self.cluster_row[c]))
        out._index()
        return out

    def key(self, pose, ball, element, poses):
        balls, elements = self.keys
        return (self.ball_key[ball] * elements + self.element_key[element]) * poses + pose


def unique_poses(mapping, x):
    """[B,Q,2H+1] poses: the context pose, then the middle and the end of every action step."""
    p, r = mapping.poses(x, 3)
    return (torch.cat((p[:, :, :1, 0], p[:, :, :, 1:].flatten(2, 3)), 2),
            torch.cat((r[:, :, :1, 0], r[:, :, :, 1:].flatten(2, 3)), 2))


def candidates(rows, position, rotation, cutoff, budget=2 ** 24):
    """(pose, ball, element) triples with min over the Q path points of the distance < cutoff.

    position [B,Q,P,3], rotation [B,Q,P,3,3]. Returns (row, pose, ball, element, minimum), where
    ball and element index the flat arrays of `rows`. Nothing below the cutoff is dropped: a cluster
    distance minus the cluster radius minus atlas.slack bounds every ball distance from below (the
    extension of a grid outside its domain underestimates the true distance).
    """
    atlas = rows.atlas
    q, p = position.shape[1:3]
    pos = position.transpose(1, 2).to(atlas.dtype)                                     # [B,P,Q,3]
    rot = rotation.transpose(1, 2).to(atlas.dtype)
    element, cluster = _expand(rows.element_start[rows.cluster_row], rows.element_count[rows.cluster_row])
    step = max(1, budget // (p * q))
    near = []
    for c, e in zip(cluster.split(step), element.split(step)):
        row = rows.cluster_row[c]
        point = pos[row] + torch.einsum('npqij,nj->npqi', rot[row], rows.cluster_center[c])
        local = torch.einsum('npqi,nij->npqj', point - rows.center[e][:, None, None], rows.rotation[e])
        lower = atlas.distance(rows.leaf[e], local.reshape(len(c), p * q, 3)).reshape(len(c), p, q).amin(-1)
        near.append(lower - rows.cluster_radius[c][:, None] < cutoff + atlas.slack)
    n, pose = torch.where(torch.cat(near))
    c, e = cluster[n], element[n]
    ball, owner = _expand(rows.cluster_start[c], rows.cluster_count[c])
    allowed = torch.where(rows.allowed[ball, rows.group[e[owner]]])[0]
    ball, owner = ball[allowed], owner[allowed]
    e, pose = e[owner], pose[owner]
    step, low = max(1, budget // q), []
    for n, m, t in zip(ball.split(step), e.split(step), pose.split(step)):
        row = rows.ball_row[n]
        point = pos[row, t] + torch.einsum('nqij,nj->nqi', rot[row, t], rows.ball[n])
        local = torch.einsum('nqi,nij->nqj', point - rows.center[m][:, None], rows.rotation[m])
        low.append(atlas.distance(rows.leaf[m], local).amin(-1) - rows.radius[n])
    low = torch.cat(low)
    hit = torch.where(low < cutoff)[0]
    return rows.ball_row[ball[hit]], pose[hit], ball[hit], e[hit], low[hit]


class FlatScene:
    """Distances of a fixed list of (row, pose, ball, element) triples."""
    FIELDS = ('row', 'pose', 'ball', 'radius', 'leaf', 'group', 'center', 'rotation')

    def __init__(self, atlas, size, groups, **fields):
        self.atlas, self.size, self.groups = atlas, size, groups
        order = torch.argsort(fields['leaf'], stable=True)
        for name in self.FIELDS:
            setattr(self, name, fields[name][order])
        leaf, count = torch.unique_consecutive(self.leaf, return_counts=True)
        self.segments = list(zip(leaf.tolist(), count.tolist()))

    @classmethod
    def build(cls, rows, row, pose, ball, element):
        return cls(rows.atlas, rows.size, rows.groups, row=row, pose=pose, ball=rows.ball[ball], radius=rows.radius[ball],
                   leaf=rows.leaf[element], group=rows.group[element], center=rows.center[element], rotation=rows.rotation[element])

    def _take(self, size, row, index):
        return FlatScene(self.atlas, size, self.groups, row=row,
                         **{name: getattr(self, name)[index] for name in self.FIELDS if name != 'row'})

    def select(self, ids):
        """Distinct rows, in the given order."""
        inverse = torch.full((self.size,), -1, device=ids.device)
        inverse[ids] = torch.arange(len(ids), device=ids.device)
        row = inverse[self.row]
        keep = torch.where(row >= 0)[0]
        return self._take(len(ids), row[keep], keep)

    def repeat(self, times):
        """Every row `times` times: new row = times*row + copy."""
        index = torch.arange(len(self.row), device=self.row.device).repeat_interleave(times)
        copy = torch.arange(times, device=index.device).repeat(len(self.row))
        return self._take(self.size * times, self.row[index] * times + copy, index)

    def blocks(self, queries, budget=2 ** 24, memory=2 ** 26):
        """Blocks of triples: (begin, end, [(slice, leaf)]) with at most `memory` points per block."""
        step, begin, pieces, size = max(1, budget // queries), 0, [], 0
        first = 0
        for leaf, count in self.segments:
            for low in range(begin, begin + count, step):
                high = min(begin + count, low + step)
                if size and size + (high - low) > memory // queries:
                    yield first, low, pieces
                    first, pieces, size = low, [], 0
                pieces.append((slice(low, high), leaf))
                size += high - low
            begin += count
        if pieces:
            yield first, begin, pieces

    def distances(self, position, rotation, limit):
        """[B,Q,H,G]: distance of each step and group where it is below `limit`, else inf."""
        return _FlatDistances.apply(position, rotation, self, limit)


class _FlatDistances(torch.autograd.Function):
    """As grid._GridDistances: first derivative of the nearest sampled feature (a witness) only."""

    @staticmethod
    def forward(ctx, position, rotation, scene, limit):
        b, q, n = position.shape[:3]
        g, dtype = scene.groups, scene.atlas.dtype
        pos = position.transpose(1, 2).reshape(b * n, q, 3).to(dtype)
        rot = rotation.transpose(1, 2).reshape(b * n, q, 3, 3).to(dtype)
        place = scene.row * n + scene.pose
        best = pos.new_full((b * n * q * g,), INF)
        witness = torch.full_like(best, len(scene.row), dtype=torch.long)
        found = []
        for begin, end, segments in scene.blocks(q):
            value = pos.new_empty((end - begin, q))
            for part, leaf in segments:
                at = place[part]
                point = pos[at] + torch.einsum('nqij,nj->nqi', rot[at], scene.ball[part])
                local = torch.einsum('nqi,nij->nqj', point - scene.center[part][:, None], scene.rotation[part])
                value[part.start - begin:part.stop - begin] = scene.atlas.leaf_distance(leaf, local) - scene.radius[part][:, None]
            m, t = torch.where(value < limit)
            found.append((value[m, t], (place[begin + m] * q + t) * g + scene.group[begin + m], begin + m))
        if found:
            value, segment, entry = (torch.cat(v) for v in zip(*found))
            best.scatter_reduce_(0, segment, value, 'amin')
            tie = value == best[segment]
            witness.scatter_reduce_(0, segment[tie], entry[tie], 'amin')
        step, sub = best.reshape(b, n, q, g).unfold(1, 3, 2).min(-1)                     # [B,H,Q,G]
        row, h, t, group = torch.where(torch.isfinite(step))
        ctx.sizes = (b, n, q)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            pose = 2 * h + sub[row, h, t, group]
            at = row * n + pose
            entry = witness.reshape(b, n, q, g)[row, pose, t, group]
            point = pos[at, t] + torch.einsum('nij,nj->ni', rot[at, t], scene.ball[entry])
            local = torch.einsum('ni,nij->nj', point - scene.center[entry], scene.rotation[entry])
            unit = local.detach()
            if len(local):
                with torch.enable_grad():
                    local = unit.requires_grad_(True)
                    unit = torch.autograd.grad(scene.atlas.distance(scene.leaf[entry], local[:, None]).sum(), local)[0]
            normal = torch.einsum('nij,nj->ni', scene.rotation[entry], unit)
            ctx.save_for_backward(normal, scene.ball[entry], at * q + t, row, h, t, group)
        return step.permute(0, 2, 1, 3).to(position.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        b, n, q = ctx.sizes
        normal, ball, index, row, h, t, group = ctx.saved_tensors
        force = grad.permute(0, 2, 1, 3)[row, h, t, group][:, None] * normal.to(grad.dtype)
        dp = grad.new_zeros(b * n * q, 3).index_add_(0, index, force)
        dr = grad.new_zeros(b * n * q, 9).index_add_(0, index, (force[:, :, None] * ball.to(grad.dtype)[:, None]).flatten(1))
        return dp.reshape(b, n, q, 3).transpose(1, 2), dr.reshape(b, n, q, 3, 3).transpose(1, 2), None, None


class FastMetric:
    space = Product()

    def __init__(self, mapping, scene, ell, beta, form='conformal'):
        if form not in ('conformal', 'pullback'):
            raise ValueError(f'Unknown scene metric {form!r}')
        self.form = form
        self.mapping, self.scene, self.ell, self.beta = mapping, scene, ell, beta

    def select(self, ids):
        return FastMetric(self.mapping.select(ids), self.scene.select(ids), self.ell, self.beta, self.form)

    def repeat(self, times):
        ids = torch.arange(self.scene.size, device=self.mapping.position.device).repeat_interleave(times)
        return FastMetric(self.mapping.select(ids), self.scene.repeat(times), self.ell, self.beta, self.form)

    def distances(self, x):
        return self.scene.distances(*unique_poses(self.mapping, x), self.ell)

    def penalty(self, x):
        """J as in SceneMetric.penalty, [B,Q,H,13] -> [B,Q]."""
        return barrier(self.distances(x), self.ell).sum((-2, -1))

    def energy(self, points):
        """(E [B], wbar [B,K-1])."""
        space, k = self.space, points.shape[1]
        delta = space.log(points[:, :-1], points[:, 1:])
        samples = torch.cat((points, space.exp(points[:, :-1], .5 * delta)), 1)
        if self.form == 'pullback':
            energy = pullback_energy(delta, self.distances(samples), self.ell, self.beta)
            return energy, points.new_ones((len(points), k - 1))
        w = 1 + self.beta * self.penalty(samples)
        wbar = (w[:, :k - 1] + w[:, 1:k] + 4 * w[:, k:]) / 6
        return .5 * (k - 1) * (wbar * space.norm2(delta)).sum(1), wbar


def tridiagonal_solve(diagonal, off, rhs):
    """Thomas elimination; diagonal [B,N], off [B,N-1] couples j and j+1, rhs [B,N,D]."""
    n = diagonal.shape[1]
    c, d, pivot = [], [rhs[:, 0] / diagonal[:, 0, None]], diagonal[:, 0]
    for j in range(1, n):
        c.append(off[:, j - 1] / pivot)
        pivot = diagonal[:, j] - off[:, j - 1] * c[-1]
        d.append((rhs[:, j] - off[:, j - 1, None] * d[-1]) / pivot[:, None])
    out = [d[-1]]
    for j in range(n - 2, -1, -1):
        out.append(d[j] - c[j][:, None] * out[-1])
    return torch.stack(out[::-1], 1)


def precondition(flat, wbar):
    """T_w^{-1} flat / (K-1): inverse Hessian of E*(7H) at frozen weights wbar [B,K-1]."""
    k = wbar.shape[1]
    r = flat.reshape(len(flat), k - 1, -1)
    return (tridiagonal_solve(wbar[:, :-1] + wbar[:, 1:], -wbar[:, 1:-1], r) / k).reshape(flat.shape)


def optimize(metric, initial, max_iterations=60, gradient_tolerance=1e-4, relative_tolerance=1e-4,
             stall=3, history_size=8, step_limit=4., preconditioned=True, curvature=None, line_search_steps=20):
    """Preconditioned Riemannian L-BFGS; endpoints fixed, one state per row. Minimises E*(7H).

    Armijo backtracking, or with `curvature` (e.g. .9) a weak Wolfe bisection search, which copes better
    with the kinks of the barrier (the nearest feature changes). status: 0 gradient tolerance, 1 relative
    energy decrease below `relative_tolerance` in `stall` consecutive iterations, 2 no Armijo step,
    3 iteration limit, 4 non-finite start.
    """
    space = metric.space
    total, knots, horizon = initial.shape[:3]
    inner, device = (knots - 2, horizon, 7), initial.device
    out = initial.detach().clone()
    info = dict(energy=out.new_full((total,), float('nan')), gradient_inf=out.new_full((total,), float('nan')))
    for name in ('iterations', 'status', 'evaluations'):
        info[name] = torch.zeros(total, dtype=torch.long, device=device)

    def value_grad(m, p):
        v = p.new_zeros((len(p),) + inner, requires_grad=True)
        energy, wbar = m.energy(torch.cat((p[:, :1], space.exp(p[:, 1:-1], v), p[:, -1:]), 1))
        energy = energy * space.divisor(p)
        gradient = torch.autograd.grad(energy.sum(), v)[0]
        return energy.detach(), gradient.flatten(1), wbar.detach()

    def base(vector, wbar):
        return precondition(vector, wbar) if preconditioned else vector / (2 * (knots - 1))

    live = torch.arange(total, device=device)
    points = initial.detach()
    energy, gradient, wbar = value_grad(metric, points)
    evaluations = torch.ones(total, dtype=torch.long, device=device)
    small = torch.zeros(total, dtype=torch.long, device=device)
    bad = ~(torch.isfinite(energy) & torch.isfinite(gradient).all(-1))
    finished = bad | (gradient.abs().amax(-1) <= gradient_tolerance)
    status = torch.where(bad, 4, 0)
    history = []
    for iteration in range(max_iterations + 1):
        if iteration == max_iterations:
            status = torch.where(finished, status, 3)
            finished = torch.ones_like(finished)
        if finished.any():
            done = torch.where(finished)[0]
            where = live[done]
            out[where], info['energy'][where] = points[done], energy[done] / space.divisor(points)
            info['gradient_inf'][where] = gradient[done].abs().amax(-1)
            info['iterations'][where], info['status'][where] = iteration, status[done]
            info['evaluations'][where] = evaluations[done]
            keep = torch.where(~finished)[0]
            if not len(keep):
                break
            metric = metric.select(keep)
            live, points, energy, gradient, wbar = live[keep], points[keep], energy[keep], gradient[keep], wbar[keep]
            evaluations, small = evaluations[keep], small[keep]
            history = [(s[keep], y[keep], rho[keep]) for s, y, rho in history]
        q, alphas = gradient.clone(), []
        for s, y, rho in reversed(history):
            a = rho * (s * q).sum(-1)
            q = q - a[:, None] * y
            alphas.append(a)
        direction = base(q, wbar)
        if history:
            s, y, rho = history[-1]
            gamma = (s * y).sum(-1) / (y * base(y, wbar)).sum(-1).clamp_min(1e-24)
            direction = torch.where(rho > 0, gamma.clamp(.05, 20), torch.ones_like(gamma))[:, None] * direction
        for (s, y, rho), a in zip(history, reversed(alphas)):
            direction = direction + s * (a - rho * (y * direction).sum(-1))[:, None]
        direction = -direction
        wrong = ((direction * gradient).sum(-1) >= 0) | ~torch.isfinite(direction).all(-1)
        direction = torch.where(wrong[:, None], -base(gradient, wbar), direction)
        direction = direction * (step_limit / direction.norm(dim=-1).clamp_min(step_limit))[:, None]
        descent = (direction * gradient).sum(-1)
        scale, low, high = torch.ones_like(energy), torch.zeros_like(energy), torch.full_like(energy, INF)
        new = [v.clone() for v in (points, energy, gradient, wbar)]
        reached = torch.zeros_like(wrong)                                     # an Armijo point has been stored
        pending = torch.arange(len(live), device=device)
        for _ in range(line_search_steps):
            part = metric if len(pending) == len(live) else metric.select(pending)
            move = (scale[pending, None] * direction[pending]).reshape((len(pending),) + inner)
            trial = torch.cat((points[pending, :1], space.exp(points[pending, 1:-1], move), points[pending, -1:]), 1)
            result = (trial,) + value_grad(part, trial)
            evaluations[pending] += 1
            good = torch.isfinite(result[1]) & torch.isfinite(result[2]).all(-1)
            good &= result[1] <= energy[pending] + 1e-4 * scale[pending] * descent[pending]
            for target, value in zip(new, result):
                target[pending[good]] = value[good]
            reached[pending[good]] = True
            if curvature is None:
                accepted = good
            else:
                # The slope along exp(p, t*direction) at t is gradient(trial).direction (constant body velocity).
                slope = (result[2] * direction[pending]).sum(-1)
                accepted = good & (slope >= curvature * descent[pending])
                low[pending[good & ~accepted]] = scale[pending[good & ~accepted]]
            high[pending[~good]] = scale[pending[~good]]
            pending = pending[~accepted]
            if not len(pending):
                break
            scale[pending] = torch.where(torch.isinf(high[pending]), 2 * scale[pending], .5 * (low[pending] + high[pending]))
        failed = ~reached
        step = space.log(points[:, 1:-1], new[0][:, 1:-1])
        turn = so3.exp(-.5 * step[..., 3:6])

        def transport(vector):
            """Product.transport along `step`, with the rotation computed once."""
            v = vector.reshape((len(vector),) + inner)
            return torch.cat((v[..., :3], (turn @ v[..., 3:6, None]).squeeze(-1), v[..., 6:7]), -1).flatten(1)

        s, y = transport(step.flatten(1)), new[2] - transport(gradient)
        history = [(transport(a), transport(c), rho) for a, c, rho in history]
        sy = (s * y).sum(-1)
        usable = ~failed & (sy > 1e-12 * s.norm(dim=-1) * y.norm(dim=-1))
        history.append((s, y, torch.where(usable, 1 / sy.clamp_min(1e-30), torch.zeros_like(sy))))
        history = history[-history_size:]
        little = (energy - new[1]).abs() <= relative_tolerance * energy.abs().clamp_min(1e-9)
        small = torch.where(little, small + 1, torch.zeros_like(small))
        points, energy, gradient, wbar = new
        flat = gradient.abs().amax(-1) <= gradient_tolerance
        finished = flat | (small >= stall) | failed
        status = torch.where(flat, 0, torch.where(failed, 2, 1))
    return out, info


def straight_path(a0, a1, knots):
    t = torch.linspace(0, 1, knots, device=a0.device, dtype=a0.dtype)
    line = interpolate(Product(), a0[:, None], a1[:, None], t[None, :, None, None])
    line[:, 0], line[:, -1] = a0, a1
    return line


def bent_path(metric, straight):
    """The second start of solver.initial_guesses: half-sine push away from the barrier."""
    space = metric.space
    v = torch.zeros_like(space.log(straight, straight), requires_grad=True)
    gradient = torch.autograd.grad(barrier(metric.distances(space.exp(straight, v)), metric.ell).sum(), v)[0]
    direction = -gradient / gradient.flatten(2).norm(dim=-1).clamp_min(1e-12)[..., None, None]
    t = torch.linspace(0, 1, straight.shape[1], device=straight.device, dtype=straight.dtype)
    bent = space.exp(straight, 2 * torch.sin(torch.pi * t)[None, :, None, None] * direction)
    bent[:, 0], bent[:, -1] = straight[:, 0], straight[:, -1]
    return bent.detach()


def quadrature_points(points):
    """Knots and interval midpoints: every state whose Phi enters the energy."""
    delta = Product.log(points[:, :-1], points[:, 1:])
    return torch.cat((points, Product.exp(points[:, :-1], .5 * delta)), 1)


def _refine(rows, mapping, scene, keys, guesses, ell, beta, margin, rounds, options, form='conformal'):
    """Optimise guesses [B,S,K,H,13], verify, and repeat the rows that met dropped geometry."""
    b, s, k = guesses.shape[:3]
    metric = FastMetric(mapping, scene, ell, beta, form)
    solved, info = optimize(metric.repeat(s), guesses.flatten(0, 1), **options)
    solved = solved.reshape(guesses.shape)
    info = {name: value.reshape(b, s) for name, value in info.items()}
    info['rounds'] = torch.ones(b, dtype=torch.long, device=guesses.device)
    with torch.no_grad():
        states = torch.cat([quadrature_points(solved[:, i]) for i in range(s)], 1)
        position, rotation = unique_poses(mapping, states)
        row, pose, ball, element, _ = candidates(rows, position, rotation, ell)
        missing = row[~torch.isin(rows.key(pose, ball, element, position.shape[2]), keys)]
        bad = torch.zeros(b, dtype=torch.bool, device=guesses.device)
        bad[missing] = True
    info['unverified'] = bad.clone()
    if not bad.any() or rounds <= 1:
        return solved, info
    ids = torch.where(bad)[0]
    part, mapped = rows.select(ids), mapping.select(ids)
    with torch.no_grad():
        # Keep everything near the straight path and near both current solutions.
        line = straight_path(guesses[ids, 0, 0], guesses[ids, 0, -1], k)
        position, rotation = unique_poses(mapped, torch.cat((quadrature_points(line), states[ids]), 1))
        triple = candidates(part, position, rotation, ell + margin)[:4]
    again, more = _refine(part, mapped, FlatScene.build(part, *triple), part.key(*triple[1:], position.shape[2]),
                          solved[ids], ell, beta, margin, rounds - 1, options, form=form)
    solved[ids] = again
    for name in ('iterations', 'evaluations', 'rounds'):
        info[name][ids] += more[name]
    for name in ('energy', 'gradient_inf', 'status', 'unverified'):
        info[name][ids] = more[name]
    return solved, info


def solve(rows, mapping, a0, a1, ell, beta, *, form='conformal', margin=.03, knots=17, starts=2, rounds=4, **options):
    """Geodesics between a0 and a1 [B,H,13]: (points, velocities, info) with [B,K,...] tensors.

    A problem whose straight path has Phi=0 at all 2K-1 quadrature points keeps the straight path:
    the discrete energy is stationary there, so both starts would return it. info (per problem):
    affected, straight_gap (inf when above ell+margin), straight_energy and energy (E, not E*7H),
    gradient_inf, iterations, evaluations, status, winner, rounds, triples, unverified (geometry
    still missing after `rounds` rounds), g_length.
    """
    if form not in ('conformal', 'pullback'):
        raise ValueError(f'Unknown scene metric {form!r}')
    space, b, device = Product(), len(a0), a0.device
    line = straight_path(a0, a1, knots)
    points = line.clone()
    with torch.no_grad():
        position, rotation = unique_poses(mapping, quadrature_points(line))
        row, pose, ball, element, low = candidates(rows, position, rotation, ell + margin)
        straight_energy = .5 * space.norm2(space.log(a0, a1))
    gap = torch.full((b,), INF, device=device, dtype=low.dtype).scatter_reduce(0, row, low, 'amin')
    info = dict(affected=gap < ell, straight_gap=gap.to(a0.dtype), straight_energy=straight_energy.clone(),
                energy=straight_energy, gradient_inf=torch.zeros_like(straight_energy),
                triples=torch.bincount(row, minlength=b), unverified=torch.zeros(b, dtype=torch.bool, device=device))
    for name in ('iterations', 'evaluations', 'status', 'winner', 'rounds'):
        info[name] = torch.zeros(b, dtype=torch.long, device=device)
    todo = torch.where(info['affected'])[0]
    if len(todo):
        mapped = mapping.select(todo)
        scene = FlatScene.build(rows, row, pose, ball, element).select(todo)
        metric = FastMetric(mapped, scene, ell, beta, form)
        with torch.no_grad():
            info['straight_energy'][todo] = metric.energy(line[todo])[0]
        guesses = torch.stack((line[todo], bent_path(metric, line[todo]))[:starts], 1)
        keys = rows.key(pose, ball, element, position.shape[2])
        solved, details = _refine(rows.select(todo), mapped, scene, keys, guesses, ell, beta, margin, rounds, options, form=form)
        winner = torch.nan_to_num(details['energy'], nan=INF).argmin(-1)
        pick = torch.arange(len(todo), device=device)
        points[todo], info['winner'][todo] = solved[pick, winner], winner
        for name in ('energy', 'gradient_inf', 'iterations', 'evaluations', 'status'):
            info[name][todo] = details[name][pick, winner]
        for name in ('rounds', 'unverified'):
            info[name][todo] = details[name]
    path, velocity, info['g_length'] = reparameterize(points, space)
    straight = ~info['affected']
    path[straight] = line[straight]
    velocity[straight] = space.log(a0[straight], a1[straight])[:, None].expand(-1, knots, -1, -1)
    return path, velocity, info
