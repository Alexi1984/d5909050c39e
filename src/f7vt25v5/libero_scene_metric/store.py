"""Exported per-frame collision geometry (export_geometry.py) and element SDFs, as Rows for any frames.

A frame is a row of the training dataset in episode order. `rows(frames)` returns the flattened geometry that
MetricGeometry would give at those contexts: gripper samples at the recorded finger opening, samples of held
objects, and one obstacle element per rigid body. A group is dropped while it is held, and exempt
(group, actor kind) pairs of the collision rules never interact. Used for labels and for the endpoint penalty.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .fast import Atlas, Rows, _expand

ARRAYS = ('eef_pose', 'element_pose', 'gripper_pose', 'held_index', 'held_pose')


def load_asset(path):
    """An asset dict of grid.asset_distance, as written by collision_cache.save_asset."""
    with np.load(path, allow_pickle=False) as f:
        def unpack(v):
            if isinstance(v, dict):
                if set(v) == {'array'}:
                    return torch.from_numpy(f[v['array']].copy())
                return {k: unpack(x) for k, x in v.items()}
            if isinstance(v, list):
                return [unpack(x) for x in v]
            return v
        return unpack(json.loads(str(f['tree'])))


class Task:
    def __init__(self, directory, keys, device, dtype):
        info = json.loads((directory / 'catalog.json').read_text())
        record = json.loads((directory / 'task.json').read_text())
        self.task, self.frames, self.length = record['task'], record['frames'], record['length']
        self.episodes = record['episode_index']
        self.groups, self.objects = info['groups'], info['objects']
        self.element_asset = torch.tensor([keys[e['key']] for e in info['elements']], device=device)
        self.element_group = torch.tensor([e['group'] for e in info['elements']], device=device)
        self.exempt = torch.tensor(info['exempt'], dtype=torch.bool, device=device)                        # [G,2]
        self.object_group = np.array([self.groups.index(n) if n in self.groups else -1 for n in self.objects])
        with np.load(directory / 'catalog.npz', allow_pickle=False) as f:
            def samples(name):
                return (torch.tensor(f[f'{name}_points'], device=device, dtype=torch.double),
                        torch.tensor(f[f'{name}_radii'], device=device, dtype=torch.double))
            gripper = [samples(f'gripper_{k}') for k in range(len(info['gripper']))]
            self.held = [samples(f'object_{k}') for k in range(len(self.objects))]
        self.gripper_points = torch.cat([p for p, _ in gripper])
        self.gripper_radii = torch.cat([r for _, r in gripper])
        self.gripper_set = torch.cat([torch.full((len(p),), k, device=device) for k, (p, _) in enumerate(gripper)])
        for name in ARRAYS:
            setattr(self, name, np.load(directory / f'{name}.npy', allow_pickle=False))
            if len(getattr(self, name)) != self.frames:
                raise ValueError(f'{directory}/{name}.npy has the wrong number of frames')


class GeometryStore:
    def __init__(self, geometry, assets, device, dtype=torch.float32):
        root, assets = Path(geometry), Path(assets)
        meta = json.loads((root / 'geometry.json').read_text())
        if not meta['complete']:
            raise ValueError('Geometry export is incomplete')
        records = sorted(meta['tasks'], key=lambda r: r['task'])
        directories = [root / f"task-{r['task']:03d}" for r in records]
        keys = {}
        for directory in directories:
            for element in json.loads((directory / 'catalog.json').read_text())['elements']:
                keys.setdefault(element['key'], len(keys))
        cell = json.loads((assets / 'manifest.json').read_text())['cell_m']
        self.dataset, self.device = meta['dataset'], torch.device(device)
        self.atlas = Atlas({i: load_asset(assets / f'{key}.npz') for key, i in keys.items()}, device, dtype)
        self.cell = cell
        self.tasks = [Task(d, keys, self.device, dtype) for d in directories]
        self.start = np.cumsum([0] + [t.frames for t in self.tasks])
        self.groups = max(len(t.groups) for t in self.tasks)
        if int(self.start[-1]) != meta['frames']:
            raise ValueError('Frame counts differ from the export index')

    def __len__(self):
        return int(self.start[-1])

    def rows(self, frames):
        """(Rows, position [B,3], rotation [B,3,3]) of dataset frames; geometry of row i is frames[i]."""
        frames = np.asarray(frames)
        b, device = len(frames), self.device
        if b == 0 or frames.min() < 0 or frames.max() >= len(self):
            raise IndexError('Frame out of range')
        position = torch.empty(b, 3, dtype=torch.double, device=device)
        rotation = torch.empty(b, 3, 3, dtype=torch.double, device=device)
        balls, elements = [], []
        owner = np.searchsorted(self.start, frames, side='right') - 1

        def tensor(values):
            return torch.as_tensor(values, device=device)

        def widen(mask):
            return torch.nn.functional.pad(mask, (0, self.groups - mask.shape[1]))
        for t in np.unique(owner):
            task, where = self.tasks[t], np.flatnonzero(owner == t)
            local = frames[where] - self.start[t]
            row, n = tensor(where), len(where)
            eef = tensor(task.eef_pose[local])
            position[row], rotation[row] = eef[:, :3], eef[:, 3:].reshape(n, 3, 3)
            held = task.held_index[local]                                                                   # [n,2]
            group = np.where(held >= 0, task.object_group[np.maximum(held, 0)], -1)
            blocked = torch.zeros(n, len(task.groups) + 1, dtype=torch.bool, device=device)
            blocked[torch.arange(n, device=device)[:, None], tensor(np.where(group >= 0, group, len(task.groups)))] = True
            allowed = [~task.exempt[:, k] & ~blocked[:, :-1] for k in (0, 1)]                              # gripper, held
            carrying = tensor((held >= 0).any(1))
            seen = allowed[0] | (allowed[1] & carrying[:, None])
            i, e = torch.where(seen[:, task.element_group])
            pose = tensor(task.element_pose[local])[i, e]
            asset = task.element_asset[e]
            part, at = _expand(self.atlas.part_start[asset], self.atlas.part_count[asset])
            turn = pose[:, 3:].reshape(-1, 3, 3)[at]
            elements.append((row[i][at], self.atlas.part_leaf[part], task.element_group[e][at],
                             pose[at, :3] + torch.einsum('nij,nj->ni', turn, self.atlas.part_center[part]), turn @ self.atlas.part_rotation[part]))
            grip = tensor(task.gripper_pose[local])
            turn = grip[..., 3:].reshape(n, -1, 3, 3)[:, task.gripper_set]
            points = torch.einsum('nkij,kj->nki', turn, task.gripper_points) + grip[:, task.gripper_set, :3]
            count = len(task.gripper_radii)
            balls.append((row.repeat_interleave(count), points.reshape(-1, 3), task.gripper_radii.repeat(n),
                          widen(allowed[0]).repeat_interleave(count, 0)))
            for slot in range(held.shape[1]):
                for index in np.unique(held[:, slot]):
                    if index < 0:
                        continue
                    mine = np.flatnonzero(held[:, slot] == index)
                    body = tensor(task.held_pose[local[mine], slot])
                    sample, radius = task.held[index]
                    count = len(radius)
                    points = torch.einsum('nij,kj->nki', body[:, 3:].reshape(-1, 3, 3), sample) + body[:, None, :3]
                    balls.append((row[tensor(mine)].repeat_interleave(count), points.reshape(-1, 3), radius.repeat(len(mine)),
                                  widen(allowed[1][tensor(mine)]).repeat_interleave(count, 0)))
        ball = [torch.cat(v) for v in zip(*balls)]
        element = [torch.cat(v) for v in zip(*elements)]
        usable = ball[3].any(1)
        ball = [v[usable] for v in ball]
        return Rows(self.atlas, b, self.groups, *ball, *element), position, rotation
