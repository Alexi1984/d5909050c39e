"""Per-frame collision geometry of an L3 dataset (CPU, MuJoCo, restored states, no rollout).

One directory per task. Frames are the dataset's own rows (episode order, t = 0..L-1): row t is the state
sidecar `sim_state[t]`. Geometry, held-object rule and exemptions are those of scene.MetricGeometry; moving
surfaces are sampled by surface.samples at the 25 mm tier that passed the accuracy gate.

Obstacles are split into rigid elements, one per MuJoCo body, because drawers, doors and knobs move relative
to their fixture during a demonstration: an SDF of a whole group would be valid for one joint position only.
Every demonstration of a task must give the same catalog (same groups, assets and sample sets).

Per task directory: catalog.json, catalog.npz (sample sets), assets/*.npz (parts of every rigid element), and
arrays over frames: eef_pose [F,12], element_pose [F,E,12], gripper_pose [F,K,12] (in the end-effector
frame), held_index [F,2] (object index, -1 none), held_pose [F,2,12] (in the end-effector frame).
Poses are (position, row-major rotation).
"""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np

from common import OUT, make_env, load_demo, write_json
from scene import MetricGeometry
from scripts.server.libero_eval.contacts import exempt_reason
from surface import mesh_vertices, samples

CELL = .0025
TIER = .025


def matrix(quaternion):
    w, x, y, z = quaternion
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def relative(model, geom, anchor):
    """Pose of `geom` in the frame of `anchor`; both are fixed to the same body."""
    if model.geom_bodyid[geom] != model.geom_bodyid[anchor]:
        raise ValueError('Geoms of one rigid element must share a body')
    ra = matrix(model.geom_quat[anchor])
    return ra.T @ (model.geom_pos[geom] - model.geom_pos[anchor]), ra.T @ matrix(model.geom_quat[geom])


def vertices(model, geom):
    return mesh_vertices(model, geom) if int(model.geom_type[geom]) == 7 else np.empty((0, 3))


def describe(model, geoms):
    """Parts of a rigid element in the frame of its first geom, and their hash (as CollisionCache.describe)."""
    parts, signature = [], []
    for geom in geoms:
        kind = int(model.geom_type[geom])
        if kind not in (0, 2, 3, 5, 6, 7):
            raise ValueError(f'Unsupported obstacle shape {kind}')
        center, rotation = relative(model, geom, geoms[0])
        part = dict(center=center, rotation=rotation, size=np.array(model.geom_size[geom]), kind=kind, vertices=vertices(model, geom))
        parts.append(part)
        signature += [center, rotation.ravel(), part['size'], [kind, len(part['vertices'])], part['vertices'].ravel()]
    rounded = np.round(np.concatenate(signature + [[CELL]]), 9)
    rounded[rounded == 0] = 0
    return parts, hashlib.sha256(rounded.tobytes()).hexdigest()


def sample_set(geometry, geoms, anchor):
    """Sample points of moving geoms in the frame of `anchor` (rigidly attached; poses from the restored state)."""
    model, data = geometry.model, geometry.data
    ra, pa = data.geom_xmat[anchor].reshape(3, 3), data.geom_xpos[anchor]
    points, radii = [], []
    for geom in geoms:
        p, r = samples(int(model.geom_type[geom]), tuple(model.geom_size[geom]), vertices(model, geom).tobytes(), TIER)
        world = p @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        points.append((world - pa) @ ra)
        radii.append(r)
    return np.concatenate(points), np.concatenate(radii)


def build_catalog(geometry):
    model, names = geometry.model, geometry.names
    groups = sorted(geometry.groups)
    elements, assets = [], {}
    for index, name in enumerate(groups):
        geoms = sorted(int(g) for g in geometry.groups[name])
        for body in sorted({int(model.geom_bodyid[g]) for g in geoms}):
            members = [g for g in geoms if int(model.geom_bodyid[g]) == body]
            parts, key = describe(model, members)
            assets[key] = parts
            elements.append(dict(group=index, key=key, anchor=members[0], geoms=[names[g] for g in members]))
    exempt = [[bool(exempt_reason(kind, name in geometry.rules.target_fixtures, geometry.rules.mode))
               for kind in ('gripper', 'held')] for name in groups]
    gripper = [int(g) for g in geometry.gripper]
    objects = sorted(geometry.object_geoms)
    for name in objects:
        geoms = geometry.object_geoms[name]
        bodies = {int(model.geom_bodyid[g]) for g in geoms}
        root = {int(b) for b in bodies}
        for body in bodies:                                                  # no joint between the object's bodies
            b = body
            while int(model.body_jntnum[b]) == 0 and int(model.body_parentid[b]) != 0:
                b = int(model.body_parentid[b])
            root.add(-1 - b)
        if len({r for r in root if r < 0}) != 1:
            raise ValueError(f'{name} has geoms on separately moving bodies')
    sets = {}
    for k, geom in enumerate(gripper):
        sets[f'gripper_{k}'] = sample_set(geometry, [geom], geom)
    for k, name in enumerate(objects):
        geoms = sorted(int(g) for g in geometry.object_geoms[name])
        sets[f'object_{k}'] = sample_set(geometry, geoms, geoms[0])
    info = dict(groups=groups, exempt=exempt, gripper=[names[g] for g in gripper], objects=objects,
                elements=[dict(group=e['group'], key=e['key'], geoms=e['geoms']) for e in elements],
                rule=geometry.rules.metadata['rule_sha256'], fixture_mode=geometry.rules.mode,
                target_fixtures=sorted(geometry.rules.target_fixtures))
    ids = dict(anchors=np.array([e['anchor'] for e in elements]), gripper=np.array(gripper),
               objects=[sorted(int(g) for g in geometry.object_geoms[name])[0] for name in objects])
    return info, ids, sets, assets


def pose(positions, rotations):
    return np.concatenate((positions, rotations.reshape(len(rotations), 9)), -1)


def save_array(path, value):
    with Path(path).open('xb') as handle:
        np.save(handle, value)


def task_job(job):
    root, out, task, episodes = job
    root, out = Path(root), Path(out)
    start = time.perf_counter()
    first = Path(episodes[0]['official_hdf5'])
    reference = None
    frames = {name: [] for name in ('eef_pose', 'element_pose', 'gripper_pose', 'held_index', 'held_pose')}
    with h5py.File(first, 'r') as handle:
        env = make_env(handle['data'], first.parent.name, first.name)
        for episode in episodes:
            if episode['official_hdf5'] != str(first):
                raise ValueError('One HDF5 file per task expected')
            load_demo(env, handle['data'][episode['demo']])
            with np.load(root / episode['sidecar'], allow_pickle=False) as side:
                states, held_mask, held_names = side['sim_state'], side['held_mask'], side['object_names'].tolist()
                eef = (side['eef_position'], side['eef_rotation'])
            if len(states) != episode['length']:
                raise ValueError('Sidecar length differs from the dataset index')
            env.sim.set_state_from_flattened(states[0])
            env.sim.forward()
            geometry = MetricGeometry(env, first.name)
            info, ids, sets, assets = build_catalog(geometry)
            if reference is None:
                reference = info, sets
                directory = out / f'task-{task:03d}'
                (directory / 'assets').mkdir(parents=True)
                write_json(directory / 'catalog.json', dict(info, task=task, suite=first.parent.name, file=str(first),
                                                            tier_m=TIER, cell_m=CELL))
                with (directory / 'catalog.npz').open('xb') as stream:
                    np.savez(stream, **{f'{k}_{n}': v[i] for k, v in sets.items() for i, n in enumerate(('points', 'radii'))})
                for key, parts in assets.items():
                    with (directory / 'assets' / f'{key}.npz').open('xb') as stream:
                        np.savez(stream, offsets=np.cumsum([0] + [len(p['vertices']) for p in parts]),
                                 vertices=np.concatenate([p['vertices'] for p in parts]),
                                 **{name: np.stack([p[name] for p in parts]) for name in ('center', 'rotation', 'size', 'kind')})
            else:
                if info != reference[0] or any(not np.allclose(sets[k][i], reference[1][k][i], atol=1e-7, rtol=0)
                                               for k in sets for i in (0, 1)):
                    raise ValueError(f"Geometry catalog differs in {episode['demo']}")
            n = len(states)
            arrays = dict(eef_pose=np.zeros((n, 12)), element_pose=np.zeros((n, len(ids['anchors']), 12)),
                          gripper_pose=np.zeros((n, len(ids['gripper']), 12)), held_index=np.full((n, 2), -1),
                          held_pose=np.zeros((n, 2, 12)))
            data = geometry.data
            for t, state in enumerate(states):
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                geometry.context()
                p0, r0 = geometry.p0, geometry.r0
                if np.abs(p0 - eef[0][t]).max() > 1e-9 or np.abs(r0 - eef[1][t]).max() > 1e-9:
                    raise ValueError('Restored end-effector pose differs from the sidecar')
                held = sorted(geometry.held)
                recorded = sorted(name for name, flag in zip(held_names, held_mask[t]) if flag)
                if held != recorded or len(held) > 2:
                    raise ValueError(f'Held objects {held} differ from the sidecar {recorded}')

                def local(geoms):
                    return pose((data.geom_xpos[geoms] - p0) @ r0, r0.T @ data.geom_xmat[geoms].reshape(-1, 3, 3))
                arrays['eef_pose'][t] = np.concatenate((p0, r0.ravel()))
                arrays['element_pose'][t] = pose(data.geom_xpos[ids['anchors']], data.geom_xmat[ids['anchors']].reshape(-1, 3, 3))
                arrays['gripper_pose'][t] = local(ids['gripper'])
                for slot, name in enumerate(held):
                    index = info['objects'].index(name)
                    arrays['held_index'][t, slot] = index
                    arrays['held_pose'][t, slot] = local(np.array([ids['objects'][index]]))[0]
            for name in frames:
                frames[name].append(arrays[name])
        env.close()
    directory = out / f'task-{task:03d}'
    for name, parts in frames.items():
        save_array(directory / f'{name}.npy', np.concatenate(parts))
    record = dict(task=task, episodes=len(episodes), frames=int(sum(e['length'] for e in episodes)), elements=len(info['elements']),
                  groups=len(info['groups']), objects=len(info['objects']), assets=len({e['key'] for e in info['elements']}),
                  seconds=time.perf_counter() - start)
    write_json(directory / 'task.json', dict(record, episode_index=[e['episode_index'] for e in episodes],
                                             length=[e['length'] for e in episodes]))
    print('TASK', json.dumps(record), flush=True)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--tasks', type=int, nargs='*')
    args = p.parse_args()
    root = Path(args.dataset)
    start = time.perf_counter()
    manifest = json.loads((root / 'meta/scene_index.json').read_text())
    if not manifest['complete']:
        raise ValueError('Dataset export is incomplete')
    episodes = sorted(manifest['episodes'], key=lambda e: e['episode_index'])
    if [e['episode_index'] for e in episodes] != list(range(len(episodes))):
        raise ValueError('Episode indices must be contiguous')
    tasks = sorted({e['task_index'] for e in episodes})
    if [e['task_index'] for e in episodes] != sorted(e['task_index'] for e in episodes):
        raise ValueError('Episodes must be ordered by task')
    if args.tasks:
        tasks = [t for t in tasks if t in args.tasks]
    jobs = [(str(root), str(OUT), t, [e for e in episodes if e['task_index'] == t]) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        records = list(pool.map(task_job, jobs))
    first = np.cumsum([0] + [e['length'] for e in episodes])
    write_json(OUT / 'geometry.json', dict(dataset=str(root), tasks=records, frames=int(first[-1]), seconds=time.perf_counter() - start,
                                           complete=len(tasks) == len({e['task_index'] for e in episodes})))
    print('GEOMETRY_EXPORT_OK', len(records), time.perf_counter() - start, flush=True)


if __name__ == '__main__':
    main()
