"""Collate exported contexts and use the exact upstream noisy source."""
import bootstrap
import json
from pathlib import Path
import numpy as np
import torch
from l2_mapping import A2AScale
from f7vt25v5.libero_scene_metric.geometry import SphereScene
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping,sample_history_state
from f7vt25v5.libero_scene_metric.manifold import pack,from_eef10
from f7vt25v5.libero_scene_metric.metric import SceneMetric
from grid_cache import GridCache


class Windows:
    def __init__(self, root, backend='grid',sdf_cache=None,moving_mm=25):
        self.root=Path(root)
        self.sampling=json.loads((self.root/'sampling.json').read_text())
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        self.scale=A2AScale(self.sampling['args']['stats'])
        self.rows=self.manifest['windows']
        self.backend=backend
        self.moving_mm=moving_mm
        if self.sampling.get('geometry_version')=='collision-hull-surface-v2':
            if not sdf_cache:raise ValueError('Actual collision geometry requires a prebuilt SDF cache')
            from collision_cache import CollisionCache
            self.grids=CollisionCache(sdf_cache)
        else:self.grids=GridCache()
    def load(self, ids, device='cpu', ell=.02, beta=160., noise_sample=0):
        data=[]
        for i in ids:
            with np.load(self.root/f'window-{int(i):05d}.npz',allow_pickle=False) as f:
                data.append({k:f[k] for k in f.files})
                if 'geometry_version' in data[-1]:
                    for k in ('balls','radii','allowed','sphere_geom'):data[-1][k]=data[-1][f'{k}_{self.moving_mm}']
        tensor=lambda a:torch.as_tensor(a,device=device)
        b=len(data);j=max(len(v['centers']) for v in data);n=max(len(v['balls']) for v in data)
        keys={'centers':np.zeros((b,j,3)), 'rotations':np.tile(np.eye(3),(b,j,1,1)),
            'sizes':np.ones((b,j,3)), 'kinds':np.full((b,j),6), 'balls':np.zeros((b,n,3)),
            'radii':np.zeros((b,n)), 'allowed':np.zeros((b,n,j),bool), 'groups':np.full((b,j),-1)}
        for row,v in enumerate(data):
            nn,jj=len(v['balls']),len(v['centers'])
            for k in ('centers','rotations','sizes','kinds','groups'):keys[k][row,:jj]=v[k]
            for k in ('balls','radii'):keys[k][row,:nn]=v[k]
            keys['allowed'][row,:nn,:jj]=v['allowed']
        scene=SphereScene(*(tensor(keys[k]) for k in ('centers','rotations','sizes','kinds','balls','radii','allowed','groups')),
                          max(int(v['group_count']) for v in data))
        if self.backend=='grid':scene=self.grids.scene(data,device)
        p0=tensor(np.stack([v['p0'] for v in data]));r0=tensor(np.stack([v['r0'] for v in data]))
        mapping=HistoryMapping.from_scale(self.scale,p0,r0)
        metric=SceneMetric(mapping,scene,ell,beta)
        # Per-window CPU draws ensure endpoints are independent of batching and
        # GPU scheduling. Production source itself is invoked without rewriting.
        states=[sample_history_state(torch.from_numpy(v['history'])[None],self.scale.raw['command_rotvec'],
            (int(v['seed'])+int(noise_sample)*0x9e3779b97f4a7c15)%(2**63)) for v in data]
        start=tuple(torch.cat([s[k] for s in states],0).to(device) for k in range(3))
        z0=pack(*(s.double() for s in start))
        z1=from_eef10(tensor(np.stack([v['z1'] for v in data])))
        clean=from_eef10(tensor(np.stack([v['history'] for v in data])))
        target=tensor(np.stack([v['target'] for v in data]))
        return metric,z0,z1,clean,start,target,data
