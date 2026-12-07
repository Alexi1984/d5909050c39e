"""2.5 mm SDFs of actual collision primitives and mesh convex hulls.

Generation is CPU-only and separate from GPU timing. A cache consumer refuses
missing assets; it never silently constructs or substitutes an AABB. The
interpolated distance is unbiased (no half-voxel subtraction); the 1 mm moving
sample radius and the independent MuJoCo accuracy gate determine its bias.
"""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import torch
from f7vt25v5.libero_scene_metric.grid import GridScene


def primitive(points,size,kind):
    p=points.copy()
    if kind==0:return p[:,2]
    if kind==2:return np.linalg.norm(p,axis=-1)-size[0]
    if kind==3:
        p[:,2]-=np.clip(p[:,2],-size[1],size[1]);return np.linalg.norm(p,axis=-1)-size[0]
    if kind==5:q=np.c_[np.linalg.norm(p[:,:2],axis=-1)-size[0],abs(p[:,2])-size[1]]
    elif kind==6:q=abs(p)-size
    else:raise ValueError(kind)
    return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)


def bounds(size,kind,vertices):
    if kind==7:return vertices.min(0),vertices.max(0)
    if kind==0:return None,None
    half=size.copy()
    if kind==2:half[:]=size[0]
    if kind==3:half=np.array([size[0],size[0],size[0]+size[1]])
    if kind==5:half=np.array([size[0],size[0],size[1]])
    return -half,half


def make_asset(parts,cell):
    if len(parts)==1 and parts[0]['kind']!=7:
        p=parts[0]
        if not np.allclose(p['center'],0,atol=1e-8) or not np.allclose(p['rotation'],np.eye(3),atol=1e-8):raise ValueError('Single primitive frame')
        return dict(kind=np.asarray(p['kind']),size=p['size'])
    all_bounds=[]
    for p in parts:
        lo,hi=bounds(p['size'],p['kind'],p['vertices'])
        if lo is None:break
        center=p['center']+.5*(lo+hi)@p['rotation'].T;half=abs(p['rotation'])@(.5*(hi-lo));all_bounds.append((center-half,center+half))
    shape_low=np.min([v[0] for v in all_bounds],axis=0) if len(all_bounds)==len(parts) else None
    shape_high=np.max([v[1] for v in all_bounds],axis=0) if shape_low is not None else None
    # Keep the complete 30 mm audit band inside the grid. Outside, use the
    # physical hull AABB bound, not distance to the expanded grid box.
    low=shape_low-.04 if shape_low is not None else None
    high=shape_high+.04 if shape_low is not None else None
    count=np.ceil((high-low)/cell).astype(int)+1 if low is not None else None
    if low is None or np.prod(count)>8_000_000:
        # Large assemblies stay an exact union of analytic shapes / small
        # convex-hull grids; their cavities are not filled by bounding boxes.
        children=[]
        for p in parts:
            local=dict(p,center=np.zeros(3),rotation=np.eye(3))
            if p['kind']==7:
                lo,hi=bounds(p['size'],7,p['vertices'])
                if np.prod(np.ceil((hi-lo+.08)/cell)+1)>8_000_000:
                    raise ValueError('Single mesh exceeds 8M voxels; no coarsening or AABB fallback')
            children.append(dict(center=p['center'],rotation=p['rotation'],asset=make_asset([local],cell)))
        return dict(pieces=children)
    axes=[np.linspace(a,b,int(n)) for a,b,n in zip(low,high,count)]
    # Bounded construction memory, preserving x/y/z ordering of the grid.
    total=int(np.prod(count));values=np.empty(total)
    for begin in range(0,total,131072):
        idx=np.arange(begin,min(total,begin+131072));ix,iy,iz=np.unravel_index(idx,count)
        xyz=np.c_[axes[0][ix],axes[1][iy],axes[2][iz]];distance=np.full(len(idx),np.inf)
        # An interior point gives an upper bound on point-to-shape distance.
        # AABB signed distances are ONLY broad-phase lower bounds here.
        for p in parts:
            center=p['center']+(p['vertices'].mean(0)@p['rotation'].T if p['kind']==7 else 0)
            distance=np.minimum(distance,np.linalg.norm(xyz-center,axis=-1))
        for p in parts:
            local=(xyz-p['center'])@p['rotation']
            lo,hi=bounds(p['size'],p['kind'],p['vertices'])
            if lo is None:mask=np.ones(len(local),bool)
            else:
                q=abs(local-(lo+hi)*.5)-(hi-lo)*.5
                lower=np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)
                mask=lower<=distance+1e-12
            if not mask.any():continue
            if p['kind']==7:
                from mesh_sdf import distance as convex_distance
                d=convex_distance(local[mask],p['vertices'])
            else:d=primitive(local[mask],p['size'],p['kind'])
            distance[mask]=np.minimum(distance[mask],d)
        values[begin:begin+len(idx)]=distance
    return dict(low=low,high=high,shape_low=shape_low,shape_high=shape_high,error=0.,values=values.reshape(tuple(count)).transpose(2,1,0).copy())


def save_asset(path,asset):
    arrays={}
    def pack(v):
        if isinstance(v,np.ndarray):
            k=f'a{len(arrays)}';arrays[k]=v;return {'array':k}
        if isinstance(v,dict):return {k:pack(x) for k,x in v.items()}
        if isinstance(v,list):return [pack(x) for x in v]
        return v
    tree=pack(asset)
    with path.open('xb') as f:np.savez_compressed(f,tree=np.asarray(json.dumps(tree)),**arrays)


def load_asset(path):
    with np.load(path,allow_pickle=False) as f:
        def unpack(v):
            if isinstance(v,dict):
                if set(v)=={'array'}:return torch.from_numpy(f[v['array']].copy())
                return {k:unpack(x) for k,x in v.items()}
            if isinstance(v,list):return [unpack(x) for x in v]
            return v
        return unpack(json.loads(str(f['tree'])))


def ensure_asset(directory,reuse,key,parts,cell):
    path=Path(directory)/(key+'.npz')
    if path.exists():return
    prior=Path(reuse)/(key+'.npz') if reuse else None;reusable=False
    if prior and prior.exists():
        try:
            with np.load(prior,allow_pickle=False) as f:
                for name in f.files:f[name]
            reusable=True
        except (OSError,ValueError,EOFError,zipfile.BadZipFile):pass
    if reusable:
        with prior.open('rb') as src,path.open('xb') as dst:shutil.copyfileobj(src,dst)
    else:save_asset(path,make_asset(parts,cell))


class CollisionCache:
    def __init__(self,directory,cell=.0025,build=False,reuse=None):
        self.root=Path(directory);self.cell=cell;self.build=build;self.cpu={};self.device={};self.keys=set()
        self.reuse=Path(reuse) if reuse else None
        if build:self.root.mkdir()
        else:
            meta=json.loads((self.root/'manifest.json').read_text())
            if meta['cell_m']!=cell:raise ValueError('SDF voxel size mismatch')

    def describe(self,v,selected):
        ids=np.flatnonzero(selected);anchor=v['centers'][ids[0]];frame=v['rotations'][ids[0]];parts=[];hashdata=[]
        for i in ids:
            verts=v['mesh_vertices'][v['mesh_offsets'][i]:v['mesh_offsets'][i+1]]
            part=dict(center=(v['centers'][i]-anchor)@frame,rotation=frame.T@v['rotations'][i],
                size=v['sizes'][i],kind=int(v['kinds'][i]),vertices=verts);parts.append(part)
            hashdata.extend([part['center'].ravel(),part['rotation'].ravel(),part['size'].ravel(),[part['kind'],len(verts)],verts.ravel()])
        signature=np.round(np.concatenate(hashdata+[np.asarray([self.cell])]),9);signature[signature==0]=0
        key=hashlib.sha256(signature.tobytes()).hexdigest();self.keys.add(key)
        return key,anchor,frame,parts

    def asset(self,v,selected):
        key,anchor,frame,parts=self.describe(v,selected);path=self.root/(key+'.npz')
        if self.build:ensure_asset(self.root,self.reuse,key,parts,self.cell)
        if not self.build and key not in self.cpu:self.cpu[key]=load_asset(path)
        return key,anchor,frame

    def scene(self,data,device):
        b=len(data);g=max(int(v['group_count']) for v in data);n=max(len(v['balls']) for v in data)
        centers=np.zeros((b,g,3));rotations=np.tile(np.eye(3),(b,g,1,1));ids=np.full((b,g),-1)
        balls=np.zeros((b,n,3));radii=np.zeros((b,n));allowed=np.zeros((b,n,g),bool);assets={};local_keys={}
        def move(x):
            if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
            if isinstance(x,list):return [move(v) for v in x]
            return x.to(device) if torch.is_tensor(x) else x
        for bi,v in enumerate(data):
            nn=len(v['balls']);balls[bi,:nn]=v['balls'];radii[bi,:nn]=v['radii']
            for group in range(int(v['group_count'])):
                selected=v['groups']==group;key,anchor,frame=self.asset(v,selected)
                ai=local_keys.setdefault(key,len(local_keys));ids[bi,group]=ai;centers[bi,group]=anchor;rotations[bi,group]=frame
                allowed[bi,:nn,group]=v['allowed'][:,selected].any(-1)
                if not np.all(v['allowed'][:,selected]==allowed[bi,:nn,group,None]):raise ValueError('Mixed actor masks')
                dk=(key,str(device))
                if dk not in self.device:self.device[dk]=move(self.cpu[key])
                assets[ai]=self.device[dk]
        tensor=lambda x:torch.as_tensor(x,device=device)
        return GridScene(*(tensor(x) for x in (centers,rotations,ids,balls,radii,allowed)),assets)

    def metadata(self):
        def size(v):
            if isinstance(v,dict):return sum(size(x) for x in v.values())
            if isinstance(v,list):return sum(size(x) for x in v)
            return v.numel()*v.element_size() if torch.is_tensor(v) else 0
        return dict(unique_assets=len(self.keys),cell_m=self.cell,bytes=sum(size(v) for v in self.cpu.values()),
            directory=str(self.root),geometry='actual collision convex hull / primitive; sampled moving surfaces + 1mm radius')
