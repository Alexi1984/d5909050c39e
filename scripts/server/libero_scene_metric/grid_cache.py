"""Deduplicate object-local SDF assets across restored contexts.

Only the primitive geometry exported by scene.py is consumed. Hashing uses
rounded local coordinates (1 nm); the extra 1e-8 m safety bound covers this.
No simulator states, geometry or files in the input dataset are modified.
"""
import hashlib
import numpy as np
import torch
from f7vt25v5.libero_scene_metric.grid import GridScene
from f7vt25v5.libero_scene_metric.geometry import primitive_sdf


class GridCache:
    def __init__(self,cell=.005):
        self.cell=cell;self.cpu={};self.device={}

    def asset(self,c,r,size,kind):
        signature=np.concatenate([c.ravel(),r.ravel(),size.ravel(),kind.ravel()])
        signature=np.round(signature,9);signature[signature==0]=0
        key=hashlib.sha256(signature.tobytes()).hexdigest()
        if key in self.cpu:return key
        if len(c)==1:
            self.cpu[key]=dict(kind=torch.tensor(int(kind[0])),size=torch.tensor(size[0],dtype=torch.double))
            return key
        half=size.copy()
        half[kind==2]=size[kind==2,:1]
        half[kind==3]=np.c_[size[kind==3,:1].repeat(2,axis=1),size[kind==3,0]+size[kind==3,1]]
        half[kind==5]=np.c_[size[kind==5,:1].repeat(2,axis=1),size[kind==5,1]]
        if np.any(kind==0):
            self.cpu[key]=dict(primitives={k:torch.as_tensor(v) for k,v in dict(centers=c,rotations=r,sizes=size,kinds=kind).items()})
            return key
        wh=np.einsum('nij,nj->ni',abs(r),half)
        low=np.min(c-wh,axis=0)-self.cell;high=np.max(c+wh,axis=0)+self.cell
        count=np.maximum(2,np.ceil((high-low)/self.cell).astype(int)+1)
        if np.prod(count)>4_000_000:
            self.cpu[key]=dict(primitives={k:torch.as_tensor(v) for k,v in dict(centers=c,rotations=r,sizes=size,kinds=kind).items()})
            return key
        axes=[np.linspace(a,b,k) for a,b,k in zip(low,high,count)]
        points=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        distance=np.full(len(points),np.inf)
        # NumPy direct primitive union, independent of torch's GPU query.
        for cc,rr,ss,kk in zip(c,r,size,kind):
            p=(points-cc)@rr
            if kk==2:d=np.linalg.norm(p,axis=-1)-ss[0]
            elif kk==3:
                p[:,2]-=np.clip(p[:,2],-ss[1],ss[1]);d=np.linalg.norm(p,axis=-1)-ss[0]
            elif kk==5:
                v=np.c_[np.linalg.norm(p[:,:2],axis=-1)-ss[0],abs(p[:,2])-ss[1]]
                d=np.linalg.norm(np.maximum(v,0),axis=-1)+np.minimum(v.max(-1),0)
            else:
                v=abs(p)-ss;d=np.linalg.norm(np.maximum(v,0),axis=-1)+np.minimum(v.max(-1),0)
            distance=np.minimum(distance,d)
        error=float(np.linalg.norm((high-low)/(count-1))*.5+1e-8)
        self.cpu[key]=dict(low=torch.tensor(low),high=torch.tensor(high),error=error,
            values=torch.tensor(distance.reshape(tuple(count)).transpose(2,1,0).copy()))
        return key

    def scene(self,data,device):
        b=len(data);g=max(int(v['group_count']) for v in data);n=max(len(v['balls']) for v in data)
        centers=np.zeros((b,g,3));rotations=np.tile(np.eye(3),(b,g,1,1));ids=np.full((b,g),-1)
        balls=np.zeros((b,n,3));radii=np.zeros((b,n));allowed=np.zeros((b,n,g),bool);assets={};local_keys={}
        for bi,v in enumerate(data):
            nn=len(v['balls']);balls[bi,:nn]=v['balls'];radii[bi,:nn]=v['radii']
            for group in range(int(v['group_count'])):
                selected=v['groups']==group;cs=v['centers'][selected];rs=v['rotations'][selected]
                anchor,frame=cs[0],rs[0]
                local=(cs-anchor)@frame;relative=frame.T@rs
                key=self.asset(local,relative,v['sizes'][selected],v['kinds'][selected])
                ai=local_keys.setdefault(key,len(local_keys));ids[bi,group]=ai;centers[bi,group]=anchor;rotations[bi,group]=frame
                allowed[bi,:nn,group]=v['allowed'][:,selected].any(-1)
                # All geoms in a group must share the actor-specific exemption.
                if not np.all(v['allowed'][:,selected]==allowed[bi,:nn,group,None]):raise ValueError('Mixed actor masks within object')
                dk=(key,str(device))
                if dk not in self.device:
                    def move(x):
                        if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
                        return x.to(device) if torch.is_tensor(x) else x
                    self.device[dk]=move(self.cpu[key])
                assets[ai]=self.device[dk]
        tensor=lambda x:torch.as_tensor(x,device=device)
        return GridScene(*(tensor(x) for x in (centers,rotations,ids,balls,radii,allowed)),assets)

    def metadata(self):
        return dict(unique_assets=len(self.cpu),cell_m=self.cell,
            bytes=sum(v.numel()*v.element_size() for a in self.cpu.values() for v in a.values() if torch.is_tensor(v)))
