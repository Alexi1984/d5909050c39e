"""Samples of actual MuJoCo collision surfaces, never their mesh AABBs.

Mesh collision uses the convex hull of compiled mesh vertices. The surface
samples carry a 1 mm radius; they are an audited approximation, NOT a certified
cover. Spheres are exact; capsules use axial balls. Aperture remains frozen.
"""
import functools
import numpy as np
from scipy.spatial import ConvexHull


def mesh_vertices(model, gid):
    mid=int(model.geom_dataid[gid]);a=int(model.mesh_vertadr[mid]);n=int(model.mesh_vertnum[mid])
    return np.asarray(model.mesh_vert[a:a+n],dtype=np.float64).copy()


def triangles_sample(triangles,cell):
    output=[]
    for a,b,c in triangles:
        n=max(1,int(np.ceil(max(np.linalg.norm(a-b),np.linalg.norm(b-c),np.linalg.norm(c-a))/cell)))
        i,j=np.meshgrid(np.arange(n+1),np.arange(n+1),indexing='ij');mask=i+j<=n
        output.append(a+(i[mask,None]*(b-a)+j[mask,None]*(c-a))/n)
    return np.unique(np.round(np.concatenate(output),9),axis=0)


@functools.lru_cache(maxsize=4096)
def samples(kind,size_tuple,vertex_bytes,cell):
    size=np.asarray(size_tuple);radius=.001
    if kind==2:return np.zeros((1,3)),np.asarray([size[0]])
    if kind==3:
        n=max(1,int(np.ceil(2*size[1]/cell)))
        p=np.zeros((n+1,3));p[:,2]=np.linspace(-size[1],size[1],n+1)
        # No claim of a continuous capsule cover; error is measured per tier.
        return p,np.full(n+1,size[0]+radius)
    if kind==6:
        faces=[]
        for axis in range(3):
            other=[j for j in range(3) if j!=axis]
            grids=[np.linspace(-size[j],size[j],max(2,int(np.ceil(2*size[j]/cell))+1)) for j in other]
            uv=np.stack(np.meshgrid(*grids,indexing='ij'),-1).reshape(-1,2)
            for sign in (-1,1):
                face=np.zeros((len(uv),3));face[:,other]=uv;face[:,axis]=sign*size[axis];faces.append(face)
        p=np.unique(np.concatenate(faces),axis=0)
    elif kind==5:
        n=max(8,int(np.ceil(2*np.pi*size[0]/cell)));angle=np.arange(n)*2*np.pi/n
        z=np.linspace(-size[1],size[1],max(2,int(np.ceil(2*size[1]/cell))+1))
        p=np.array([[size[0]*np.cos(a),size[0]*np.sin(a),v] for a in angle for v in z])
        disks=[]
        for r in np.linspace(0,size[0],max(2,int(np.ceil(size[0]/cell))+1)):
            for zz in (-size[1],size[1]):disks.append(np.c_[r*np.cos(angle),r*np.sin(angle),np.full(n,zz)])
        p=np.unique(np.concatenate([p,*disks]),axis=0)
    elif kind==7:
        v=np.frombuffer(vertex_bytes,dtype=np.float64).reshape(-1,3)
        hull=ConvexHull(v);p=triangles_sample(v[hull.simplices],cell)
    else:raise ValueError(f'Unsupported moving collision shape {kind}; no AABB fallback')
    return p,np.full(len(p),radius)


def export_true(geometry):
    model,data=geometry.model,geometry.data
    obs=sorted({int(g) for _,_,gg in geometry.pairs for g in gg})
    moving=sorted({int(g) for _,gg,_ in geometry.pairs for g in gg})
    groups=sorted({name for name,_,_ in geometry.pairs})
    fields={};vertices=[];offset=[0]
    for gid in obs:
        kind=int(model.geom_type[gid])
        if kind not in (0,2,3,5,6,7):raise ValueError(f'Unsupported obstacle shape {kind}')
        v=mesh_vertices(model,gid) if kind==7 else np.empty((0,3))
        vertices.append(v);offset.append(offset[-1]+len(v))
    fields.update(centers=data.geom_xpos[obs].copy(),rotations=data.geom_xmat[obs].reshape(-1,3,3).copy(),
        sizes=model.geom_size[obs].copy(),kinds=np.asarray(model.geom_type[obs]),
        mesh_vertices=np.concatenate(vertices),mesh_offsets=np.asarray(offset),
        groups=np.asarray([next(groups.index(name) for name,_,gg in geometry.pairs if gid in gg) for gid in obs]),
        group_count=np.asarray(len(groups)),held_count=np.asarray(len(geometry.held)),obstacle_geom=np.asarray(obs),
        geometry_version=np.asarray('collision-hull-surface-v2'))
    for mm in (25,12,8):
        points=[];radii=[];owners=[]
        for gid in moving:
            kind=int(model.geom_type[gid]);v=mesh_vertices(model,gid) if kind==7 else np.empty((0,3))
            p,r=samples(kind,tuple(model.geom_size[gid]),v.tobytes(),mm/1000)
            world=p@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid]
            points.append((world-geometry.p0)@geometry.r0);radii.append(r);owners.extend([gid]*len(p))
        owners=np.asarray(owners);allowed=np.zeros((len(owners),len(obs)),bool)
        for _,ms,os in geometry.pairs:allowed|=np.isin(owners,ms)[:,None]&np.isin(obs,os)[None]
        fields.update({f'balls_{mm}':np.concatenate(points),f'radii_{mm}':np.concatenate(radii),
            f'allowed_{mm}':allowed,f'sphere_geom_{mm}':owners})
    # Coarsest tier is provisional; only the measured precision gate may select it.
    for k in ('balls','radii','allowed','sphere_geom'):fields[k]=fields[k+'_25']
    return fields
