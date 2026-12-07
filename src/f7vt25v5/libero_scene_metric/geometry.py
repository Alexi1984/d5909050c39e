"""GPU primitive SDF queries for rigid sphere covers.

Meshes use their MuJoCo local AABB (an enclosing OBB in world coordinates).
Moving meshes/boxes are covered by cell-circumscribed balls. This deliberately
conservative simplification is measured against mj_geomDistance, not claimed
exact. Geom-to-object grouping happens BEFORE phi, so tessellation does not
multiply the barrier. No 2 mm evaluation threshold is subtracted here.
Shape containment is conservative for intersection detection; the minimum of
ball/component signed gaps is not a certified lower bound on a convex mesh's
MuJoCo penetration depth. The audit reports that signed bias separately.

The custom first derivative retains only nearest-feature witnesses, avoiding
a huge B*Q*H*sweep*sphere*obstacle autograd graph. Ties use the first feature.
"""
import torch


def primitive_sdf(p, size, kind):
    """p [...,3], broadcast size/kind; return distance and local unit gradient."""
    q=p.abs()-size
    outside=q.clamp_min(0)
    norm=outside.norm(dim=-1).clamp_min(1e-30)
    largest,axis=q.max(-1)
    inside_grad=torch.nn.functional.one_hot(axis,3).to(p.dtype)*p.sign()
    box=norm+largest.clamp_max(0)
    normal=torch.where((largest>0)[...,None],outside/norm[...,None]*p.sign(),inside_grad)
    sphere_norm=p.norm(dim=-1).clamp_min(1e-30)
    sphere=sphere_norm-size[...,0]
    # MuJoCo capsule/cylinder axis is local z; size=(radius, half-length,...).
    cp=p.clone(); cp[...,2]=p[...,2]-p[...,2].clamp(-size[...,1],size[...,1])
    cn=cp.norm(dim=-1).clamp_min(1e-30)
    capsule=cn-size[...,0]
    radial=p[...,:2].norm(dim=-1).clamp_min(1e-30)
    cq=torch.stack((radial-size[...,0],p[...,2].abs()-size[...,1]),-1)
    co=cq.clamp_min(0); con=co.norm(dim=-1).clamp_min(1e-30)
    cm,ca=cq.max(-1)
    cg=torch.where((cm>0)[...,None],co/con[...,None],torch.nn.functional.one_hot(ca,2).to(p.dtype))
    cylinder=con+cm.clamp_max(0)
    cyl_grad=torch.cat((cg[...,:1]*p[...,:2]/radial[...,None],cg[...,1:2]*p[...,2:3].sign()),-1)
    result,grad=box,normal
    for code,d,n in ((0,p[...,2],torch.tensor([0.,0.,1.],device=p.device,dtype=p.dtype).expand_as(p)),
                     (2,sphere,p/sphere_norm[...,None]),(3,capsule,cp/cn[...,None]),(5,cylinder,cyl_grad)):
        result=torch.where(kind==code,d,result)
        grad=torch.where((kind==code)[...,None],n,grad)
    return result,grad


class _BallDistances(torch.autograd.Function):
    @staticmethod
    def forward(ctx,points,centers,rotations,sizes,kinds,radii,allowed):
        b,q,h,u,s,_=points.shape; j=centers.shape[1]
        values=[]; normals=[]; witnesses=[]
        # Four obstacle geoms per tile: bounded temporary memory, fewer GPU
        # launches. Only nearest witnesses survive into the backward pass.
        for k in range(0,j,4):
            end=min(k+4,j);m=end-k
            delta=points[...,None,:]-centers[:,None,None,None,None,k:end,:]
            r=rotations[:,k:end]
            local=torch.einsum('bqhusjd,bjdc->bqhusjc',delta,r)
            d,n=primitive_sdf(local,sizes[:,None,None,None,None,k:end,:],kinds[:,None,None,None,None,k:end])
            d=d-radii[:,None,None,None,:,None]
            d=torch.where(allowed[:,None,None,None,:,k:end],d,torch.full_like(d,float('inf')))
            d=d.flatten(3,4); minimum,idx=d.min(3)
            normal=n.flatten(3,4).gather(3,idx[:,:,:,None,:,None].expand(b,q,h,1,m,3)).squeeze(3)
            normal=torch.einsum('bqhjc,bjdc->bqhjd',normal,r)
            normal=torch.where(torch.isfinite(minimum)[...,None],normal,torch.zeros_like(normal))
            values.append(minimum);normals.append(normal);witnesses.append(idx)
        normal=torch.cat(normals,-2);idx=torch.cat(witnesses,-1)
        ctx.save_for_backward(normal,idx);ctx.shape=points.shape
        return torch.cat(values,-1)

    @staticmethod
    def backward(ctx,grad):
        normal,idx=ctx.saved_tensors
        b,q,h,u,s,_=ctx.shape
        out=normal.new_zeros(b,q,h,u*s,3)
        out.scatter_add_(3,idx[...,None].expand(*idx.shape,3),grad[...,None]*normal)
        return out.reshape(ctx.shape),None,None,None,None,None,None


class SphereScene:
    def __init__(self,centers,rotations,sizes,kinds,balls,radii,allowed,groups,group_count):
        self.centers,self.rotations,self.sizes,self.kinds=centers,rotations,sizes,kinds
        self.balls,self.radii,self.allowed,self.groups=balls,radii,allowed,groups
        self.group_count=int(group_count)
        self.extent=(balls.norm(dim=-1)+radii).amax(-1)

    def select(self,ids):
        return SphereScene(*(getattr(self,k)[ids] for k in ('centers','rotations','sizes','kinds','balls','radii','allowed','groups')),self.group_count)

    def distances(self,position,rotation):
        # position[B,Q,H,U,3], rotations[B,Q,H,U,3,3]; frozen aperture at t.
        points=position[...,None,:]+torch.einsum('bqhuij,bsj->bqhusi',rotation,self.balls)
        raw=_BallDistances.apply(points,self.centers,self.rotations,self.sizes,self.kinds,self.radii,self.allowed)
        result=[]
        for group in range(self.group_count):
            result.append(torch.where(self.groups[:,None,None,:]==group,raw,torch.full_like(raw,float('inf'))).amin(-1))
        return torch.stack(result,-1)
