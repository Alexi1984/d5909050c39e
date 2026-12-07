"""Shared object-local primitive-union SDF grids and batched torch queries.

Grid values use the SAME primitive simplification as SphereScene. Trilinear
interpolation subtracts half a voxel diagonal, a 1-Lipschitz error bound. Outside
its domain max(distance-to-domain-box, clamped-value - distance-to-clamp - bound)
is a continuous conservative extension. It never returns a constant padding
value outside the grid. Single primitives (notably the table) remain analytic.
"""
import torch
from .geometry import primitive_sdf


def asset_distance(asset,local):
    """A cached actual hull grid, analytic primitive, or rigid union."""
    if 'pieces' in asset:
        value=local.new_full(local.shape[:-1],float('inf'))
        for piece in asset['pieces']:
            value=torch.minimum(value,asset_distance(piece['asset'],(local-piece['center'])@piece['rotation']))
        return value
    if 'primitives' in asset:
        parts=asset['primitives'];value=local.new_full(local.shape[:-1],float('inf'))
        for c0,r0,size,kind in zip(parts['centers'],parts['rotations'],parts['sizes'],parts['kinds']):
            d,_=primitive_sdf((local-c0)@r0,size,kind);value=torch.minimum(value,d)
        return value
    if 'kind' in asset:return primitive_sdf(local,asset['size'],asset['kind'])[0]
    lo,hi=asset['low'],asset['high'];clamp=local.maximum(lo).minimum(hi);offset=(local-clamp).norm(dim=-1)
    normalized=2*(clamp-lo)/(hi-lo)-1
    grid=asset['values'][None,None].expand(len(local),-1,-1,-1,-1)
    value=torch.nn.functional.grid_sample(grid,normalized.reshape(len(local),1,1,-1,3),
        mode='bilinear',padding_mode='border',align_corners=True).reshape(local.shape[:-1])
    lower=offset
    if 'shape_low' in asset:
        lower=(torch.maximum(asset['shape_low']-local,local-asset['shape_high']).clamp_min(0)).norm(dim=-1)
    bound=torch.where(offset>0,lower,torch.full_like(offset,-torch.inf))
    return torch.maximum(bound,value-offset-asset['error'])


class _GridDistances(torch.autograd.Function):
    """Retain one distance witness per step/object, not the surface graph.

    Exact first derivative of the selected sampled SDF feature. Geometry is
    frozen scene context; higher derivatives are intentionally unsupported.
    """
    @staticmethod
    def forward(ctx,position,rotation,scene):
        b,q,h,u,_=position.shape;n=scene.balls.shape[1];g=scene.group_count
        points=position[...,None,:]+torch.einsum('bqhuij,bsj->bqhusi',rotation,scene.balls)
        out=points.new_full((b,q,h,g),float('inf'))
        normal=points.new_zeros((b,q,h,g,3));witness=torch.zeros((b,q,h,g),device=points.device,dtype=torch.long)
        derivative=ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        for key,asset in scene.assets.items():
            bi,gi=torch.where(scene.asset_ids==key)
            if not len(bi):continue
            r=scene.rotations[bi,gi]
            local=torch.einsum('nqhusd,ndc->nqhusc',points[bi]-scene.centers[bi,gi][:,None,None,None,None],r)
            value=asset_distance(asset,local)-scene.radii[bi,None,None,None,:]
            value=torch.where(scene.allowed[bi,:,gi][:,None,None,None,:],value,torch.full_like(value,float('inf')))
            minimum,idx=value.flatten(-2).min(-1);out[bi,:,:,gi]=minimum;witness[bi,:,:,gi]=idx
            if derivative:
                closest=local.flatten(3,4).gather(3,idx[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
                with torch.enable_grad():
                    closest=closest.detach().requires_grad_(True)
                    unit=torch.autograd.grad(asset_distance(asset,closest).sum(),closest)[0]
                world=torch.einsum('nqhc,ndc->nqhd',unit,r)
                normal[bi,:,:,gi]=torch.where(torch.isfinite(minimum)[...,None],world,torch.zeros_like(world))
        ctx.save_for_backward(normal,witness,scene.balls);ctx.shape=position.shape
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,grad):
        normal,witness,balls=ctx.saved_tensors;b,q,h,u,_=ctx.shape;n=balls.shape[1]
        selected_u=witness//n;weighted=normal*grad[...,None]
        dp=grad.new_zeros((b,q,h,u,3));dp.scatter_add_(3,selected_u[...,None].expand(-1,-1,-1,-1,3),weighted)
        local=balls[torch.arange(b,device=balls.device)[:,None,None,None],witness%n]
        outer=(weighted[..., :,None]*local[...,None,:]).flatten(-2)
        dr=grad.new_zeros((b,q,h,u,9));dr.scatter_add_(3,selected_u[...,None].expand(-1,-1,-1,-1,9),outer)
        return dp,dr.reshape(b,q,h,u,3,3),None


class GridScene:
    # Trilinear interpolation can have norm(grad)>1 even when its samples
    # come from a 1-Lipschitz SDF; the exterior extension adds at most one.
    distance_lipschitz = 3**.5 + 1
    def __init__(self,centers,rotations,asset_ids,balls,radii,allowed,assets):
        self.centers,self.rotations,self.asset_ids=centers,rotations,asset_ids
        self.balls,self.radii,self.allowed,self.assets=balls,radii,allowed,assets
        self.group_count=centers.shape[1]
        self.extent=(balls.norm(dim=-1)+radii).amax(-1)

    def select(self,ids):
        return GridScene(*(getattr(self,k)[ids] for k in ('centers','rotations','asset_ids','balls','radii','allowed')),self.assets)

    def distances(self,position,rotation):
        return _GridDistances.apply(position,rotation,self)

    def distances_autograd(self,position,rotation):
        """Small-batch independent reference for witness-gradient tests."""
        b,q,h,u,_=position.shape;n=self.balls.shape[1]
        points=position[...,None,:]+torch.einsum('bqhuij,bsj->bqhusi',rotation,self.balls)
        out=points.new_full((b,self.group_count,q,h),float('inf'))
        for key,asset in self.assets.items():
            bi,gi=torch.where(self.asset_ids==key)
            if not len(bi):continue
            c=self.centers[bi,gi];r=self.rotations[bi,gi]
            local=torch.einsum('nqhusd,ndc->nqhusc',points[bi]-c[:,None,None,None,None],r)
            value=asset_distance(asset,local)
            value=value-self.radii[bi,None,None,None,:]
            value=torch.where(self.allowed[bi,:,gi][:,None,None,None,:],value,torch.full_like(value,float('inf')))
            out[bi,gi]=value.flatten(-2).amin(-1)
        return out.permute(0,2,3,1)
