"""LIBERO soft scene metrics in measured-motion coordinates."""
import torch
from .manifold import Product,interpolate


def barrier(distance,ell):
    if ell<=0: raise ValueError('ell must be positive (metres)')
    return ((ell-distance).clamp_min(0)/ell).square()


def pullback_energy(delta, distances, ell, beta):
    """Energy in the graph of F = (1 - d/ell)_+^2 / 2, per step and obstacle.

    Interpolate each F quadratically through its left, middle and right values.
    The integral of its squared derivative on a unit interval is exactly
    (right-left)^2 + (4/3)*(left-2*middle+right)^2. The body part uses the
    usual product geodesic. Both terms have the same 7H normalization.
    """
    intervals = delta.shape[1]
    features = 0.5 * barrier(distances, ell)
    left = features[:, :intervals]
    right = features[:, 1:intervals + 1]
    middle = features[:, intervals + 1:]
    extra = ((right - left).square() + (4 / 3) * (left - 2 * middle + right).square()).sum((-2, -1))
    return 0.5 * intervals * (Product.norm2(delta) + beta * extra / Product.divisor(delta)).sum(1)


class SceneMetric:
    def __init__(self,mapping,scene,ell=.02,beta=160.,sweep_samples=3,form='conformal'):
        if ell<=0 or beta<0 or sweep_samples<3: raise ValueError('Invalid metric settings')
        if form not in ('conformal', 'pullback'):
            raise ValueError(f'Unknown scene metric {form!r}')
        self.mapping,self.scene=mapping,scene
        self.ell,self.beta,self.sweep_samples=ell,beta,sweep_samples
        self.space=Product();self.kind='soft';self.form=form

    def select(self,ids):
        return SceneMetric(self.mapping.select(ids),self.scene.select(ids),self.ell,self.beta,self.sweep_samples,self.form)

    def distances(self,x):
        return self.scene.distances(*self.mapping.poses(x,self.sweep_samples))

    def penalty(self,x):
        """J per predicted endpoint BLOCK: sum_{k,j} phi(d_kj), same swept SDF.

        Accept [B,H,13] or [B,Q,H,13]. No beta, mean, detach, or evaluation
        collision threshold hidden here; training chooses lambda separately.
        """
        single=x.ndim==3
        value=barrier(self.distances(x[:,None] if single else x),self.ell).sum((-2,-1))
        return value[:,0] if single else value

    def quadratic(self,x,velocity):
        if self.beta==0:
            return self.space.norm2(velocity)
        if self.form == 'pullback':
            # Pointwise tensor at fixed x. The path optimizer differentiates the
            # graph energy below, requiring only first derivatives of the SDF.
            single = x.ndim == 3
            state = x[:, None] if single else x
            speed = velocity[:, None] if single else velocity
            with torch.enable_grad():
                offset = torch.zeros_like(speed, requires_grad=True)
                features = 0.5 * barrier(self.distances(self.space.exp(state.detach(), offset)), self.ell)
                extra = speed.new_zeros(speed.shape[:2])
                for feature in features.flatten(2).unbind(-1):
                    covector, = torch.autograd.grad(feature.sum(), offset, retain_graph=True)
                    extra = extra + (covector * speed).sum((-2, -1)).square()
            result = self.space.norm2(speed) + self.beta * extra / self.space.divisor(speed)
            return result[:, 0] if single else result
        return (1+self.beta*self.penalty(x))*self.space.norm2(velocity)

    def energy(self,points):
        delta=self.space.log(points[:,:-1],points[:,1:])
        if self.form == 'pullback':
            mid = self.space.exp(points[:, :-1], 0.5 * delta)
            return pullback_energy(delta, self.distances(torch.cat((points, mid), dim=1)), self.ell, self.beta)
        f=torch.tensor([0.,.5,1.],device=points.device,dtype=points.dtype)
        query=self.space.exp(points[:,:-1,None],f[None,None,:,None,None]*delta[:,:,None])
        v=delta[:,:,None].expand(*query.shape[:-1],delta.shape[-1])
        values=self.quadratic(query.flatten(1,2),v.flatten(1,2)).reshape(len(points),-1,3)
        weights=torch.tensor([1.,4.,1.],device=points.device,dtype=points.dtype)/6
        return .5*(points.shape[1]-1)*(values*weights).sum((1,2))

    def straight_skip(self,a0,a1,knots=17,subdivisions=16):
        n=(knots-1)*subdivisions
        minimum=torch.full((len(a0),),float('inf'),device=a0.device,dtype=a0.dtype)
        with torch.no_grad():
            for times in torch.linspace(0,1,n+1,device=a0.device,dtype=a0.dtype).split(17):
                query=interpolate(self.space,a0[:,None],a1[:,None],times[None,:,None,None])
                minimum=torch.minimum(minimum,self.distances(query).flatten(1).amin(-1))
            speed=self.mapping.straight_speed_bound(a0,a1,self.scene.extent)*getattr(self.scene,'distance_lipschitz',1.)
        lower=minimum-speed/(2*n)
        return lower>=self.ell,minimum,lower
