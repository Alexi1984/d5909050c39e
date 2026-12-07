"""Independent batched Riemannian L-BFGS with Armijo and fixed endpoints.

Same discrete objective, line search constants and stopping rule as the toy.
Each sample has its own history/step/status. Product rotations retract by Exp;
histories are parallel transported. A status is never inferred from exit code.
"""
import time
import torch
from .manifold import Euclidean, Product, interpolate, pack
from .paths import DiscretePath, reparameterize


def optimize(metric, initial, max_iterations=160, gradient_tolerance=1e-4,
             relative_tolerance=1e-7, **unused):
    space = metric.space
    points = initial.detach().clone()
    divisor = space.divisor(points)
    first,last = points[:,:1].clone(),points[:,-1:].clone()
    shape = space.log(points[:,1:-1],points[:,1:-1]).shape
    def assemble(middle): return torch.cat((first,middle,last),1)
    def value_grad(p):
        v = torch.zeros(shape,device=p.device,dtype=p.dtype,requires_grad=True)
        e = metric.energy(assemble(space.exp(p[:,1:-1],v)))*divisor
        g = torch.autograd.grad(e.sum(),v)[0]
        return e.detach(),g.detach().flatten(1)
    energy,gradient = value_grad(points)
    b = len(points); device=points.device
    finite = torch.isfinite(energy)&torch.isfinite(gradient).all(-1)
    active = finite.clone()
    status = torch.where(finite,torch.full((b,),3,device=device,dtype=torch.long),torch.full((b,),4,device=device,dtype=torch.long))
    iterations = torch.zeros(b,device=device,dtype=torch.long)
    small_steps = iterations.clone()
    history=[]
    for iteration in range(max_iterations):
        done=gradient.abs().amax(-1)<=gradient_tolerance
        status[active&done]=0; active &= ~done
        if not active.any(): break
        q=gradient.clone(); alphas=[]
        for s,y,rho in reversed(history):
            a=rho*(s*q).sum(-1); q=q-a[:,None]*y; alphas.append(a)
        if history:
            s,y,_=history[-1]
            gamma=((s*y).sum(-1)/y.square().sum(-1).clamp_min(1e-24)).clamp(1e-5,100)
        else: gamma=torch.full_like(energy,1/(2*(points.shape[1]-1)))
        direction=gamma[:,None]*q
        for (s,y,rho),a in zip(history,reversed(alphas)):
            direction=direction+s*(a-rho*(y*direction).sum(-1))[:,None]
        direction=-direction
        wrong=((direction*gradient).sum(-1)>=0)|~torch.isfinite(direction).all(-1)
        direction[wrong]=-gradient[wrong]/(2*(points.shape[1]-1))
        direction *= (2/direction.norm(dim=-1).clamp_min(2))[:,None]
        direction[~active]=0
        descent=(direction*gradient).sum(-1)
        scale=torch.ones_like(energy); accepted=~active; next_points=points.clone()
        for _ in range(22):
            pending=torch.where(~accepted)[0]
            step=scale[pending,None]*direction[pending]
            middle=space.exp(points[pending,1:-1],step.reshape(len(pending),*shape[1:]))
            trial=torch.cat((first[pending],middle,last[pending]),1)
            with torch.no_grad():
                e=metric.select(pending).energy(trial)*divisor
            good=torch.isfinite(e)&(e<=energy[pending]+1e-4*scale[pending]*descent[pending])
            take=pending[good]; next_points[take]=trial[good]; accepted[take]=True
            if accepted.all(): break
            scale[~accepted]*=.5
        failed=active&~accepted; status[failed]=2; active &= ~failed
        iterations[active]=iteration+1
        next_energy,next_gradient=value_grad(next_points)
        step=space.log(points[:,1:-1],next_points[:,1:-1])
        def transport(flat): return space.transport(flat.reshape(shape),step).flatten(1)
        displacement=transport(step.flatten(1))
        change=next_gradient-transport(gradient)
        history=[(transport(s),transport(y),rho) for s,y,rho in history]
        sy=(displacement*change).sum(-1)
        usable=sy>1e-12*displacement.norm(dim=-1)*change.norm(dim=-1)
        rho=torch.where(usable,1/sy.clamp_min(1e-30),torch.zeros_like(sy))
        history.append((displacement,change,rho)); history=history[-8:]
        small=((energy-next_energy).abs()<=relative_tolerance*energy.abs().clamp_min(1))&(displacement.abs().amax(-1)<=relative_tolerance)
        small_steps=torch.where(active&small,small_steps+1,torch.zeros_like(small_steps))
        stable=active&(small_steps>=3); status[stable]=1; active &= ~stable
        points,energy,gradient=next_points.detach(),next_energy,next_gradient
    status[active&(gradient.abs().amax(-1)<=gradient_tolerance)]=0
    return points,dict(energy=energy/divisor,gradient_inf=gradient.abs().amax(-1),iterations=iterations,status=status)


def initial_guesses(metric,a0,a1,knots,starts=2,warm=None):
    space=metric.space
    t=torch.linspace(0,1,knots,device=a0.device,dtype=a0.dtype)
    straight=interpolate(space,a0[:,None],a1[:,None],t[None,:,None,None])
    straight[:,0],straight[:,-1]=a0,a1
    if warm is not None:
        if starts!=2 or warm.shape!=straight.shape:raise ValueError('Warm path must match [B,K,H,D] and two starts')
        warm=warm.detach().clone();warm[:,0],warm[:,-1]=a0,a1
        return torch.stack((straight,warm),1)
    v=torch.zeros_like(space.log(straight,straight),requires_grad=True)
    distances=metric.distances(space.exp(straight,v))
    cost=((metric.ell-distances).clamp_min(0)/metric.ell).square().sum()
    gradient=torch.autograd.grad(cost,v)[0]
    direction=-gradient/gradient.flatten(2).norm(dim=-1).clamp_min(1e-12)[...,None,None]
    bent=space.exp(straight,2*torch.sin(torch.pi*t)[None,:,None,None]*direction)
    bent[:,0],bent[:,-1]=a0,a1
    if starts==2: return torch.stack((straight,bent.detach()),1)
    if starts!=3: raise ValueError('Two starts (line/bent), or three for toy parity')
    zero=torch.zeros_like(a0)
    if isinstance(space,Product):
        zero=pack(zero[...,:3],torch.eye(3,device=a0.device,dtype=a0.dtype).expand(*a0.shape[:-1],3,3),zero[...,:1])
    via0=interpolate(space,a0[:,None],zero[:,None],(2*t).clamp_max(1)[None,:,None,None])
    via1=interpolate(space,zero[:,None],a1[:,None],(2*t-1).clamp_min(0)[None,:,None,None])
    zero_path=torch.where((t<=.5)[None,:,None,None],via0,via1)
    return torch.stack((straight,zero_path,bent.detach()),1)


def solve(metric,a0,a1,knots=17,max_iterations=160,gradient_tolerance=1e-4,
          relative_tolerance=1e-7,subdivisions=16,starts=2,diagnostics=True,check_skip=True,initial_path=None):
    """Toy-style (points, velocities, info), tensors kept on their input device.

    `metric.space` controls SO(3) vs the Euclidean toy adapter. A caller can
    stream arbitrary batch sizes; no solver state or RNG crosses batches.
    Returned velocity is d gamma/ds of the final Hermite curve when sampled.
    """
    started=time.perf_counter(); b=len(a0); device=a0.device; space=metric.space
    t=torch.linspace(0,1,knots,device=device,dtype=a0.dtype)
    line=interpolate(space,a0[:,None],a1[:,None],t[None,:,None,None])
    line[:,0],line[:,-1]=a0,a1
    if metric.beta==0:
        skip=torch.ones(b,dtype=torch.bool,device=device)
    elif check_skip:
        skip,_,_=metric.straight_skip(a0,a1,knots=knots,subdivisions=subdivisions)
    else: skip=torch.zeros(b,dtype=torch.bool,device=device)
    points=line.clone()
    info={k:torch.zeros((b,starts),device=device,dtype=(torch.long if k in ('iterations','status') else a0.dtype)) for k in ('optimized_energy','iterations','status','gradient_inf','initial_energy')}
    info['winner']=torch.zeros(b,device=device,dtype=torch.long)
    with torch.no_grad():
        e=metric.energy(line)
        info['optimized_energy'][:]=e[:,None]; info['initial_energy'][:]=e[:,None]
    ids=torch.where(~skip)[0]
    if len(ids):
        chosen_metric=metric.select(ids)
        initials=initial_guesses(chosen_metric,a0[ids],a1[ids],knots,starts,None if initial_path is None else initial_path[ids])
        repeated=chosen_metric.select(torch.arange(len(ids),device=device).repeat_interleave(starts))
        guesses=initials.flatten(0,1)
        with torch.no_grad(): info['initial_energy'][ids]=repeated.energy(guesses).reshape(len(ids),starts)
        result,details=optimize(repeated,guesses,max_iterations,gradient_tolerance,relative_tolerance)
        energy=details['energy'].reshape(len(ids),starts)
        winner=torch.nan_to_num(energy,nan=float('inf')).argmin(-1)
        selected=torch.arange(len(ids),device=device)*starts+winner
        points[ids]=result[selected]; info['winner'][ids]=winner
        for key in ('iterations','status','gradient_inf'): info[key][ids]=details[key].reshape(len(ids),starts)
        info['optimized_energy'][ids]=energy
    points,velocities,lengths=reparameterize(points,space)
    # Preserve the exact RFMP line, even for zero-length/duplicate arc knots.
    points[skip]=line[skip]
    velocities[skip]=space.log(a0[skip],a1[skip])[:,None].expand(-1,knots,-1,-1)
    rows=torch.arange(b,device=device)
    status=info['status'][rows,info['winner']]
    info.update(skipped=skip,converged=(status==0)|(status==1),g_length=lengths,
                selected_energy=info['optimized_energy'][rows,info['winner']],
                max_deviation=space.norm2(space.log(line,points)).sqrt().amax(-1))
    if diagnostics:
        with torch.no_grad():
            dense,_=DiscretePath(points,velocities,space).grid(subdivisions)
            info['minimum_gap']=metric.distances(dense).flatten(1).amin(-1)
            info['reparameterized_energy']=metric.energy(points)
    info['seconds_per_path']=torch.full((b,),(time.perf_counter()-started)/max(1,b),device=device,dtype=a0.dtype)
    return points,velocities,info


def solve_many(metric,a0,a1,batch_size=64,**kwargs):
    """Accept thousands of contexts with bounded workspace memory.

    This streams vectorized independent solves, not a coupled objective. Each
    chunk has the same endpoint/noise identity and per-pair stopping rules.
    """
    if batch_size<1 or len(a0)==0:raise ValueError('Nonempty input and positive batch size required')
    points=[];velocities=[];details=[]
    for begin in range(0,len(a0),batch_size):
        ids=torch.arange(begin,min(len(a0),begin+batch_size),device=a0.device)
        options=dict(kwargs)
        if options.get('initial_path') is not None:options['initial_path']=options['initial_path'][ids]
        p,v,info=solve(metric.select(ids),a0[ids],a1[ids],**options)
        points.append(p);velocities.append(v);details.append(info)
    return torch.cat(points),torch.cat(velocities),{k:torch.cat([d[k] for d in details]) for k in details[0]}
