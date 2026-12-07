"""100-pair independent comparison to the unchanged CPU toy implementation."""
import bootstrap
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from f7vt25v5.toy_scene_metric.metric import SceneMetric as Reference
from f7vt25v5.toy_scene_metric.solver import solve as reference_solve
from f7vt25v5.libero_scene_metric.metric import SceneMetric
from f7vt25v5.libero_scene_metric.manifold import Euclidean
from f7vt25v5.libero_scene_metric.solver import solve


class Adapter(Reference):
    def __init__(self,positions,circles,present,**kw):
        device=positions.device
        super().__init__(positions.cpu(),circles.cpu(),present.cpu(),**kw)
        self.positions=self.positions.to(device);self.circles=self.circles.to(device);self.present=self.present.to(device)
        self.space=Euclidean()
    def select(self,ids,**kw):
        params=dict(action_scale=self.action_scale,robot_radius=self.robot_radius,ell=self.ell,beta=self.beta)
        params.update(kw)
        return Adapter(self.positions[ids],self.circles[ids],self.present[ids],**params)
    def penalty(self,x):return ((self.ell-self.distances(x)).clamp_min(0)/self.ell).square().sum((-2,-1))
    energy=SceneMetric.energy


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--iterations',type=int,default=160);args=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(81)
    b,h=100,8
    a0=torch.randn(b,h,2,dtype=torch.double)*.35;a1=torch.randn(b,h,2,dtype=torch.double)*.35
    pos=torch.zeros(b,2,dtype=torch.double)
    circles=torch.cat((torch.randn(b,2,2,dtype=torch.double)*.055,torch.ones(b,2,1,dtype=torch.double)*.015),-1)
    present=torch.ones(b,2,dtype=torch.bool)
    ref=Reference(pos,circles,present,beta=4.)
    started=time.perf_counter();rp,rv,ri=reference_solve(ref,a0,a1,knots=9,max_iterations=args.iterations)
    cpu_seconds=time.perf_counter()-started
    dev=args.device;adapter=Adapter(pos.to(dev),circles.to(dev),present.to(dev),beta=4.)
    if dev=='cuda':torch.cuda.synchronize()
    started=time.perf_counter();ap,av,ai=solve(adapter,a0.to(dev),a1.to(dev),knots=9,max_iterations=args.iterations,starts=3,diagnostics=False,check_skip=False)
    if dev=='cuda':torch.cuda.synchronize()
    seconds=time.perf_counter()-started
    error=np.abs(ai['selected_energy'].cpu().numpy()-ri['selected_energy'])
    result=dict(pairs=b,horizon=h,knots=9,iterations=args.iterations,device=dev,cpu_seconds=cpu_seconds,
        new_seconds=seconds,energy_absolute_max=float(error.max()),energy_relative_p95=float(np.quantile(error/np.maximum(abs(ri['selected_energy']),1e-12),.95)),
        node_difference_max=float(np.abs(ap.cpu().numpy()-rp).max()),velocity_difference_max=float(np.abs(av.cpu().numpy()-rv).max()),
        winner_disagreements=int(np.sum(ai['winner'].cpu().numpy()!=ri['winner'])),
        endpoints_exact=bool(torch.equal(ap[:,0],a0.to(dev)) and torch.equal(ap[:,-1],a1.to(dev))))
    result['passed']=result['endpoints_exact'] and result['energy_relative_p95']<1e-5 and result['energy_absolute_max']<1e-5
    with (Path(os.environ['AG_RUN_DIR'])/'outputs/toy.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)
    if not result['passed']:raise AssertionError('Independent toy comparison failed; inspect raw errors')
if __name__=='__main__':main()
