"""Bounded same-geometry cost points; no reduced-accuracy variant is selected."""
import bootstrap
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from batch import Windows
from common import OUT,write_json
from summaries import summary
from f7vt25v5.libero_scene_metric.solver import solve
from f7vt25v5.libero_scene_metric.paths import DiscretePath,warm_start
from f7vt25v5.libero_scene_metric.manifold import Product


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--sdf-cache',required=True);p.add_argument('--geometry-audit',required=True)
    p.add_argument('--moving-mm',type=int,required=True);p.add_argument('--count',type=int,default=32);p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--ell',type=float,default=.02);p.add_argument('--beta',type=float,default=39.785163964294284);args=p.parse_args()
    gate=json.loads(Path(args.geometry_audit).read_text())
    if not gate['tiers'][str(args.moving_mm)]['passed']:raise ValueError('Geometry precision gate failed')
    torch.set_num_threads(1);data=Windows(args.source,sdf_cache=args.sdf_cache,moving_mm=args.moving_mm)
    ids=np.random.default_rng(902).choice(len(data.rows),args.count,replace=False);wall=time.perf_counter();deadline=wall+args.seconds;results={}
    metric,x,y,*_=data.load(ids,'cuda',args.ell,args.beta)
    def trial(name,m,a,b,knots=17,iterations=160,initial=None,check_skip=True,extra_seconds=0.):
        if time.perf_counter()>deadline-10:return None
        torch.cuda.synchronize();start=time.perf_counter()
        pp,vv,info=solve(m,a,b,knots=knots,max_iterations=iterations,subdivisions=4,diagnostics=False,initial_path=initial,check_skip=check_skip)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        row=torch.arange(len(a),device=a.device);winner=info['winner'];status=info['status'][row,winner]
        result=dict(pairs=len(a),knots=knots,iteration_limit=iterations,solver_seconds=elapsed,including_prior_stage_seconds=elapsed+extra_seconds,
            certified_skipped=int(info['skipped'].sum()),optimized_pairs=int((~info['skipped']).sum()),converged=int(info['converged'].sum()),
            iterations=summary(info['iterations'][row,winner].cpu().numpy()),status_counts={i:int((status==i).sum()) for i in range(5)},
            energy=summary(info['selected_energy'].cpu().numpy()),peak_gpu_bytes=torch.cuda.max_memory_allocated())
        results[name]=result;write_json(OUT/(name+'.json'),result);print('COST_POINT',name,result,flush=True)
        return DiscretePath(pp,vv),info
    base=trial('reference_k17_i160',metric,x,y)
    if base is None:raise RuntimeError('No reference point completed')
    trial('fewer_nodes_k9_i160',metric,x,y,knots=9)
    trial('online_k17_i8',metric,x,y,iterations=8)
    trial('online_k17_i32',metric,x,y,iterations=32)
    trial('skip_disabled_k17_i160',metric,x,y,check_skip=False)
    active=torch.where(~base[1]['skipped'])[0]
    if len(active):trial('affected_only_after_screen',metric.select(active),x[active],y[active],check_skip=False)
    coarse=trial('coarse_k9_i32',metric,x,y,knots=9,iterations=32)
    if coarse is not None:
        trial('coarse_to_fine_k17_i32',metric,x,y,iterations=32,initial=warm_start(coarse[0],x,y,17),extra_seconds=results['coarse_k9_i32']['solver_seconds'])
    if time.perf_counter()<deadline-10:
        mm,xx,yy,*_=data.load(ids,'cuda',args.ell,args.beta,noise_sample=1)
        trial('new_noise_from_scratch',mm,xx,yy)
        trial('new_noise_warm_start',mm,xx,yy,initial=warm_start(base[0],xx,yy,17))
    cumulative=0.;noise_records=[]
    for noise in range(8):
        if time.perf_counter()>deadline-10:break
        mm,xx,yy,*_=data.load(ids[:min(8,len(ids))],'cuda',args.ell,args.beta,noise_sample=100+noise)
        result=trial(f'noise_draw_{noise}',mm,xx,yy,iterations=32)
        if result is None:break
        cumulative+=results[f'noise_draw_{noise}']['solver_seconds'];noise_records.append(dict(samples_per_window=noise+1,solver_seconds=cumulative))
    write_json(OUT/'cost_variants.json',dict(args=vars(args),ids=ids,points=results,noise_budget=[v for v in noise_records if v['samples_per_window'] in (2,4,8)],
        wall_seconds=time.perf_counter()-wall,deadline_stopped=time.perf_counter()>deadline-10,
        scope='All variants retain identical geometry. Noise-budget points use K17/32 iterations. These are measured cost points, not accepted training labels or selected hyperparameters. Shared GPU load.'))
if __name__=='__main__':main()
