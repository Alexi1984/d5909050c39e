"""Bounded GPU smoke, measured costs, label/cache data and exact-audit queries.

No training or all-window precomputation. A deadline stops BEFORE scheduling
another batch; caller must include warmup/toy time in the one-hour allowance.
"""
import bootstrap
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from batch import Windows
from f7vt25v5.libero_scene_metric.manifold import Product,interpolate,from_eef10
from f7vt25v5.libero_scene_metric.paths import DiscretePath,NetworkPath
from f7vt25v5.libero_scene_metric.solver import solve
from common import OUT,save_npz,write_json
from summaries import summary as stats


def sync(device):
    if device=='cuda':torch.cuda.synchronize()


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--count',type=int,default=5000);p.add_argument('--batch',type=int,default=32);p.add_argument('--iterations',type=int,default=160)
    p.add_argument('--knots',type=int,default=17);p.add_argument('--ell',type=float,default=.02);p.add_argument('--beta',type=float,default=160.)
    p.add_argument('--sdf-cache');p.add_argument('--moving-mm',type=int,default=25);p.add_argument('--geometry-audit')
    p.add_argument('--batching',choices=('task','random'))
    p.add_argument('--seconds',type=float,default=3300.);p.add_argument('--online',action='store_true');args=p.parse_args()
    torch.set_num_threads(1);source=Windows(args.source,sdf_cache=args.sdf_cache,moving_mm=args.moving_mm);dev=args.device;wall=time.perf_counter();deadline=wall+args.seconds
    if source.sampling.get('geometry_version')=='collision-hull-surface-v2':
        if not args.geometry_audit:raise ValueError('Run the independent geometry precision gate before cost measurement')
        gate=json.loads(Path(args.geometry_audit).read_text())
        if not gate['tiers'][str(args.moving_mm)]['passed']:raise ValueError('Selected moving geometry did not pass precision gate')
    n=min(args.count,len(source.rows));allrows=[];times=[];load_seconds=0.;first=True
    order=np.random.default_rng(7301).choice(len(source.rows),n,replace=False)
    batching=args.batching or ('random' if args.online else 'task')
    if batching=='task':
        order=np.asarray(sorted(order,key=lambda i:(source.rows[int(i)]['suite'],source.rows[int(i)]['task'],bool(source.rows[int(i)]['held']))))
    for begin in range(0,n,args.batch):
        if time.perf_counter()>=deadline-5:break
        ids=order[begin:min(n,begin+args.batch)];start=time.perf_counter()
        metric,z0,z1,clean,start_state,target,raw=source.load(ids,dev,args.ell,args.beta,noise_sample=1+begin//args.batch if args.online else 0);sync(dev);batch_load=time.perf_counter()-start;load_seconds+=batch_load
        if first:
            print('WARMUP_START',len(ids),source.grids.metadata(),flush=True)
            # Warmup separately, identical geometry, two iterations.
            start=time.perf_counter();solve(metric.select(torch.arange(min(2,len(ids)),device=z0.device)),z0[:2],z1[:2],knots=args.knots,max_iterations=2,diagnostics=False,subdivisions=2)
            sync(dev);warmup=time.perf_counter()-start;first=False
            print('WARMUP_DONE',warmup,flush=True)
        sync(dev);start=time.perf_counter()
        points,velocity,info=solve(metric,z0,z1,knots=args.knots,max_iterations=args.iterations,diagnostics=False,subdivisions=4)
        sync(dev);elapsed=time.perf_counter()-start;times.append(elapsed/len(ids))
        path=DiscretePath(points,velocity);net=NetworkPath(path,start_state,target,info['skipped'])
        with torch.no_grad():
            # Sample all 17 nodes and mid-intervals on the FINAL Hermite path.
            dense,dv=path.grid(subdivisions=2)
            gaps=metric.distances(dense).flatten(1).amin(-1)
            s=torch.linspace(0,1,17,device=z0.device,dtype=torch.double)
            line=interpolate(Product(),z0[:,None],z1[:,None],s[None,:,None,None])
            dl=metric.distances(line).flatten(2).amin(-1)
            dc=metric.distances(clean[:,None]).flatten(1).amin(-1)
            rows=torch.arange(len(ids),device=z0.device)
            # Same s values for network-space labels and straight RFMP labels.
            idx=rows.repeat_interleave(5);ss=torch.tensor([.1,.3,.5,.7,.9],device=z0.device,dtype=torch.float64).repeat(len(ids))
            _,vv=net.sample_state(idx,ss)
            baseline=Product.log(from_eef10(torch.cat((start_state[0],
                __import__('f7vt25v5.libero_scene_metric.manifold',fromlist=['so3']).so3.matrix_to_rot6d(start_state[1]).float(),start_state[2]),-1)),from_eef10(target))
            diff=Product.norm2(vv-baseline[idx]).sqrt().reshape(len(ids),5)
            command_diff=Product.log(z1,from_eef10(target))
            physical=metric.mapping.increments(z1[:,None])[:,0]
            winner=info['winner'];selected_status=info['status'][rows,winner];it=info['iterations'][rows,winner]
            for k,i in enumerate(ids):
                allrows.append(dict(id=int(i),suite=source.rows[int(i)]['suite'],skipped=bool(info['skipped'][k]),
                    affected_sampled=bool((dl[k]<args.ell).any()),converged=bool(info['converged'][k]),status=int(selected_status[k]),
                    iterations=int(it[k]),seconds_per_pair=elapsed/len(ids),legacy_start=float(raw[k]['legacy_start_min']),
                    clean_start=float(dc[k]),noisy_start=float(dl[k,0]),end=float(dl[k,-1]),middle=float(dl[k,1:-1].min()),
                    path_minimum=float(gaps[k]),branch_winner=int(winner[k]),branch_energy_difference=float(info['optimized_energy'][k,1]-info['optimized_energy'][k,0]),
                    label_delta_rms=float(diff[k].mean()),command_measured_position_rms=float(command_diff[k,:,:3].square().mean().sqrt()),
                    command_measured_rotation_rms=float(command_diff[k,:,3:6].square().mean().sqrt()),
                    command_measured_gripper_rms=float(command_diff[k,:,6:].square().mean().sqrt()),
                    block_length_m=float(physical[k,:,:3].norm(dim=-1).sum()),gradient_inf=float(info['gradient_inf'][k,winner[k]])))
        save_npz(OUT/f'paths-{begin:05d}.npz',ids=ids,points=points.cpu().numpy(),velocities=velocity.cpu().numpy(),
            skipped=info['skipped'].cpu().numpy(),z0=z0.cpu().numpy(),z1=z1.cpu().numpy())
        write_json(OUT/f'metrics-{begin:05d}.json',dict(args=vars(args),rows=allrows[-len(ids):],solver_seconds=elapsed,
            load_seconds=batch_load,wall_seconds=time.perf_counter()-wall))
        # Exact-audit inputs: one reproducible random interpolated pose/window
        # (>=2000); plus sampled path, clean, noisy, end and line for first 128.
        rng=np.random.default_rng(271+begin)
        with torch.no_grad():
            ss=torch.as_tensor(rng.uniform(0,1,len(ids)),device=z0.device,dtype=torch.double)
            zz=interpolate(Product(),z0,z1,ss[:,None,None])
            pp,rr=metric.mapping.poses(zz[:,None],3)
            kk=torch.as_tensor(rng.integers(0,8,len(ids)),device=z0.device);uu=torch.as_tensor(rng.integers(0,3,len(ids)),device=z0.device)
            onep=pp[rows,0,kk,uu][:,None,None,None];oner=rr[rows,0,kk,uu][:,None,None,None]
            approximate=metric.scene.distances(onep,oner).flatten(1).amin(-1)
            save_npz(OUT/f'audit-{begin:05d}.npz',ids=ids,p=onep[:,0,0,0].cpu().numpy(),r=oner[:,0,0,0].cpu().numpy(),approximate=approximate.cpu().numpy())
            if begin<128:
                query=torch.cat((clean[:,None],z0[:,None],z1[:,None],line[:,1:-1:4],dense[:,::8]),1)
                pp,rr=metric.mapping.poses(query,3)
                approx=metric.distances(query).flatten(2).amin(-1)
                save_npz(OUT/f'path-audit-{begin:05d}.npz',ids=ids,p=pp.cpu().numpy(),r=rr.cpu().numpy(),approximate=approx.cpu().numpy(),
                    group=np.asarray(['clean','start','end']+['line']*len(line[:,1:-1:4][0])+['path']*len(dense[:,::8][0])))
        print(json.dumps(dict(done=len(allrows),total=n,batch_seconds=elapsed,converged=sum(r['converged'] for r in allrows[-len(ids):]),wall_seconds=time.perf_counter()-wall)),flush=True)
    measured=sum(times[i]*min(args.batch,n-i*args.batch) for i in range(len(times)))
    result=dict(args=vars(args),batching=batching,windows_completed=len(allrows),requested=n,deadline_stopped=len(allrows)<n,rows=allrows,
        solver_seconds=measured,load_seconds=load_seconds,warmup_seconds=warmup,wall_seconds=time.perf_counter()-wall,
        per_pair_seconds=stats([r['seconds_per_pair'] for r in allrows]),
        cache_bytes=sum(p.stat().st_size for p in OUT.glob('paths-*.npz')),
        sdf_assets=source.grids.metadata(),
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if dev=='cuda' else None,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if dev=='cuda' else None,
        timing='synchronized wall time; batch-amortized, not individual latency; geometry/RNG loading separate')
    if allrows:
        result['extrapolation_270000_x8_hours']=measured/len(allrows)*270000*8/3600
        result['extrapolation_actual_population_x8_hours']=measured/len(allrows)*sum(source.sampling['population'].values())*8/3600
        result['cache_270000_x8_bytes']=result['cache_bytes']/len(allrows)*270000*8
    write_json(OUT/'benchmark.json',result)
    print('BENCHMARK_DONE',len(allrows),result.get('extrapolation_270000_x8_hours'),flush=True)
if __name__=='__main__':main()
