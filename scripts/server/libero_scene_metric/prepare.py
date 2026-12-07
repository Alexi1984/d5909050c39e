"""CPU-ready population diagnostics and MuJoCo audit inputs, independent of GPU availability."""
import bootstrap
import argparse
import json
import time
import numpy as np
import torch
from batch import Windows
from common import OUT,save_npz,write_json
from f7vt25v5.libero_scene_metric.manifold import Product,interpolate,from_eef10
from f7vt25v5.libero_scene_metric.metric import barrier


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--batch',type=int,default=16);p.add_argument('--count',type=int,default=5000)
    p.add_argument('--sdf-cache');p.add_argument('--moving-mm',type=int,default=25);args=p.parse_args()
    torch.set_num_threads(1);windows=Windows(args.source,sdf_cache=args.sdf_cache,moving_mm=args.moving_mm);start=time.perf_counter();rows=[]
    n=min(args.count,len(windows.rows))
    for begin in range(0,n,args.batch):
        ids=np.arange(begin,min(n,begin+args.batch));metric,z0,z1,clean,ss,target,raw=windows.load(ids)
        with torch.no_grad():
            t=torch.linspace(0,1,17,dtype=torch.double)
            line=interpolate(Product(),z0[:,None],z1[:,None],t[None,:,None,None])
            query=torch.cat((clean[:,None],line),1)
            gaps=metric.distances(query).flatten(2).amin(-1)
            diff=Product.log(z1,from_eef10(target))
            length=metric.mapping.increments(z1[:,None])[:,0,:,:3].norm(dim=-1).sum(-1)
            decode_error=metric.mapping.increments(z1[:,None])[:,0]-torch.as_tensor(np.stack([v['physical_future'] for v in raw]))
            speed=metric.mapping.straight_speed_bound(z0,z1,metric.scene.extent)*getattr(metric.scene,'distance_lipschitz',1.)
            # Coarse grid Lipschitz certificate is still a sufficient condition.
            skip=(gaps[:,1:].min(-1).values-speed/32)>=metric.ell
            for k,i in enumerate(ids):
                rows.append(dict(id=int(i),suite=windows.rows[int(i)]['suite'],legacy_start=float(raw[k]['legacy_start_min']),
                    clean=float(gaps[k,0]),start=float(gaps[k,1]),end=float(gaps[k,-1]),middle=float(gaps[k,2:-1].min()),
                    affected=bool((gaps[k,1:]<metric.ell).any()),certified_skip=bool(skip[k]),
                    block_length_m=float(length[k]),command_measured_position_rms=float(diff[k,:,:3].square().mean().sqrt()),
                    future_decode_position_max_m=float(decode_error[k,:,:3].abs().max()),future_decode_rotation_max_rad=float(decode_error[k,:,3:].abs().max()),
                    command_measured_rotation_rms=float(diff[k,:,3:6].square().mean().sqrt()),command_measured_gripper_rms=float(diff[k,:,6:].square().mean().sqrt())))
            rng=np.random.default_rng(271+begin);s=torch.tensor(rng.uniform(0,1,len(ids)),dtype=torch.double)
            zz=interpolate(Product(),z0,z1,s[:,None,None]);pp,rr=metric.mapping.poses(zz[:,None],3)
            br=torch.arange(len(ids));kk=torch.tensor(rng.integers(0,8,len(ids)));uu=torch.tensor(rng.integers(0,3,len(ids)))
            onep=pp[br,0,kk,uu][:,None,None,None];oner=rr[br,0,kk,uu][:,None,None,None]
            approx=metric.scene.distances(onep,oner).flatten(1).amin(-1)
            save_npz(OUT/f'audit-{begin:05d}.npz',ids=ids,p=onep[:,0,0,0].numpy(),r=oner[:,0,0,0].numpy(),approximate=approx.numpy())
            pp,rr=metric.mapping.poses(query,3)
            save_npz(OUT/f'baseline-audit-{begin:05d}.npz',ids=ids,p=pp.numpy(),r=rr.numpy(),
                group=np.asarray(['clean','start']+['middle']*15+['end']))
            if begin<128:
                pp,rr=metric.mapping.poses(query[:,[0,1,17,5,9,13]],3)
                save_npz(OUT/f'path-audit-{begin:05d}.npz',ids=ids,p=pp.numpy(),r=rr.numpy(),approximate=gaps[:,[0,1,17,5,9,13]].numpy(),group=np.asarray(['clean','start','end','line','line','line']))
        print('PREPARED',len(rows),time.perf_counter()-start,flush=True)
    write_json(OUT/'population.json',dict(source=args.source,rows=rows,wall_seconds=time.perf_counter()-start,ell_m=.02,sdf_assets=windows.grids.metadata()))
if __name__=='__main__':main()
