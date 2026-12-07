"""Real-window L2 decoder, encoder and production noise statistics."""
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
from l2_mapping import SCALE
from encoding import encode_motion
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping,sample_history_state
from f7vt25v5.libero_scene_metric.manifold import from_eef10,pack,so3
from openwam.model.action_flow import rfmp


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);args=p.parse_args()
    torch.set_num_threads(1);data=Windows(args.source);errors={k:[] for k in ('history_xyz_m','history_rotvec_rad','future_xyz_m','future_rotvec_rad')}
    perturb=[];maximum=0.;encoder_disagreements=0;start=time.perf_counter()
    endpoint_bits=0;endpoint_error=0.;wrapped=0;raw_angle=0.
    mapping=HistoryMapping.from_scale(data.scale,torch.zeros(1,3,dtype=torch.double),torch.eye(3,dtype=torch.double)[None])
    for row in data.rows:
        with np.load(data.root/f"window-{row['id']:05d}.npz",allow_pickle=False) as f:
            h=torch.from_numpy(f['history'])[None];z=torch.from_numpy(f['z1'])[None]
            decoded=[]
            for key,x in (('history',h),('future',z)):
                raw=f['physical_'+key]
                v=mapping.increments(from_eef10(x)[:,None])[0,0].numpy();decoded.append(v)
                errors[key+'_xyz_m'].extend(np.linalg.norm(v[:,:3]-raw[:,:3],axis=-1).tolist())
                errors[key+'_rotvec_rad'].extend(np.linalg.norm(v[:,3:]-raw[:,3:],axis=-1).tolist())
                encoded=encode_motion(data.scale,raw,np.zeros(8))
                encoder_disagreements+=int(np.sum(encoded[:,:9]!=x[0,:,:9].numpy()))
            state=sample_history_state(h,data.scale.raw['command_rotvec'],int(f['seed']))
            target=torch.from_numpy(f['target'])[None]
            endpoint=rfmp.training_path_from_state(state,target,torch.ones(1))[0]
            endpoint_bits+=int((endpoint!=target).sum())
            endpoint_error=max(endpoint_error,float((endpoint-target).abs().max()))
            # Independent diagnostic of the actual pre-Exp rotation draw.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(f['seed']))
                eps=torch.randn_like(h)
            command=data.scale.raw['command_rotvec'];half=.5*(command['max']-command['min'])
            w=so3.log(so3.rot6d_to_matrix(h[...,3:9].double()))+.5*torch.from_numpy(half).double()*eps[...,3:6].double()
            angle=w.norm(dim=-1);raw_angle=max(raw_angle,float(angle.max()));wrapped+=int((angle>=torch.pi).sum())
            dn=mapping.increments(pack(*(v.double() for v in state))[:,None])[0,0].numpy()
            perturb.append(dn-decoded[0]);maximum=max(maximum,float(so3.log(state[1]).norm(dim=-1).max()))
    noise=np.concatenate(perturb);theory=.25*data.scale.md_span*SCALE
    write_json(OUT/'normalization.json',dict(source=args.source,stats=data.scale.metadata(),rows=len(data.rows),
        encoder_motion_bit_disagreements=encoder_disagreements,decode_error={k:summary(v) for k,v in errors.items()},
        rfmp_endpoint1_vs_raw_target_bit_disagreements=endpoint_bits,rfmp_endpoint1_vs_raw_target_max_abs=endpoint_error,
        pre_exp_rotation_max_angle=raw_angle,pre_exp_wrap_rows=wrapped,
        physical_noise_mean=noise.mean(0),physical_noise_std=noise.std(0),theory_std=theory,std_ratio=noise.std(0)/theory,
        decoded_network_rotation_max_angle=maximum,full_window_count=sum(r['full'] for r in data.rows),
        endpoint_noise_samples=1,seconds=time.perf_counter()-start,
        boundary='Original-HDF5 collection pads future increments by repeating the final measured increment; padded rows are synthetic. L3 adapter explicitly uses restored-pose padding, marks future_valid, and can reject incomplete futures. Rebuild labels after L3 normalization and row masks are frozen.'))
    print('NORMALIZATION_OK',len(data.rows),encoder_disagreements,time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
