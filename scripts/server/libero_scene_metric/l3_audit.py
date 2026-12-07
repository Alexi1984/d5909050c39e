"""Real L3 index + new normalization smoke, with explicit padded-row counts."""
import bootstrap
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from l2_mapping import A2AScale
from l3_adapter import WindowSceneIndex,load_restored_window
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping,sample_history_state
from f7vt25v5.libero_scene_metric.manifold import from_eef10
from common import OUT,write_json
from summaries import summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--stats');p.add_argument('--count',type=int,default=512);args=p.parse_args()
    start=time.perf_counter();root=Path(args.dataset);stats=args.stats or root/'meta/libero_history_normalization_stats.npy'
    index=WindowSceneIndex(root);scale=A2AScale(stats);rng=np.random.default_rng(291)
    ids=np.unique(np.r_[0,len(index)-1,rng.choice(len(index),min(args.count,len(index)),replace=False)])
    errors=[];full=0;invalid=0;identity=[];motion=[]
    for i in ids:
        row=load_restored_window(index,int(i),scale);valid=row['future_valid'];full+=int(valid.all());invalid+=int((~valid).sum())
        mapping=HistoryMapping.from_scale(scale,torch.from_numpy(row['p0'])[None],torch.from_numpy(row['r0'])[None])
        decoded=mapping.increments(from_eef10(torch.from_numpy(row['z1'])[None])[:,None])[0,0].numpy()
        errors.extend(np.linalg.norm(decoded-row['physical_future'],axis=-1).tolist());motion.extend(np.linalg.norm(decoded[:,:3]-row['physical_future'][:,:3],axis=-1).tolist())
        h=torch.from_numpy(row['history'])[None]
        a=sample_history_state(h,scale.raw['command_rotvec'],int(i));b=sample_history_state(h,scale.raw['command_rotvec'],int(i))
        if not all(torch.equal(x,y) for x,y in zip(a,b)):raise AssertionError('Per-index noise reproducibility')
        if not np.array_equal(row['p0'],row['context']['eef_position']):raise AssertionError('Current restored pose mismatch')
        if not valid.all() and np.any(row['physical_future'][~valid]!=0):raise AssertionError('Invalid tail motion is not zero')
        if len(identity)<8:identity.append(dict(index=int(i),uid={k:row['context'][k] for k in ('suite','task','demo','current_frame','observation_frame','action_frame','sim_state_frame')},future_valid=valid))
    write_json(OUT/'l3_audit.json',dict(dataset=str(root),stats=str(stats),stats_sha256=scale.sha256,training_windows=len(index),
        checked_windows=len(ids),full_future_windows=full,invalid_future_rows=invalid,decode_position_error_m=summary(motion),
        decode_six_channel_error=summary(errors),noise_reproducible=True,identity=identity,seconds=time.perf_counter()-start,
        scope='Index, restored endpoint, mask, supplied new normalization, source RNG; no SDF labels regenerated on L3 yet'))
    print('L3_ADAPTER_OK',len(ids),len(index),time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
