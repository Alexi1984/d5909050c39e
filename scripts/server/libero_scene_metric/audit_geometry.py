"""Three moving-surface tiers against the SAME independent MuJoCo poses."""
import bootstrap
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from collision_cache import CollisionCache
from common import OUT,write_json
from summaries import summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--sdf-cache',required=True)
    p.add_argument('--queries',required=True);p.add_argument('--exact',required=True);p.add_argument('--count',type=int,default=5000)
    p.add_argument('--batch',type=int,default=8);args=p.parse_args();torch.set_num_threads(1)
    cache=CollisionCache(args.sdf_cache);root=Path(args.source);queries={};records=json.loads(Path(args.exact).read_text())['rows']
    exact={r['id']:r['exact'] for r in records};suite={r['id']:r['suite'] for r in records}
    for path in sorted(Path(args.queries).glob('audit-*.npz')):
        with np.load(path,allow_pickle=False) as f:
            for j,i in enumerate(f['ids']):queries[int(i)]=(f['p'][j],f['r'][j])
    # Uniform subset across the complete stratified sample if count<5000.
    ids=np.asarray(sorted(queries));ids=np.sort(np.random.default_rng(812).choice(ids,min(args.count,len(ids)),replace=False))
    rows={mm:[] for mm in (25,12,8)};elapsed={mm:0. for mm in rows};start=time.perf_counter()
    for begin in range(0,len(ids),args.batch):
        selected=ids[begin:begin+args.batch];data=[]
        for i in selected:
            with np.load(root/f'window-{i:05d}.npz',allow_pickle=False) as f:data.append({k:f[k] for k in f.files})
        pp=torch.tensor(np.stack([queries[i][0] for i in selected]))[:,None,None,None]
        rr=torch.tensor(np.stack([queries[i][1] for i in selected]))[:,None,None,None]
        for mm in rows:
            for v in data:
                for k in ('balls','radii','allowed','sphere_geom'):v[k]=v[f'{k}_{mm}']
            scene=cache.scene(data,'cpu');t=time.perf_counter()
            with torch.no_grad():distance=scene.distances(pp,rr).flatten(1).amin(-1).numpy()
            elapsed[mm]+=time.perf_counter()-t
            for i,v,d in zip(selected,data,distance):rows[mm].append(dict(id=int(i),suite=suite[i],exact=exact[i],approximate=float(d),spheres=len(v['balls'])))
        if begin%100==0:print('AUDIT_GEOMETRY',begin,time.perf_counter()-start,flush=True)
    result=dict(args=vars(args),tiers={},wall_seconds=time.perf_counter()-start,cache=cache.metadata(),near_threshold_m=.03)
    for mm,values in rows.items():
        e=np.array([r['approximate']-r['exact'] for r in values]);near=np.array([r['exact']<.03 for r in values]);far=~near
        result['tiers'][mm]=dict(rows=values,n=len(values),near_n=int(near.sum()),absolute_error_m=summary(abs(e)),
            near_absolute_error_m=summary(abs(e[near])),near_signed_error_m=summary(e[near]),signed_error_m=summary(e),
            conservative_fraction=float(np.mean(e<=1e-7)),far_optimistic_gt1mm=int(np.sum(e[far]>.001)),
            collision_false_negatives=sum(r['exact']<0<=r['approximate'] for r in values),
            collision_false_positives=sum(r['approximate']<0<=r['exact'] for r in values),
            spheres=summary([r['spheres'] for r in values]),query_seconds=elapsed[mm],
            passed=bool(len(values)>=2000 and np.quantile(abs(e[near]),.95)<=.005 and abs(e[near].mean())<=.002 and not np.any(e[far]>.001)))
    result['selected_coarsest_mm']=next((mm for mm in (25,12,8) if result['tiers'][mm]['passed']),None)
    write_json(OUT/'geometry_audit.json',result)
    print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='rows'} for k,v in result['tiers'].items()},indent=2),flush=True)
    print('GEOMETRY_GATE',result['selected_coarsest_mm'],flush=True)
if __name__=='__main__':main()
