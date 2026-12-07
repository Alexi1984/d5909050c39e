"""Independent MuJoCo audit of exported pose queries, no torch dependency."""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import h5py
import numpy as np
from common import OUT,make_env,load_demo,write_json,save_npz
from scene import MetricGeometry
from geometry import Distances
from l2_native import build_native
from summaries import summary


def worker(job):
    source,records,queries,path_queries,baselines=job;output=[];paths=[];rates=[]
    with h5py.File(source,'r') as handle:
        env=make_env(handle['data'],Path(source).parent.name,Path(source).name)
        grouped={}
        for r in records:grouped.setdefault(r['demo'],[]).append(r)
        for demo,rows in grouped.items():
            load_demo(env,handle['data'][demo]);geometry=MetricGeometry(env,source)
            for row in rows:
                i=row['id']
                env.sim.set_state_from_flattened(handle['data'][demo]['states'][row['t']]);env.sim.forward();geometry.context()
                q=queries[i]
                exact=geometry.exact(q['p'][None],q['r'][None])
                output.append(dict(id=i,suite=row['suite'],exact=exact,approximate=float(q['approximate'])))
                if i in baselines:
                    q=baselines[i];values={}
                    for group in np.unique(q['group']):
                        mask=q['group']==group
                        values[str(group)]=float(geometry.threshold_set(q['p'][mask],q['r'][mask]))
                    # Old L2 obstacle rules, gripper-only, no physical sweep.
                    legacy=Distances(env);legacy.context()
                    mask=q['group']=='start';lp=q['p'][mask][:,:,-1].reshape(-1,3);lr=q['r'][mask][:,:,-1].reshape(-1,3,3)
                    distances=[]
                    for pp,rr in zip(lp,lr):
                        legacy.place(pp,rr);distances.append(legacy.query()[0])
                    legacy.restore()
                    values['legacy_noisy_start']=float(min(distances))
                    rates.append(dict(id=i,suite=row['suite'],**values))
                    geometry.context()
                if i in path_queries:
                    q=path_queries[i]
                    for group in np.unique(q['group']):
                        mask=q['group']==group
                        exact=geometry.exact(q['p'][mask],q['r'][mask])
                        paths.append(dict(id=i,suite=row['suite'],group=str(group),exact=exact,approximate=float(q['approximate'][mask].min())))
            print('EXACT_DEMO',Path(source).stem,demo,len(rows),flush=True)
        env.close()
    return output,paths,rates


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--queries',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=5000);args=p.parse_args()
    start=time.perf_counter();queries={};path_queries={};baselines={};manifest=json.loads((Path(args.source)/'manifest.json').read_text())['windows']
    build_native()
    for prefix,dest in (('audit',queries),('path-audit',path_queries),('baseline-audit',baselines)):
        for filename in sorted(Path(args.queries).glob(prefix+'-*.npz')):
            with np.load(filename,allow_pickle=False) as f:
                for j,i in enumerate(f['ids']):
                    if i>=args.limit:continue
                    dest[int(i)]={k:(f[k] if k=='group' else f[k][j]) for k in f.files if k!='ids'}
    jobs={}
    for r in manifest:
        if r['id'] in queries:jobs.setdefault(r['source'],[]).append(r)
    rows=[];paths=[];rates=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rr,pp,rate in pool.map(worker,[(f,v,{r['id']:queries[r['id']] for r in v},
                {r['id']:path_queries[r['id']] for r in v if r['id'] in path_queries},
                {r['id']:baselines[r['id']] for r in v if r['id'] in baselines}) for f,v in jobs.items()]):
            rows.extend(rr);paths.extend(pp);rates.extend(rate)
    error=np.asarray([r['approximate']-r['exact'] for r in rows]);near=np.asarray([r['exact']<.02 for r in rows])
    write_json(OUT/'exact.json',dict(source=args.source,queries=args.queries,rows=rows,paths=paths,rates=rates,
        signed_error_m=summary(error),absolute_error_m=summary(abs(error)),near_absolute_error_m=summary(abs(error[near])),
        conservative_fraction=float(np.mean(error<=1e-7)),optimistic_gt_1mm=int(np.sum(error>.001)),wall_seconds=time.perf_counter()-start))
    print('EXACT_OK',len(rows),len(paths),time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
