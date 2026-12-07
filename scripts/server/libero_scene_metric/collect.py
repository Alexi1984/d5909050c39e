"""Stratified random official-HDF5 windows, restored from states (no rollout).

Uses only context t and its demonstration's states; frozen A2A stats are an
explicit input. No L3 dependency, image decoding or command-response fitting.
End padding repeats the final measured increment, matching command padding.
"""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import time
from pathlib import Path
import h5py
import numpy as np
from common import ROOT,OUT,SUITES,demos,make_env,load_demo,eef_pose,save_npz,write_json
from l2_mapping import A2AScale,history,increments,integrate_batch
from l2_calibrate import DEFAULT_STATS
from scene import MetricGeometry

_spec=importlib.util.spec_from_file_location('l5_action_conversion',bootstrap.CODE/'third_party/OpenWAM/benchmarks/utils/action_conversion.py')
_conversion=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_conversion)


def one_task(job):
    filename, entries, stats_path, cell = job
    start=time.perf_counter();path=Path(filename);scale=A2AScale(stats_path)
    from openwam.model.action_flow.history import materialize_history_stats,normalize_eef10
    from openwam.dataloader.transforms.rotation import _axis_angle_to_matrix
    stats=materialize_history_stats(scale.raw,'min-max',history_rotation_scale='command_range')
    def encode(delta,grip):
        _,z=scale.history_center(delta)
        c=stats['command_rotvec'];w=c['min']+.5*(z[...,3:]+1)*(c['max']-c['min'])
        r=_axis_angle_to_matrix(w.astype(float))
        out=np.c_[z[:,:3],r[:,:,:2].transpose(0,2,1).reshape(-1,6),grip].astype(np.float32)
        # Motion columns have already been normalized; only state gripper here.
        out[:,9]=normalize_eef10(np.c_[np.zeros((8,9)),grip],stats['eef_state'],'min-max')[:,9]
        return out
    records=[]
    with h5py.File(path,'r') as handle:
        env=make_env(handle['data'],path.parent.name,path.name)
        for name, selections in entries.items():
            demo=handle['data'][name];load_demo(env,demo)
            geom=MetricGeometry(env,path.name)
            states=demo['states'][()];actions=demo['actions'][()];n=len(states)
            ts=[v['t'] for v in selections]
            needed=sorted({i for t in ts for i in range(max(0,t-7),min(n,t+9))})
            pos=np.zeros((n,3));rot=np.tile(np.eye(3),(n,1,1));grip=np.zeros(n)
            for i in needed:
                env.sim.set_state_from_flattened(states[i]);env.sim.forward()
                pos[i],rot[i]=eef_pose(env)
                # Same open-scale state convention as the production interface.
                fingers=env.sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes]
                grip[i]=_conversion.libero_gripper_qpos_to_cmd(np.float32(fingers[0])-np.float32(fingers[1]))
            delta=increments(pos,rot)
            for selection in selections:
                t=selection['t'];key=selection['id']
                env.sim.set_state_from_flattened(states[t]);env.sim.forward();geom.context()
                past=history(delta,t)
                future=delta[np.minimum(np.arange(t,t+8),n-2)]
                hi=np.maximum(np.arange(t-7,t+1),0);fi=np.minimum(np.arange(t+1,t+9),n-1)
                h=encode(past,grip[hi]);h[0]=h[1]
                z1=encode(future,grip[fi])
                a=actions[np.minimum(np.arange(t,t+8),len(actions)-1)].copy()
                rr=_axis_angle_to_matrix(a[:,3:6])
                raw=np.c_[a[:,:3],rr[:,:,:2].transpose(0,2,1).reshape(-1,6),-a[:,6]].astype(np.float32)
                target=normalize_eef10(raw,stats['eef'],'min-max')
                pp,rr=integrate_batch(past,pos[t],rot[t])
                # Legacy raw, unswept gripper-only channel for interpreting L2.
                old=[]
                legacy=geom.__class__.__mro__[1](env);legacy.context()
                for p,r in zip(pp,rr):
                    legacy.place(p,r);old.append(legacy.query()[0])
                legacy.restore()
                geom.context();scene=geom.export(cell)
                uid=f'{path.parent.name}/{path.stem}/{name}/{t}'
                seed=int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8],'little')%(2**63-1)
                save_npz(OUT/f'window-{key:05d}.npz',history=h,z1=z1,target=target,p0=pos[t],r0=rot[t],
                    physical_history=past,physical_future=future,seed=np.asarray(seed),
                    legacy_start_min=np.asarray(min(old)),**scene)
                records.append(dict(**selection,suite=path.parent.name,task=path.stem,demo=name,
                    source=str(path),uid=uid,seed=seed,full=bool(t>=7 and t+8<n),
                    spheres=len(scene['balls']),obstacles=len(scene['centers']),held=geom.held,
                    rule=geom.rules.metadata))
            print(json.dumps(dict(task=path.stem,demo=name,windows=len(selections),seconds=time.perf_counter()-start)),flush=True)
        env.close()
    return records


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=5000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--stats',default=DEFAULT_STATS);p.add_argument('--cell',type=float,default=.025)
    args=p.parse_args();start=time.perf_counter();rng=np.random.default_rng(args.seed)
    populations={s:[] for s in SUITES};totals={s:0 for s in SUITES}
    for suite in SUITES:
        for path in sorted((ROOT/suite).glob('*.hdf5')):
            with h5py.File(path,'r') as h:
                for name in demos(h['data']):
                    n=len(h['data'][name]['states'])-1
                    populations[suite].append((path,name,n));totals[suite]+=n
    allocation=np.asarray([totals[s] for s in SUITES])*args.count/sum(totals.values())
    counts=np.floor(allocation).astype(int)
    for j in np.argsort(-(allocation-counts))[:args.count-counts.sum()]:counts[j]+=1
    jobs={};key=0
    for suite,count in zip(SUITES,counts):
        pop=populations[suite];cumsum=np.cumsum([v[2] for v in pop]);chosen=rng.choice(totals[suite],count,replace=False)
        for i in chosen:
            j=int(np.searchsorted(cumsum,i,side='right'));path,name,_=pop[j];t=int(i-(cumsum[j-1] if j else 0))
            jobs.setdefault(str(path),{}).setdefault(name,[]).append(dict(id=key,t=t));key+=1
    write_json(OUT/'sampling.json',dict(population=totals,counts=dict(zip(SUITES,counts.tolist())),seed=args.seed,args=vars(args),
        normalization=A2AScale(args.stats).metadata(),definition='all t=0..Nstates-2; unique stratified random windows; no validation/test layout inspection'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for batch in pool.map(one_task,[(f,v,args.stats,args.cell) for f,v in jobs.items()]) for r in batch]
    write_json(OUT/'manifest.json',dict(windows=sorted(rows,key=lambda r:r['id']),wall_seconds=time.perf_counter()-start))
    print('COLLECT_OK',len(rows),time.perf_counter()-start,flush=True)

if __name__=='__main__':main()
