"""Re-export actual collision geometry for the already sampled windows."""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import h5py
import numpy as np
from common import OUT,make_env,load_demo,save_npz,write_json
from scene import MetricGeometry
from surface import export_true


def worker(job):
    root,filename,rows=job;output=[]
    with h5py.File(filename,'r') as h:
        env=make_env(h['data'],Path(filename).parent.name,Path(filename).name);bydemo={}
        for row in rows:bydemo.setdefault(row['demo'],[]).append(row)
        for demo,items in bydemo.items():
            load_demo(env,h['data'][demo]);geometry=MetricGeometry(env,filename)
            for row in items:
                env.sim.set_state_from_flattened(h['data'][demo]['states'][row['t']]);env.sim.forward();geometry.context()
                with np.load(Path(root)/f"window-{row['id']:05d}.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
                values.update(export_true(geometry));save_npz(OUT/f"window-{row['id']:05d}.npz",**values)
                output.append(dict(row,spheres={mm:len(values[f'balls_{mm}']) for mm in (25,12,8)},geometry_version='collision-hull-surface-v2'))
            print('GEOMETRY_DEMO',Path(filename).stem,demo,len(items),flush=True)
        env.close()
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    root=Path(args.source);sampling=json.loads((root/'sampling.json').read_text());manifest=json.loads((root/'manifest.json').read_text());jobs={};start=time.perf_counter()
    sampling.update(geometry_source=args.source,geometry_version='collision-hull-surface-v2',surface_radius_m=.001)
    write_json(OUT/'sampling.json',sampling)
    for r in manifest['windows']:jobs.setdefault(r['source'],[]).append(r)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for batch in pool.map(worker,[(str(root),f,v) for f,v in jobs.items()]) for r in batch]
    write_json(OUT/'manifest.json',dict(windows=sorted(rows,key=lambda r:r['id']),wall_seconds=time.perf_counter()-start))
    print('GEOMETRY_OK',len(rows),time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
