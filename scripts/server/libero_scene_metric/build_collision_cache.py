"""Build reusable true-geometry SDF assets without occupying a GPU."""
import bootstrap
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
from collision_cache import CollisionCache,ensure_asset
from common import OUT,write_json


def build_one(job):
    root,reuse,key,parts,cell=job;start=time.perf_counter();ensure_asset(root,reuse,key,parts,cell)
    return dict(key=key,seconds=time.perf_counter()-start,bytes=(Path(root)/(key+'.npz')).stat().st_size)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--cell',type=float,default=.0025);p.add_argument('--reuse-cache');p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    root=Path(args.source);cache=CollisionCache(OUT/'assets',args.cell,build=True,reuse=args.reuse_cache);start=time.perf_counter()
    rows=json.loads((root/'manifest.json').read_text())['windows']
    unique={}
    for index,row in enumerate(rows):
        with np.load(root/f"window-{row['id']:05d}.npz",allow_pickle=False) as f:
            v={k:f[k] for k in ('centers','rotations','sizes','kinds','groups','group_count','mesh_vertices','mesh_offsets')}
        for group in range(int(v['group_count'])):
            key,_,_,parts=cache.describe(v,v['groups']==group);unique.setdefault(key,parts)
        if index%500==0:print('SDF_SCAN',index,len(cache.keys),time.perf_counter()-start,flush=True)
    from mesh_sdf import native
    native()  # Compile once before CPU-only Linux fork; workers inherit the loaded ABI.
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures=[pool.submit(build_one,(str(cache.root),args.reuse_cache,key,parts,args.cell)) for key,parts in unique.items()]
        for future in as_completed(futures):
            records.append(future.result());print('SDF_ASSET_DONE',len(records),len(unique),time.perf_counter()-start,flush=True)
    result=dict(source=args.source,cell_m=args.cell,assets=len(cache.keys),seconds=time.perf_counter()-start,
        disk_bytes=sum(p.stat().st_size for p in cache.root.glob('*.npz')),workers=args.workers,builds=records)
    write_json(cache.root/'manifest.json',result);write_json(OUT/'cache.json',result);print('CACHE_OK',result,flush=True)
if __name__=='__main__':main()
