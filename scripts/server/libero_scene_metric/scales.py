"""Crossing-cost candidates, not hyperparameter selection or tuning."""
import bootstrap
import argparse
import json
import math
from pathlib import Path
import numpy as np
from common import OUT,write_json


def crossing(beta,ell):
    # Integral from one side of the soft shell to its boundary: d in [0,ell].
    # Double this for crossing both sides. Normalized by a typical block length.
    if beta==0:return ell
    b=math.sqrt(beta)
    return .5*ell*(math.sqrt(1+beta)+math.asinh(b)/b)


def matching_beta(ell,block_length,target):
    lo,hi=0.,1.
    while 2*crossing(hi,ell)/block_length<target:hi*=4
    for _ in range(80):
        mid=(lo+hi)/2
        if 2*crossing(mid,ell)/block_length<target:lo=mid
        else:hi=mid
    return (lo+hi)/2


def main():
    p=argparse.ArgumentParser();p.add_argument('--population',required=True)
    p.add_argument('--toy',required=True)
    args=p.parse_args();pop=json.loads(Path(args.population).read_text())
    with np.load(args.toy,allow_pickle=False) as f:
        lengths=np.linalg.norm(f['a1'],axis=-1).sum(-1)
        toy_length=float(np.median(lengths))
    libro=np.asarray([r['block_length_m'] for r in pop['rows']]);libero_length=float(np.median(libro))
    target=2*crossing(160.,.05)/toy_length
    beta=matching_beta(.02,libero_length,target)
    candidates=[dict(ell_m=e,beta=beta*factor,beta_factor=factor,
        crossing_ratio=2*crossing(beta*factor,e)/libero_length) for e,factor in ((.01,.25),(.02,1.),(.04,4.))]
    write_json(OUT/'scales.json',dict(toy_source=args.toy,libero_population=args.population,
        toy_block_length_median=toy_length,libero_block_length_median_m=libero_length,
        toy_beta=160.,toy_ell=.05,target_crossing_ratio=target,matched_center_beta=beta,candidates=candidates,
        explanation='Two shell integrals 2*integral_0^ell sqrt(1+beta*((ell-d)/ell)^2) dd divided by median sum_k ||delta_p_k||. This is a physical-distance heuristic, not an isometry of the 56D product. Ignores obstacle core width, simultaneous obstacles, rotation and dwell. Three joint candidates deliberately couple ell with beta; no selected setting.'))
    print(json.dumps(dict(center_beta=beta,candidates=candidates)),flush=True)
if __name__=='__main__':main()
