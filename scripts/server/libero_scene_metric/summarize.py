"""Compact measured summaries with separate provenance and extrapolations."""
import bootstrap
import argparse
import json
from pathlib import Path
import numpy as np
from common import OUT,SUITES,write_json
from summaries import summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--population',required=True);p.add_argument('--exact',required=True)
    p.add_argument('--benchmark');p.add_argument('--l2',required=True)
    args=p.parse_args();population=json.loads(Path(args.population).read_text());exact=json.loads(Path(args.exact).read_text());l2=json.loads(Path(args.l2).read_text())
    rows=population['rows'];byid={r['id']:r for r in rows};rates=exact.get('rates',[])
    manifest=json.loads((Path(population['source'])/'manifest.json').read_text())
    full_ids={r['id'] for r in manifest['windows'] if r['full']}
    rate_by_id={r['id']:r for r in rates};threshold_checks=0
    for row in exact['paths']:
        if row['group'] in ('clean','start','end') and row['id'] in rate_by_id:
            for threshold in (0.,.01,.02):
                assert (row['exact']<threshold)==(rate_by_id[row['id']][row['group']]<threshold)
                threshold_checks+=1
    result=dict(sources=vars(args),sample_count=len(rows),geometry_count=len(exact['rows']),exact_rate_count=len(rates),
        sdf_assets=population.get('sdf_assets'),native_vs_uncapped_threshold_checks=threshold_checks,suites={},geometry={k:exact[k] for k in ('absolute_error_m','near_absolute_error_m','signed_error_m','conservative_fraction','optimistic_gt_1mm')})
    result['geometry']['collision_false_negatives']=sum(r['exact']<0<=r['approximate'] for r in exact['rows'])
    result['geometry']['collision_false_positives']=sum(r['approximate']<0<=r['exact'] for r in exact['rows'])
    for suite in (*SUITES,'ALL'):
        selected=[r for r in rows if suite=='ALL' or r['suite']==suite]
        actual=[r for r in rates if suite=='ALL' or r['suite']==suite]
        out=dict(n=len(selected),legacy_clean_fraction=float(np.mean([r['legacy_start']<0 for r in selected])),
            full_window_count=sum(r['id'] in full_ids for r in selected),
            approximate={key:float(np.mean([r[key]<0 for r in selected])) for key in ('clean','start','end','middle')},
            approximate_affected_fraction=float(np.mean([r['affected'] for r in selected])),
            certified_skip_fraction=float(np.mean([r['certified_skip'] for r in selected])),
            command_vs_measured={k:summary([r[k] for r in selected]) for k in ('command_measured_position_rms','command_measured_rotation_rms','command_measured_gripper_rms')},
            block_length_m=summary([r['block_length_m'] for r in selected]))
        ref=l2['suites'][suite]
        out['l2_reference']=dict(n=ref['pairs'],clean=ref['clean']['default']['M3']['gripper']['all']['b_start_thresholds_m']['0.0']['fraction'],
            noisy=ref['noise']['gripper']['all']['b_noisy_start_thresholds_m']['0.0']['fraction'])
        if actual:
            out['exact']={key:float(np.mean([r[key]<0 for r in actual])) for key in ('clean','start','end','middle','legacy_noisy_start')}
            out['exact']['n']=len(actual)
            out['exact']['affected']=float(np.mean([min(r['start'],r['end'],r['middle'])<.02 for r in actual]))
            safe=[r for r in actual if min(r['start'],r['end'])>=0]
            out['exact']['safe_endpoints_n']=len(safe)
            out['exact']['middle_collision_given_safe_endpoints']=float(np.mean([r['middle']<0 for r in safe])) if safe else None
            out['exact']['new_negative_from_simplification']=float(np.mean([byid[r['id']]['start']<0 and r['start']>=0 for r in actual]))
            full=[r for r in actual if r['id'] in full_ids]
            out['full_exact']={key:float(np.mean([r[key]<0 for r in full])) for key in ('clean','start','end','middle','legacy_noisy_start')}
        result['suites'][suite]=out
    if rates:
        weights=np.asarray([l2['suites'][s]['pairs'] for s in SUITES]);weights=weights/weights.sum()
        result['reweighted_to_L2_suite_mix']=dict(clean=sum(w*result['suites'][s]['legacy_clean_fraction'] for w,s in zip(weights,SUITES)),
            noisy=sum(w*result['suites'][s]['exact']['legacy_noisy_start'] for w,s in zip(weights,SUITES)))
    if args.benchmark:
        bench=json.loads(Path(args.benchmark).read_text());result['benchmark']={k:v for k,v in bench.items() if k!='rows'}
        for label,sub in [('ALL',bench['rows']),('start_inside',[r for r in bench['rows'] if r['noisy_start']<0]),('start_outside',[r for r in bench['rows'] if r['noisy_start']>=0])]:
            result['benchmark'][label]=dict(n=len(sub),converged=float(np.mean([r['converged'] for r in sub])) if sub else None,
                status_counts={str(k):sum(r['status']==k for r in sub) for k in range(5)},
                iterations=summary([r['iterations'] for r in sub]),label_delta_rms=summary([r['label_delta_rms'] for r in sub]),
                path_minimum=summary([r['path_minimum'] for r in sub]),branch_energy_difference=summary([r['branch_energy_difference'] for r in sub]))
    result['uncompressed_cache_upper_bytes_270000_x8']=(17*8*(13+7)+2*8*13)*8*270000*8
    write_json(OUT/'summary.json',result)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
