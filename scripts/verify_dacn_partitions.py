#!/usr/bin/env python3
"""Regenerate release scenarios/splits/masks and measure their heterogeneity."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.release_data import Series,scenario,windows,array_hash,write_json,digest


def gini(values):
    a=np.sort(np.asarray(values,float))
    if a.sum()==0:return 0.
    n=len(a)
    return float((2*np.arange(1,n+1)-n-1)@a/(n*a.sum()))


def verify(args):
    rows=[]
    for folder in sorted(args.run.iterdir()):
        if not folder.is_dir() or not (folder/'dataset/series.json').exists():continue
        base=Series.load(folder/'dataset')
        for path in sorted(folder.glob('*/protocol.json')):
            saved=json.loads(path.read_text())
            t_in,t_out=saved['t_in'],saved['t_out']
            data,splits,info=scenario(base,saved['name'],saved['severity'],saved['seed'],t_in,t_out)
            for key,value in info.items():
                if saved.get(key)!=value:raise ValueError(f'Scenario mismatch: {path} {key}')
            keep=None
            if saved['name']=='input_masking':
                keep=np.random.default_rng(saved['seed']).random(data.observed.shape)>=saved['severity']
            X,Y,M,scaler=windows(data,splits,t_in,t_out,saved['use_reference'],keep)
            if scaler!=saved['scaler'] or array_hash(M)!=saved['target_mask_hash']:
                raise ValueError(f'Scaler or mask mismatch: {path}')
            for split,ix in splits.items():
                support=saved['support'][split]
                if (support['windows'],support['valid_targets'],support['total_targets'])!=(len(ix),int(M[ix].sum()),int(M[ix].size)):
                    raise ValueError(f'Support mismatch: {path}')
            end=splits['train'][-1]+t_in+t_out
            coverage=data.observed[:end].mean(axis=0)
            target_changed=np.abs(data.values[...,0]-base.values[...,0])>1e-6
            feature_changed=np.abs(data.values[...,2]-base.values[...,2])>1e-6
            row={'dataset':folder.name,'scenario':saved['name'],'severity':saved['severity'],
              'seed':saved['seed'],'use_reference':saved['use_reference'],
              'train_node_coverage_gini':gini(coverage),'train_node_coverage_min':float(coverage.min()),
              'train_node_coverage_max':float(coverage.max()),
              'target_changed_fraction':float(target_changed.mean()),
              'non_target_feature_changed_fraction':float(feature_changed.mean()),
              'input_unavailable_fraction':float((X[...,-2]<.5).mean()),
              'train_windows':len(splits['train']),'validation_windows':len(splits['validation']),
              'test_windows':len(splits['test']),'test_targets':int(M[splits['test']].sum()),
              'scenario_reproduced':True,'scaler_and_target_mask_reproduced':True,
              'protocol_sha256':digest(path)}
            rows.append(row)
    if not rows:raise ValueError('No release protocols found')
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out/'heterogeneity_measured.csv',index=False)
    write_json(args.out/'partition_reproduction.json',{'status':'passed','protocols':len(rows),
      'checks':['scenario numeric-array hashes','exact split indices','mask hash','train-only scaler','support denominators'],
      'scope':'regenerated from saved Series; no neural model retraining or network calls'})
    print(f'PASS: regenerated {len(rows)} protocols, numeric hashes, masks and scalers')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'data/release_private/dacn_20261219')
    p.add_argument('--out',type=Path,default=ROOT/'docs/release_20261219')
    verify(p.parse_args())
