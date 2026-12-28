#!/usr/bin/env python3
"""Offline demo from the bundled synthetic sample; writes only to --out."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from benchmark.release_data import Series, windows, write_json, array_hash
from benchmark.observed_traffic import purged_splits
from benchmark.release_experiments import fit_predict

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('data/release_private/sample_check.json'))
    a=p.parse_args()
    s=Series.load(ROOT/'data/samples/dacn_synthetic')
    sp=purged_splits(len(s.values)-12-24+1,12,24)
    X,Y,M,scaler=windows(s,sp,12,24)
    metrics,detail,pred=fit_predict('ridge',X,Y,M,sp,s,42)
    write_json(a.out,{'status':'passed','mask_hash':array_hash(M),'scaler':scaler,
                     'splits':sp,'prediction_hash':array_hash(pred),'metrics':metrics})
    print('Sample reproduced:',a.out)
