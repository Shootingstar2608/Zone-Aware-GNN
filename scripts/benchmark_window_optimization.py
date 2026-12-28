#!/usr/bin/env python3
"""Measure original vs view-based windows in isolated processes after checking equality."""
from pathlib import Path
import argparse
import json
import resource
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from benchmark.release_data import Series,windows,write_json
from benchmark.observed_traffic import purged_splits
from scripts.optimized_release_windows import optimized_windows


def worker(args):
    s=Series.load(args.series)
    s.values=np.tile(s.values,(args.factor,1,1));s.reference=np.tile(s.reference,(args.factor,1,1))
    s.observed=np.tile(s.observed,(args.factor,1));s.imputed=np.tile(s.imputed,(args.factor,1))
    sp=purged_splits(len(s.values)-35,12,24)
    fn=windows if args.implementation=='original' else optimized_windows
    start=time.perf_counter();result=fn(s,sp,12,24);elapsed=time.perf_counter()-start
    print(json.dumps({'implementation':args.implementation,'factor':args.factor,'seconds':elapsed,
      'peak_process_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
      'X_owns_window_storage':bool(result[0].flags.owndata),'windows':len(result[0])}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--series',type=Path,default=ROOT/'data/release_private/dacn_20261219/hcm_sim_v2/dataset')
    p.add_argument('--out',type=Path,default=ROOT/'docs/release_20261219/window_optimization.json')
    p.add_argument('--worker',action='store_true');p.add_argument('--factor',type=int,default=1)
    p.add_argument('--implementation',choices=['original','optimized'],default='original')
    args=p.parse_args()
    if args.worker:worker(args)
    else:
        s=Series.load(args.series);sp=purged_splits(len(s.values)-35,12,24)
        old=windows(s,sp,12,24);new=optimized_windows(s,sp,12,24)
        for a,b in zip(old[:3],new[:3]):np.testing.assert_array_equal(a,b)
        assert old[3]==new[3]
        rows=[]
        for factor in (1,4):
            for implementation in ('original','optimized'):
                for repeat in range(3):
                    output=subprocess.check_output([sys.executable,__file__,'--worker','--series',str(args.series),
                        '--factor',str(factor),'--implementation',implementation],text=True)
                    rows.append(dict(json.loads(output),repeat=repeat))
        write_json(args.out,{'equivalence':'X/Y/mask/scaler exactly equal on frozen HCM-Sim input',
          'scope':'optional consumer only; completed model experiments retain original implementation',
          'runs':rows})
        print(args.out)
