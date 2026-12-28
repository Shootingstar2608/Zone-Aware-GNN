#!/usr/bin/env python3
"""Isolated process timing/RSS measurements; scaling copies are explicitly synthetic."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from benchmark.release_data import Series, windows, write_json
from benchmark.observed_traffic import purged_splits


def worker(args):
    s=Series.load(args.series)
    base_t,base_n=s.observed.shape
    started=time.perf_counter()
    s.values=np.tile(s.values,(args.time_factor,args.node_factor,1))
    s.reference=np.tile(s.reference,(args.time_factor,args.node_factor,1))
    s.observed=np.tile(s.observed,(args.time_factor,args.node_factor))
    s.imputed=np.tile(s.imputed,(args.time_factor,args.node_factor))
    s.nodes=[f'{name}_rep{j}' for j in range(args.node_factor) for name in s.nodes]
    s.timestamps=s.timestamps[0]+np.arange(len(s.values))*s.metadata['interval_min']*60
    sp=purged_splits(len(s.values)-36+1,12,24)
    X,Y,M,stats=windows(s,sp,12,24)
    elapsed=time.perf_counter()-started
    print(json.dumps({'time_factor':args.time_factor,'node_factor':args.node_factor,
        'snapshots':len(s.values),'nodes':len(s.nodes),'seconds':elapsed,
        'node_snapshots_per_second':int(s.observed.size)/elapsed,
        'peak_process_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        'output_arrays_mib':(X.nbytes+Y.nbytes+M.nbytes)/1024**2,
        'data_kind':'synthetic tiled HCM-Sim; not additional observations',
        'scope':'replication + splits + scaling + window materialization; excludes initial disk load'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--series',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('docs/release_20261219/performance.json'))
    p.add_argument('--worker',action='store_true')
    p.add_argument('--time-factor',type=int,default=1)
    p.add_argument('--node-factor',type=int,default=1)
    a=p.parse_args()
    if a.worker:worker(a)
    else:
        rows=[]
        for tf,nf in [(1,1),(2,1),(4,1),(1,2),(1,4)]:
            for repeat in range(3):
                text=subprocess.check_output([sys.executable,__file__,'--worker','--series',str(a.series),
                    '--time-factor',str(tf),'--node-factor',str(nf)],text=True)
                rows.append(dict(json.loads(text),repeat=repeat))
        write_json(a.out,{'runs':rows,'platform':sys.platform,
          'latency_definition':'offline batch wall-clock; not API/network collection latency',
          'memory_definition':'Linux process peak RSS includes interpreter and loaded series'})
        print(a.out)
