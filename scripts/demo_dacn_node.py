#!/usr/bin/env python3
"""Offline example of a Node-Agent consuming the bundled synthetic data."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.node_interface import NodeDataInterface
from benchmark.release_data import write_json


def demo(args):
    start=time.perf_counter();api=NodeDataInterface(args.series,args.bundle)
    load_seconds=time.perf_counter()-start
    node=args.node or api.nodes()[0]
    metadata=api.describe(node)
    # Only counts/latencies leave this demo, not any private traffic values.
    latencies=[]
    for _ in range(100):
        begin=time.perf_counter();data=api.read(node,use_reference=True)
        latencies.append(time.perf_counter()-begin)
    result={'status':'passed','node_id':node,'nodes':len(api.nodes()),
      'source_type':metadata['source_type'],'rows':len(data['target']),
      'observed_targets':int(data['target_valid'].sum()),
      'imputed_inputs':int(data['input_imputed'].sum()),
      'input_available':int(data['input_available'].sum()),
      'all_unobserved_targets_nan':bool(np.isnan(data['target'][~data['target_valid']]).all()),
      'load_seconds':load_seconds,'node_read_median_seconds':float(np.median(latencies)),
      'node_read_p95_seconds':float(np.quantile(latencies,.95)),
      'timing_scope':'local file load plus in-process Node data access; no network/API latency'}
    if args.out:write_json(args.out,result)
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--series',type=Path,default=ROOT/'data/samples/dacn_synthetic')
    p.add_argument('--bundle',type=Path,default=None)
    p.add_argument('--node',default=None)
    p.add_argument('--out',type=Path,default=None)
    demo(p.parse_args())
