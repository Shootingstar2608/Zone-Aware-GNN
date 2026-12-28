#!/usr/bin/env python3
"""Join frozen traffic series with registry and OSRM OD references by checked identities."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.release_data import Series, digest, write_json


def validate_routes(nodes, registry, routes):
    if registry.node_id.duplicated().any() or set(registry.node_id)!=set(nodes):
        raise ValueError('Registry must contain exactly one row for each series node')
    ids=registry.set_index('node_id').approved_openlr.to_dict()
    expected={(a,b) for a in nodes for b in nodes if a!=b}
    actual=list(zip(routes.origin_node_id,routes.destination_node_id))
    if set(actual)!=expected or len(actual)!=len(expected):
        raise ValueError('Missing or duplicate OD pairs')
    hashes=set(registry.registry_config_sha256)
    if len(hashes)!=1 or set(routes.registry_config_sha256)!=hashes:
        raise ValueError('Registry hash mismatch')
    for r in routes.itertuples():
        if r.origin_approved_openlr!=ids[r.origin_node_id] or r.destination_approved_openlr!=ids[r.destination_node_id]:
            raise ValueError('OD endpoint OpenLR mismatch')
    values=routes[['duration_s','distance_m']].to_numpy(float)
    if not np.isfinite(values).all() or (values<=0).any():
        raise ValueError('Invalid route duration/distance')


def build(args):
    series=Series.load(args.series)
    registry=pd.read_csv(args.registry,keep_default_na=False)
    routes=pd.read_csv(args.routes,keep_default_na=False)
    validate_routes(series.nodes,registry,routes)
    registry_hash=digest(args.registry)
    recorded=[h for p,h in series.metadata.get('source_hashes',{}).items()
              if Path(p).name=='static_nodes.csv']
    if recorded!=[registry_hash]:
        raise ValueError('Registry differs from the registry verified by the series adapter')
    args.out.mkdir(parents=True,exist_ok=True)
    registry=registry.set_index('node_id').loc[series.nodes].reset_index()
    registry['observed_cells']=series.observed.sum(axis=0)
    registry['imputed_input_candidates']=series.imputed.sum(axis=0)
    registry.to_csv(args.out/'nodes.csv',index=False)
    index={name:i for i,name in enumerate(series.nodes)}
    durations=np.zeros((len(index),len(index)),np.float32)
    for r in routes.itertuples():durations[index[r.origin_node_id],index[r.destination_node_id]]=r.duration_s
    scale=float(np.median(durations[durations>0]))
    weights=np.exp(-durations/scale);weights/=weights.sum(axis=1,keepdims=True)
    zone_status='not_evaluated: no OSM zone table supplied'
    extra={}
    zone_path=getattr(args,'zones',None)
    if zone_path is not None:
        zones=pd.read_csv(zone_path,keep_default_na=False)
        if zones.node_id.duplicated().any() or set(zones.node_id)!=set(series.nodes):
            raise ValueError('OSM zones must contain one row per Node')
        zones=zones.set_index('node_id').loc[series.nodes].reset_index()
        if (zones.approved_openlr.to_numpy()!=registry.approved_openlr.to_numpy()).any():
            raise ValueError('OSM zone OpenLR mismatch')
        if set(zones.registry_config_sha256)!=set(registry.registry_config_sha256):
            raise ValueError('OSM zone registry mismatch')
        columns=['commercial','residential','industrial','school','university','hospital','transport','park']
        labels=zones[columns].to_numpy(float)
        if not np.isin(labels,[0,1]).all():raise ValueError('Zone labels must be binary')
        extra['Z']=labels.astype(np.float32)
        zones.to_csv(args.out/'zones.csv',index=False)
        zone_status='measured: OSM zone identities and binary schema validated'
    np.savez_compressed(args.out/'routing_graph.npz',A=weights,nodes=np.asarray(series.nodes),**extra)
    manifest={
      'status':'passed','node_count':len(series.nodes),'directed_od_pairs':len(routes),
      'identity_join':'node_id plus endpoint OpenLR plus registry hash',
      'graph_definition':'row-normalized exp(-OSRM duration / median off-diagonal duration), self-loop=1 before normalization',
      'graph_scope':'OD routing reference, not observed road-segment adjacency; not used in completed forecasting runs',
      'osm_zone_status':zone_status,
      'series_sha256':digest(args.series/'series.npz'),
      'osrm_retrieved_at_utc':sorted(routes.osrm_retrieved_at_utc.unique().tolist()),
      'source_hashes':{str(p):digest(p) for p in [args.registry,args.routes,args.series/'series.npz']},
      'output_hashes':{p.name:digest(p) for p in [args.out/'nodes.csv',args.out/'routing_graph.npz']}}
    if zone_path is not None:
        manifest['source_hashes'][str(zone_path)]=digest(zone_path)
        manifest['output_hashes']['zones.csv']=digest(args.out/'zones.csv')
    write_json(args.out/'manifest.json',manifest)
    write_json(args.evidence,manifest)
    print(args.evidence)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--series',type=Path,default=ROOT/'data/release_private/dacn_20261219/hcm_real_reference/dataset')
    p.add_argument('--registry',type=Path,default=ROOT/'data/processed/hcm_real_tomtom_v2/static_nodes.csv')
    p.add_argument('--routes',type=Path,default=ROOT/'data/processed/hcm_real_tomtom_v2/static_20261219/osrm_od_reference.csv')
    p.add_argument('--zones',type=Path,default=None)
    p.add_argument('--out',type=Path,default=ROOT/'data/release_private/dacn_node_bundle')
    p.add_argument('--evidence',type=Path,default=ROOT/'docs/release_20261219/multisource_join.json')
    build(p.parse_args())
