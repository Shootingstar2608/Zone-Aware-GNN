#!/usr/bin/env python3
"""Measure five quality criteria by Node and source; never count imputation as observed."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.release_data import write_json,digest


def audit(frame, as_of, window_len=9):
    if frame.empty or window_len<1:
        raise ValueError('Provide non-empty data and a positive continuity window')
    frame=frame.copy()
    frame['time']=pd.to_datetime(frame.timestamp_utc,utc=True)
    if frame.duplicated(['node_id','time']).any():raise ValueError('Duplicate Node/time')
    as_of=pd.Timestamp(as_of)
    if as_of.tzinfo is None:raise ValueError('as_of must be timezone-aware')
    if frame.time.max()>as_of:raise ValueError('as_of cannot predate input')
    reports=[]
    for node,g in frame.groupby('node_id'):
        g=g.sort_values('time')
        grid=pd.date_range(frame.time.min(),frame.time.max(),freq='h')
        if not g.time.isin(grid).all():raise ValueError('Input cadence differs from hourly contract')
        expected=len(grid)
        obs=g.observation_status.eq('observed')
        observed=g[obs]
        numeric=['current_speed_kmh','free_flow_speed_kmh','current_travel_time_s',
                 'free_flow_travel_time_s','congestion_ratio','confidence']
        values=observed[numeric].apply(pd.to_numeric,errors='coerce')
        finite=np.isfinite(values.to_numpy())
        valid=finite.copy()
        bounds=[(0,150),(0,150),(0,10800),(0,10800),(0,100),(0,1)]
        for i,(lo,hi) in enumerate(bounds):
            v=values.iloc[:,i].to_numpy();valid[:,i]&=(v>=lo)&(v<=hi)
        has_ratio=finite[:,2]&finite[:,3]&finite[:,4]&(values.free_flow_travel_time_s.to_numpy()>0)
        expected_ratio=values.current_travel_time_s.to_numpy()[has_ratio]/values.free_flow_travel_time_s.to_numpy()[has_ratio]
        ratio_ok=np.isclose(values.congestion_ratio.to_numpy()[has_ratio],expected_ratio,rtol=1e-4,atol=1e-5)
        present=g.set_index('time').observation_status.reindex(grid).eq('observed').to_numpy()
        streak=longest=0
        for yes in present:
            streak=streak+1 if yes else 0;longest=max(longest,streak)
        windows=np.lib.stride_tricks.sliding_window_view(present,window_len) if len(present)>=window_len else np.empty((0,window_len),bool)
        latest=observed.time.max() if len(observed) else None
        # Failure counts here represent final canonical states, not actual API attempts/retries.
        reasons=g.missing_reason.fillna('').astype(str)
        error_cells=int(reasons.isin(['api_timeout','api_http_error','network_error','invalid_payload']).sum())
        retrieved=int(g.observation_status.isin(['observed','road_closed']).sum())
        provider=values.confidence.to_numpy()
        reports.append({'node_id':node,'source':'tomtom','expected_cells':expected,
            'completeness':{'observed':len(observed),'observed_coverage':len(observed)/expected,
                'imputed_input_cells':int(g.is_imputed.astype(str).str.lower().eq('true').sum()),
                'finite_observed_fields_ratio':float(finite.mean()) if finite.size else None},
            'validity':{'declared_range_pass_fraction':float(valid.mean()) if valid.size else None,
                'evaluated_numeric_fields':int(valid.size),'domain_note':'ratio ceiling 100 is a declared sanity bound, not a physical constant'},
            'consistency':{'ratio_definition':'travel/free-flow; 1=free-flow',
                'ratio_agreement':float(ratio_ok.mean()) if ratio_ok.size else None,
                'evaluated_rows':int(ratio_ok.size),'cross_source_traffic':'not_evaluated: no independent same-segment/time measurement'},
            'freshness':{'as_of_utc':as_of.isoformat(),'latest_observed_utc':latest.isoformat() if latest is not None else None,
                'age_hours':float((as_of-latest).total_seconds()/3600) if latest is not None else None,
                'cadence_minutes':60,'longest_observed_run_steps':longest,'continuity_window_steps':window_len,
                'complete_windows':int(windows.all(axis=1).sum()),'total_windows':len(windows)},
            'source_reliability':{'provider_confidence_ge_0_5':float((provider>=.5).mean()) if len(provider) else None,
                'retrieved_cells':retrieved,'final_error_cells':error_cells,
                'retrieval_success_proxy':retrieved/(retrieved+error_cells) if retrieved+error_cells else None,
                'note':'canonical-cell proxy excludes not_collected; not API-attempt success or independently measured accuracy'}})
    return reports


def main(args):
    started=time.perf_counter()
    frame=pd.read_csv(args.csv,keep_default_na=False)
    rows=audit(frame,args.as_of,args.window_len)
    args.out.mkdir(parents=True,exist_ok=True)
    flat=[]
    for r in rows:
        flat.append({'node_id':r['node_id'],'source':r['source'],
          **{criterion+'.'+k:v for criterion in ['completeness','validity','consistency','freshness','source_reliability']
             for k,v in r[criterion].items()}})
    pd.DataFrame(flat).to_csv(args.out/'node_quality_five_criteria.csv',index=False)
    source={'source':'tomtom','expected_cells':sum(r['expected_cells'] for r in rows),
      'observed_cells':sum(r['completeness']['observed'] for r in rows),
      'imputed_input_cells':sum(r['completeness']['imputed_input_cells'] for r in rows),
      'node_reports':len(rows),'five_criteria_per_node':True}
    elapsed=time.perf_counter()-started
    write_json(args.out/'node_quality_five_criteria.json',{
      'contract':'dacn-node-quality-v1','source_sha256':digest(args.csv),'nodes':rows,'source_summary':source,
      'batch_processing_seconds':elapsed,'processing_rows_per_second':len(frame)/elapsed,
      'timing_scope':'canonical CSV read + validation + five-criteria report generation; excludes API network',
      'overall_score':None,'note':'Report measured subcriteria and denominators; do not average unrelated quantities.'})
    static_path=getattr(args,'routes',None)
    if static_path is not None:
        routes=pd.read_csv(static_path,keep_default_na=False)
        expected_nodes=set(frame.node_id)
        pairs=list(zip(routes.origin_node_id,routes.destination_node_id))
        expected_pairs={(a,b) for a in expected_nodes for b in expected_nodes if a!=b}
        fields=routes[['distance_m','duration_s']].to_numpy(float)
        write_json(args.out/'quality_by_static_source.json',{
          'osrm':{
            'completeness':{'expected_od_pairs':len(expected_pairs),'unique_matching_pairs':len(set(pairs)&expected_pairs),
              'duplicate_pairs':len(pairs)-len(set(pairs))},
            'validity':{'positive_finite_numeric_fields':int((np.isfinite(fields)&(fields>0)).sum()),'evaluated_numeric_fields':int(fields.size)},
            'consistency':{'bundle_identity_evidence':'multisource_join.json','scope':'Node/OpenLR/registry identity; not traffic-value agreement'},
            'freshness':{'retrieved_at_utc':sorted(routes.osrm_retrieved_at_utc.unique().tolist()),
                         'map_extract_date':'not_evaluated: router does not expose map extract date'},
            'source_reliability':{'status':'not_evaluated','reason':'no independently verified route ground truth or provider confidence'},
            'source_sha256':digest(static_path)},
          'osm_legacy':{'status':'not_evaluated','reason':'legacy static artifact available, original map snapshot date unavailable; current Overpass collection unsuccessful'}})
    print(json.dumps(dict(source,batch_processing_seconds=elapsed)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,default=ROOT/'data/reference/hcm_real_historical_imputation_20261216/historical_reference.csv')
    p.add_argument('--as-of',default='2026-12-19T00:00:00+00:00')
    p.add_argument('--window-len',type=int,default=9)
    p.add_argument('--out',type=Path,default=ROOT/'docs/release_20261219')
    p.add_argument('--routes',type=Path,default=None,help='Optional OSRM table for a separate five-criteria source report')
    main(p.parse_args())
