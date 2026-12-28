"""Node interface and per-Node acceptance evidence invariants."""
from argparse import Namespace
import numpy as np
import pandas as pd
import pytest
from benchmark.release_data import Series,write_json,digest
from benchmark.node_interface import NodeDataInterface
from scripts.audit_dacn_nodes import audit


def sample(tmp_path):
    values=np.ones((48,2,2),np.float32)
    observed=np.ones((48,2),bool);observed[10:15,0]=False
    imputed=np.zeros((48,2),bool);imputed[10:13,0]=True
    s=Series(values,observed,values*5,imputed,1793404800+np.arange(48)*3600,
       ['a','b'],['ratio','speed'],np.eye(2),np.zeros((2,0)),
       {'contract':'dacn-series-v1','dataset':'fixture','source_type':'synthetic',
        'interval_min':60,'target':'ratio','source_hashes':{}})
    s.save(tmp_path/'series');return s,tmp_path/'series'


def test_node_interface_keeps_imputed_inputs_out_of_target_and_returns_copies(tmp_path):
    s,path=sample(tmp_path);api=NodeDataInterface(path)
    original=api.read('a');filled=api.read('a',use_reference=True)
    assert original['target_valid'].sum()==43
    assert filled['input_available'].sum()==46
    assert filled['input_imputed'].sum()==3
    np.testing.assert_array_equal(original['target'],filled['target'])
    assert np.isnan(filled['target'][10:15]).all()
    filled['values'][:]=99
    assert api.read('a',use_reference=True)['values'][10,0]==5
    assert api.describe('a')['source_type']=='synthetic'


def test_node_interface_utc_half_open_range_and_invalid_node(tmp_path):
    s,path=sample(tmp_path);api=NodeDataInterface(path)
    start=pd.Timestamp(s.timestamps[10],unit='s',tz='UTC')
    end=pd.Timestamp(s.timestamps[13],unit='s',tz='UTC')
    assert len(api.read('a',start,end)['target'])==3
    with pytest.raises(ValueError,match='timezone'):api.read('a','2026-11-01')
    with pytest.raises(KeyError):api.read('missing')


def test_node_interface_rejects_wrong_static_series(tmp_path):
    _,path=sample(tmp_path);bundle=tmp_path/'bundle';bundle.mkdir()
    write_json(bundle/'manifest.json',{'series_sha256':'wrong','output_hashes':{}})
    with pytest.raises(ValueError,match='different series'):NodeDataInterface(path,bundle)


def test_node_interface_rejects_bad_shape(tmp_path):
    s,path=sample(tmp_path);s.adjacency=np.eye(1);s.save(path)
    with pytest.raises(ValueError,match='adjacency'):NodeDataInterface(path)


def quality_frame():
    return pd.DataFrame([dict(node_id='a',timestamp_utc=f'2026-12-16T0{i}:00:00+00:00',
      observation_status='observed' if i!=1 else 'missing',is_imputed=i==1,
      current_speed_kmh=20,free_flow_speed_kmh=40,current_travel_time_s=200,
      free_flow_travel_time_s=100,congestion_ratio=2,confidence=.9,
      missing_reason='' if i!=1 else 'not_collected') for i in range(3)])


def test_node_quality_imputation_never_increases_observed_coverage():
    rows=audit(quality_frame(),'2026-12-17T00:00:00+00:00',window_len=2)
    r=rows[0]
    assert r['completeness']['observed_coverage']==2/3
    assert r['completeness']['imputed_input_cells']==1
    assert r['consistency']['ratio_agreement']==1
    assert r['freshness']['complete_windows']==0
    assert r['source_reliability']['retrieval_success_proxy']==1
    assert r['freshness']['age_hours']==22


def test_node_quality_rejects_duplicates_and_past_asof():
    frame=quality_frame()
    with pytest.raises(ValueError,match='Duplicate'):audit(pd.concat([frame,frame.iloc[:1]]),'2026-12-17T00:00Z')
    with pytest.raises(ValueError,match='predate'):audit(frame,'2026-12-15T00:00Z')


def test_node_quality_detects_ratio_inconsistency():
    frame=quality_frame();frame.loc[0,'congestion_ratio']=3
    assert audit(frame,'2026-12-17T00:00Z')[0]['consistency']['ratio_agreement']==.5


def test_bundle_checks_registry_against_series_and_node_interface_loads_it(tmp_path):
    from scripts.build_dacn_node_bundle import build
    s,path=sample(tmp_path)
    registry=tmp_path/'static_nodes.csv';routes=tmp_path/'routes.csv'
    reg=pd.DataFrame([{'node_id':n,'approved_openlr':n+'_id',
                      'registry_config_sha256':'hash','anchor_lat':10,'anchor_lon':106} for n in s.nodes])
    reg.to_csv(registry,index=False)
    pd.DataFrame([{'origin_node_id':a,'destination_node_id':b,'origin_approved_openlr':a+'_id',
       'destination_approved_openlr':b+'_id','registry_config_sha256':'hash','duration_s':100.,
       'distance_m':200.,'osrm_retrieved_at_utc':'2026-12-19T00:00:00+00:00'}
       for a,b in [('a','b'),('b','a')]]).to_csv(routes,index=False)
    s.metadata['source_hashes']={str(registry):digest(registry)};s.save(path)
    args=Namespace(series=path,registry=registry,routes=routes,zones=None,
                   out=tmp_path/'bundle',evidence=tmp_path/'join.json')
    build(args)
    api=NodeDataInterface(path,args.out)
    assert api.describe('a')['static']['approved_openlr']=='a_id'
    np.testing.assert_allclose(api.adjacency.sum(axis=1),1)
    reg.loc[0,'anchor_lat']=11;reg.to_csv(registry,index=False)
    with pytest.raises(ValueError,match='Registry differs'):build(args)
