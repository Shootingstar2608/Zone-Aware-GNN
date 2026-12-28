"""Release invariants: no leakage, observed-only labels, physical drift, provenance."""
import json
from pathlib import Path

import numpy as np
import pytest
from benchmark.release_data import Series, windows, scenario, load_reference, digest, write_json
from benchmark.observed_traffic import purged_splits
from benchmark.partition_gen import assert_no_leakage
from utils.benchmark_protocol import load_frozen_splits


def fixture_series():
    rng = np.random.default_rng(9)
    ratio = rng.uniform(1, 2, (400, 4)).astype(np.float32)
    values = np.stack([ratio, (ratio-1)*100, ratio*100, ratio], -1)
    return Series(values, np.ones((400, 4), bool), values.copy(), np.zeros((400, 4), bool),
                  1791133200 + np.arange(400)*3600, ['a','b','c','d'],
                  ['ratio','delay','travel','ff_ratio'], np.eye(4, dtype=np.float32),
                  np.zeros((4, 0), np.float32), {'source_type': 'synthetic', 'interval_min': 60})


def test_purge_rejects_shared_snapshot_and_accepts_disjoint_windows():
    with pytest.raises(ValueError):
        assert_no_leakage([0], [35], 35)
    assert_no_leakage([0], [36], 35)


def test_frozen_protocol_rejects_boundary_and_invalid_indices(tmp_path):
    data = tmp_path/'data'; data.write_bytes(b'example')
    meta = tmp_path/'meta.json'; write_json(meta, {'S': 200})
    p = tmp_path/'protocol.json'
    base = dict(dataset_sha256=digest(data), meta_sha256=digest(meta), T_in=12, T_out=24,
                purge_gap=35, splits={'train':[0], 'validation':[35], 'test':[100]})
    write_json(p, base)
    with pytest.raises(ValueError):load_frozen_splits(p, data, meta)
    base['splits']['validation']=[36]
    write_json(p, base)
    assert load_frozen_splits(p, data, meta)==([0],[36],[100])
    base['splits']['test']=[200]
    write_json(p, base)
    with pytest.raises(ValueError):load_frozen_splits(p, data, meta)


def test_reference_changes_inputs_but_never_targets_or_target_mask():
    s=fixture_series();s.observed[10:20,0]=False;s.imputed[10:20,0]=True
    s.reference[10:20,0]=30
    splits=purged_splits(392,6,3)
    x0,y0,m0,sc0=windows(s,splits,6,3,False)
    x1,y1,m1,sc1=windows(s,splits,6,3,True)
    np.testing.assert_array_equal(y0,y1)
    np.testing.assert_array_equal(m0,m1)
    assert not np.array_equal(x0,x1) and x1[..., -1].sum()>0
    assert np.isnan(y1[~m1]).all()


def test_scaler_and_training_windows_do_not_read_validation_or_test():
    s=fixture_series();sp=purged_splits(392,6,3)
    x,y,m,stats=windows(s,sp,6,3)
    other=s.copy();other.values[sp['validation'][0]:]=1e6
    xx,yy,mm,stats2=windows(other,sp,6,3)
    assert stats==stats2
    np.testing.assert_array_equal(x[sp['train']],xx[sp['train']])
    np.testing.assert_array_equal(y[sp['train']],yy[sp['train']])


def test_drift_is_reproducible_test_only_and_physically_consistent():
    s=fixture_series()
    out,sp,info=scenario(s,'concept_drift',.75,42,6,3)
    out2,_,info2=scenario(s,'concept_drift',.75,42,6,3)
    assert info==info2
    np.testing.assert_array_equal(out.values,out2.values)
    np.testing.assert_array_equal(out.values[:info['begin']],s.values[:info['begin']])
    assert info['begin'] >= sp['test'][0]+6
    assert np.max(out.values-s.values)>0
    np.testing.assert_allclose(out.values[...,2]/out.values[...,0],100,rtol=1e-5)
    np.testing.assert_allclose(out.values[...,1],out.values[...,2]-100,atol=3e-5)
    np.testing.assert_array_equal(out.observed,s.observed)


def test_quantity_masks_both_inputs_and_targets_without_changing_truth():
    s=fixture_series();out,sp,info=scenario(s,'quantity_skew',.9,42,6,3)
    np.testing.assert_array_equal(out.values,s.values)
    assert out.observed.sum()<s.observed.sum()
    X,Y,M,_=windows(out,sp,6,3)
    assert np.isnan(Y[~M]).all()
    assert (X[...,-2]==0).any()
    assert M[sp['test']].all()


def test_series_fingerprint_detects_modified_artifact(tmp_path):
    s=fixture_series();s.save(tmp_path)
    loaded=Series.load(tmp_path);np.testing.assert_array_equal(s.values,loaded.values)
    with (tmp_path/'series.npz').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError):Series.load(tmp_path)


def test_canonical_quality_does_not_mix_legacy_by_default(tmp_path):
    from benchmark.checkers.base import DataLoader
    p=tmp_path/'data/processed';p.mkdir(parents=True)
    (p/'graph_dataset.pt').write_bytes(b'not needed')
    assert not DataLoader(str(tmp_path), canonical_csv='canonical.csv').has_dataset
    assert DataLoader(str(tmp_path), canonical_csv='canonical.csv', include_pt=True).has_dataset


def test_training_ignores_hidden_labels_even_when_numerically_extreme():
    import torch
    from benchmark.release_experiments import fit_predict
    torch.set_num_threads(1)
    s=fixture_series();sp=purged_splits(392,6,3)
    s.observed[10:50,1]=False
    X,Y,M,_=windows(s,sp,6,3)
    poisoned=Y.copy(order="K");poisoned[~M]=1e12
    for name in ('mean_by_node','ridge','gru'):
        _,_,p=fit_predict(name,X,Y,M,sp,s,42,epochs=1)
        _,_,q=fit_predict(name,X,poisoned,M,sp,s,42,epochs=1)
        np.testing.assert_allclose(p,q,atol=1e-6,rtol=0)


def test_input_only_mask_preserves_evaluation_targets():
    s=fixture_series();sp=purged_splits(392,6,3)
    X,Y,M,_=windows(s,sp,6,3)
    keep=np.random.default_rng(7).random(s.observed.shape)>.5
    xx,yy,mm,_=windows(s,sp,6,3,input_keep=keep)
    np.testing.assert_array_equal(Y,yy);np.testing.assert_array_equal(M,mm)
    assert (xx[...,-2]==0).sum()>(X[...,-2]==0).sum()


def test_temporal_shift_keeps_future_test_and_changes_weekend_exposure():
    import pandas as pd
    s=fixture_series()
    # Extend to four weeks to ensure the fixed future test contains weekends.
    s.values=np.tile(s.values,(2,1,1));s.reference=s.values.copy()
    s.observed=np.tile(s.observed,(2,1));s.imputed=np.zeros_like(s.observed)
    s.timestamps=s.timestamps[0]+np.arange(len(s.values))*3600
    out,sp,info=scenario(s,'temporal_shift',1,42,6,3)
    assert max(sp['train'])+9<=min(sp['validation'])
    assert max(sp['validation'])+9<=min(sp['test'])
    dow=pd.to_datetime(s.timestamps,unit='s',utc=True).tz_convert('Asia/Ho_Chi_Minh').dayofweek
    assert all((dow[i+6:i+9]<5).all() for i in sp['train'])
    assert all((dow[i+6:i+9]>=5).all() for i in sp['test'])


def test_resume_reuses_only_matching_source_and_protocol(tmp_path, monkeypatch):
    from argparse import Namespace
    from scripts import run_dacn_release as runner
    s=fixture_series()
    s.metadata['source_hashes']={'fixture':'0'*64}
    monkeypatch.setattr(runner,'load_sim',lambda *a:s)
    monkeypatch.setattr(runner,'source_fingerprint',lambda:{'benchmark/example.py':'same'})
    calls=[]
    def fit(*a,**kw):
        calls.append(1)
        support=int(a[3][a[4]['test']].sum())
        return {'MAE':.2,'RMSE':.3,'WAPE':10.,'valid_targets':support,'seconds':1.}, {}, None
    monkeypatch.setattr(runner,'fit_predict',fit)
    config={'seeds':[42],'epochs':1,'patience':1,'datasets':[{
        'name':'fixture','kind':'synthetic','csv':'unused','graph':'unused',
        't_in':6,'t_out':3,'models':['mean_by_node'],
        'scenarios':[{'name':'iid','levels':[0]}]}]}
    path=tmp_path/'config.json';write_json(path,config)
    args=Namespace(config=path,out=tmp_path/'out',resume=False)
    runner.run(args);assert len(calls)==1
    args.resume=True;runner.run(args);assert len(calls)==1
    monkeypatch.setattr(runner,'source_fingerprint',lambda:{'benchmark/example.py':'changed'})
    with pytest.raises(ValueError,match='numerical sources'):runner.run(args)
    monkeypatch.setattr(runner,'source_fingerprint',lambda:{'benchmark/example.py':'same'})
    p=next((args.out/'fixture').glob('*/protocol.json'))
    d=json.loads(p.read_text());d['target_mask_hash']='changed';write_json(p,d)
    with pytest.raises(ValueError,match='protocol mismatch'):runner.run(args)


def test_multisource_join_rejects_wrong_segment_and_missing_od_pair():
    import pandas as pd
    from scripts.build_dacn_node_bundle import validate_routes
    reg=pd.DataFrame([{'node_id':n,'approved_openlr':n+'_id','registry_config_sha256':'hash'} for n in ['a','b']])
    routes=pd.DataFrame([{'origin_node_id':a,'destination_node_id':b,'origin_approved_openlr':a+'_id',
      'destination_approved_openlr':b+'_id','registry_config_sha256':'hash',
      'duration_s':100.,'distance_m':200.} for a,b in [('a','b'),('b','a')]])
    validate_routes(['a','b'],reg,routes)
    with pytest.raises(ValueError,match='OD pairs'):validate_routes(['a','b'],reg,routes.iloc[:1])
    routes.loc[0,'origin_approved_openlr']='wrong_segment'
    with pytest.raises(ValueError,match='OpenLR'):validate_routes(['a','b'],reg,routes)


@pytest.mark.parametrize('use_reference',[False,True])
def test_vectorized_windows_matches_masks_scaler_and_values_with_gaps(use_reference):
    from scripts.optimized_release_windows import optimized_windows
    s=fixture_series();s.observed[10:50,1]=False;s.imputed[10:50,1]=True
    s.reference[10:50,1]=25
    sp=purged_splits(392,6,3)
    keep=np.random.default_rng(10).random(s.observed.shape)>.2
    old=windows(s,sp,6,3,use_reference,keep)
    new=optimized_windows(s,sp,6,3,use_reference,keep)
    for a,b in zip(old[:3],new[:3]):np.testing.assert_array_equal(a,b)
    assert old[3]==new[3]
    assert not new[0].flags.writeable


def test_result_writes_keep_existing_file_if_serialization_fails(tmp_path):
    from scripts.run_dacn_release import write_json as atomic_write
    p=tmp_path/'result.json'
    atomic_write(p,{'MAE':.2})
    with pytest.raises(ValueError):atomic_write(p,{'MAE':float('nan')})
    assert json.loads(p.read_text())=={'MAE':.2}


def test_runner_handles_zip_checkout_without_git_metadata(monkeypatch):
    import subprocess
    from scripts import run_dacn_release as runner
    def absent(*a,**kw):raise subprocess.CalledProcessError(128,['git'])
    monkeypatch.setattr(runner.subprocess,'check_output',absent)
    assert runner.git_metadata()['git_commit'] is None
