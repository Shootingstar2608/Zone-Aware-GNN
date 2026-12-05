"""Read-only reproductions for the project audit; writes evidence JSON only."""
from pathlib import Path
import argparse
import json
import sys
import tempfile
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines import LSTMBaseline
from scripts.train import build_model, ABLATION_VARIANTS
from scripts.eval_non_iid import train_on_partition
from utils.history import unflatten_history, naive_forecast
from utils.eval_protocol import chronological_split, compute_metrics
from utils.benchmark_protocol import load_frozen_splits, sha256
from benchmark.partition_gen import assert_no_leakage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('/tmp/zone-aware-audit-20261129/code_findings.json'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    evidence = {}
    x = torch.tensor([[[[0.], [1.], [2.]], [[10.], [11.], [12.]]]])
    m = LSTMBaseline(2, 1, 1).eval()
    seen = []
    handle = m.lstm.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0].detach().tolist()))
    with torch.no_grad(): m(x)
    handle.remove()
    evidence['lstm_axes'] = {'actual': seen[0], 'expected': x.permute(0, 2, 1, 3).reshape(1, 3, 2).tolist()}
    meta = json.loads((ROOT/'data/processed/hcm_sim_v2/meta.json').read_text())
    data = torch.load(ROOT/'data/processed/hcm_sim_v2/graph_dataset.pt', weights_only=False)
    x = unflatten_history(data['X'], meta)
    splits = chronological_split(meta['S'], purge_gap=meta['T_in']+meta['T_out']-1)
    partition = {'partition_id': 'audit_all_observed', 'params': {'alpha': 1.},
                 'splits': dict(zip(['train', 'val', 'test'], splits)), 'stats': {}}
    runner = train_on_partition('persistence', meta, data, partition)
    expected = compute_metrics(naive_forecast('persistence', x, data['Y'], splits[0], splits[2], meta), data['Y'][splits[2]])
    evidence['noniid_persistence_units'] = {'all_inputs_observed': True, 'runner_MAE': runner['MAE'], 'raw_units_MAE': expected['MAE']}
    # A hidden node's labels must not affect mean-by-node predictions.
    hidden_partition = dict(partition, node_windows={str(v): list(range(meta['S'])) for v in range(meta['N']) if v != 0})
    original = train_on_partition('mean_by_node', meta, data, hidden_partition)
    modified_data = dict(data, Y=data['Y'].clone())
    modified_data['Y'][splits[0], 0] += 1000.
    modified = train_on_partition('mean_by_node', meta, modified_data, hidden_partition)
    evidence['hidden_label_access'] = {'hidden_node': 0, 'original_MAE': original['MAE'], 'MAE_after_adding_1000_to_hidden_train_labels': modified['MAE']}
    z = data['Z']; alt_z = torch.zeros_like(z)
    xs, a, t = x[:2], data['A'], data['time_labels'][:2]
    for variant in ['zone_concat','zone_weight','zone_full']:
        model = build_model(variant, meta, *ABLATION_VARIANTS[variant]).eval()
        with torch.no_grad(): diff = (model(xs,z,t,a)-model(xs,alt_z,t,a)).abs().max().item()
        evidence.setdefault('zone_dependence',{})[variant] = diff
    try:
        assert_no_leakage([0], [35], 35)
        accepted = True
    except ValueError: accepted = False
    evidence['partition_gap_boundary'] = {'validator_accepts_start_distance_35': accepted, 'window_width': 36, 'shared_raw_snapshot': 35}
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        dp, mp = ROOT/'data/processed/hcm_sim_v2/graph_dataset.pt', ROOT/'data/processed/hcm_sim_v2/meta.json'
        protocol = {'dataset_sha256':sha256(dp), 'meta_sha256':sha256(mp), 'purge_gap':35,
                    'splits':{'train':[0], 'validation':[35], 'test':[70]}}
        pp=temp/'protocol.json'; pp.write_text(json.dumps(protocol))
        try:
            load_frozen_splits(pp,dp,mp)
            evidence['frozen_gap_boundary_accepted'] = True
        except ValueError:
            evidence['frozen_gap_boundary_accepted'] = False
    # Seasonal naive has an actual prior-day lookup here, unlike the unit test's fallback-only samples.
    prediction=naive_forecast('seasonal_naive',x,data['Y'],splits[0],splits[2],meta)
    last_prior_target_offset=meta['T_out']-1-1440//meta['interval_min']
    evidence['seasonal_naive']={'MAE':compute_metrics(prediction,data['Y'][splits[2]])['MAE'],
                               'latest_used_timestamp_relative_to_first_forecast_step':last_prior_target_offset,
                               'causal_current_setting':last_prior_target_offset<0,
                               'neural_history_hours':meta['T_in']*meta['interval_min']/60,
                               'seasonal_lag_hours':24}
    evidence['actual_split_sizes']=list(map(len,splits))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(evidence,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
