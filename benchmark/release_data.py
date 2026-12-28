"""Versioned array interface for the DACN benchmark release.

X may contain historical imputations; Y always comes from source observations.
The CSV adapters preserve a regular time grid and reject duplicate identities.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from benchmark.observed_traffic import purged_splits


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


@dataclass
class Series:
    values: np.ndarray  # time,node,feature; target is feature zero
    observed: np.ndarray
    reference: np.ndarray
    imputed: np.ndarray
    timestamps: np.ndarray  # UTC unix seconds
    nodes: list
    features: list
    adjacency: np.ndarray
    zones: np.ndarray
    metadata: dict

    def copy(self):
        return replace(self, values=self.values.copy(), observed=self.observed.copy(),
                       reference=self.reference.copy(), imputed=self.imputed.copy(),
                       metadata=dict(self.metadata))

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / 'series.npz', values=self.values, observed=self.observed,
                            reference=self.reference, imputed=self.imputed, timestamps=self.timestamps,
                            adjacency=self.adjacency, zones=self.zones)
        write_json(directory / 'series.json', dict(self.metadata, nodes=self.nodes, features=self.features,
                   array_sha256=digest(directory / 'series.npz')))

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        meta = json.loads((directory / 'series.json').read_text())
        if digest(directory / 'series.npz') != meta.pop('array_sha256'):
            raise ValueError('Series fingerprint mismatch')
        with np.load(directory / 'series.npz', allow_pickle=False) as a:
            return cls(**{k: a[k] for k in a.files}, nodes=meta.pop('nodes'),
                       features=meta.pop('features'), metadata=meta)


def load_sim(csv_path, graph_path):
    import torch
    csv_path, graph_path = Path(csv_path), Path(graph_path)
    provenance = json.loads(csv_path.with_suffix('.meta.json').read_text())
    if provenance.get('data_source') != 'synthetic':
        raise ValueError('HCM-Sim adapter requires explicit synthetic provenance')
    graph = torch.load(graph_path, weights_only=False, map_location='cpu')
    nodes = list(graph['nodes'])
    cols = ['timestamp', 'src_name', 'congestion_ratio', 'traffic_delay_s', 'travel_time_s', 'free_flow_time_s']
    df = pd.read_csv(csv_path, usecols=cols)
    df['ff_ratio'] = df.travel_time_s / df.free_flow_time_s
    features = ['congestion_ratio', 'traffic_delay_s', 'travel_time_s', 'ff_ratio']
    grouped = df.groupby(['timestamp', 'src_name'])[features + ['free_flow_time_s']].mean()
    # Release contract: ratio of aggregated travel times, not mean of OD ratios.
    grouped['congestion_ratio'] = grouped.travel_time_s / grouped.free_flow_time_s
    grouped['ff_ratio'] = grouped.congestion_ratio
    grouped['traffic_delay_s'] = (grouped.travel_time_s - grouped.free_flow_time_s).clip(lower=0)
    stamps = sorted(df.timestamp.unique())
    index = pd.MultiIndex.from_product([stamps, nodes], names=['timestamp', 'src_name'])
    values = grouped[features].reindex(index).to_numpy(dtype=np.float32).reshape(len(stamps), len(nodes), 4)
    if not np.isfinite(values).all():
        raise ValueError('Synthetic source has missing or invalid node observations')
    times = pd.DatetimeIndex(stamps).tz_localize('Asia/Ho_Chi_Minh').tz_convert('UTC').as_unit('ns').asi8 // 10**9
    if not np.all(np.diff(times) == provenance['interval_min'] * 60):
        raise ValueError('Synthetic input must have a regular time grid')
    return Series(values, np.ones(values.shape[:2], bool), values.copy(),
                  np.zeros(values.shape[:2], bool), times, nodes, features,
                  graph['A'].numpy(), graph['Z'].numpy(),
                  {'contract': 'dacn-series-v1', 'dataset': 'hcm_sim_v2', 'source_type': 'synthetic',
                   'interval_min': provenance['interval_min'], 'target': 'congestion_ratio',
                   'target_definition': 'mean outgoing travel time / mean outgoing free-flow time; 1 means free-flow',
                   'aggregation_note': 'New release aggregation; do not directly reuse legacy mean-of-ratios results',
                   'source_hashes': {str(csv_path): digest(csv_path), str(graph_path): digest(graph_path)}})


def load_reference(path, static_path=None):
    path = Path(path)
    manifest = json.loads(path.with_name('manifest.json').read_text())
    if digest(path) != manifest['output_sha256']:
        raise ValueError('Historical reference CSV hash mismatch')
    df = pd.read_csv(path, keep_default_na=False)
    if len(df.registry_config_sha256.unique()) != 1 or len(df.dataset_version.unique()) != 1:
        raise ValueError('Do not mix registry or dataset versions')
    if df.groupby('node_id').approved_openlr.nunique().max() != 1:
        raise ValueError('Segment identity changes within a node')
    df['time'] = pd.to_datetime(df.timestamp_utc, utc=True)
    if df.duplicated(['time', 'node_id']).any():
        raise ValueError('Duplicate timestamp/node')
    times = pd.date_range(df.time.min(), df.time.max(), freq='h')
    if not df.time.isin(times).all():
        raise ValueError('Reference adapter requires hourly timestamps')
    nodes = sorted(df.node_id.unique())
    grid = df.set_index(['time', 'node_id']).reindex(pd.MultiIndex.from_product([times, nodes]))
    features = ['congestion_ratio', 'current_speed_kmh', 'current_travel_time_s', 'free_flow_speed_kmh']
    shape = (len(times), len(nodes))
    values = grid[features].apply(pd.to_numeric, errors='coerce').to_numpy(np.float32).reshape(*shape, 4)
    reference = grid[['reference_' + f for f in features]].apply(pd.to_numeric, errors='coerce').to_numpy(np.float32).reshape(*shape, 4)
    observed = (grid.observation_status.eq('observed') &
                (pd.to_numeric(grid.confidence, errors='coerce') >= .5)).to_numpy(copy=True).reshape(shape)
    observed &= np.isfinite(values).all(axis=-1)
    imputed = grid.is_imputed.astype(str).str.lower().eq('true').to_numpy().reshape(shape)
    if (imputed & observed).any() or not np.isfinite(reference[imputed]).all():
        raise ValueError('Invalid imputation mask or values')
    for row in df[df.is_imputed.astype(str).str.lower().eq('true')].itertuples():
        donor = pd.Timestamp(row.donor_timestamp_utc).tz_convert('Asia/Ho_Chi_Minh')
        target = pd.Timestamp(row.timestamp_utc).tz_convert('Asia/Ho_Chi_Minh')
        if donor >= times[0] or (donor.dayofweek, donor.hour) != (target.dayofweek, target.hour):
            raise ValueError('Historical donor is not prior to dataset or calendar match failed')
    provenance = {str(path): digest(path), str(path.with_name('manifest.json')): digest(path.with_name('manifest.json'))}
    static_status = 'not_evaluated'
    if static_path:
        static = pd.read_csv(static_path, keep_default_na=False).set_index('node_id')
        for node in nodes:
            rows = df[df.node_id.eq(node)]
            if node not in static.index or static.loc[node, 'approved_openlr'] != rows.iloc[0].approved_openlr:
                raise ValueError('Static metadata and observed segment identity mismatch')
        provenance[str(static_path)] = digest(static_path)
        static_status = 'node/OpenLR identity matched; no claim of independent traffic consistency'
    return Series(np.nan_to_num(values), observed, np.nan_to_num(reference), imputed,
                  times.as_unit('ns').asi8 // 10**9, nodes, features, np.eye(len(nodes), dtype=np.float32),
                  np.zeros((len(nodes), 0), np.float32),
                  {'contract': 'dacn-series-v1', 'dataset': 'hcm_real_reference',
                   'source_type': 'observed_with_historical_input_imputation', 'interval_min': 60,
                   'target': 'congestion_ratio', 'target_definition': 'travel time / free-flow time; 1 means free-flow',
                   'source_hashes': provenance, 'static_identity_check': static_status,
                   'adjacency': 'identity only; graph baselines are not evaluated on this dataset'})


def scenario(series, name, severity, seed, t_in, t_out):
    """Controlled scenarios on the synthetic series; changes and masks are fingerprinted."""
    out = series.copy()
    rng = np.random.default_rng(seed)
    splits = purged_splits(len(series.values) - t_in - t_out + 1, t_in, t_out)
    train_end = splits['train'][-1] + t_in + t_out
    n = len(series.nodes)
    info = {'name': name, 'severity': severity, 'seed': seed}
    if name == 'quantity_skew':
        # Node-dependent availability removes both inputs and labels on a raw-time grid.
        probabilities = np.linspace(1 - severity, 1, n)[rng.permutation(n)]
        keep = rng.random((train_end, n)) < probabilities
        out.observed[:train_end] &= keep
        info.update(availability_by_node=keep.mean(axis=0).tolist())
    elif name == 'feature_skew':
        # Sensor calibration shift in a non-target feature, fixed across all splits.
        nodes = rng.choice(n, max(1, n // 2), replace=False)
        out.values[:, nodes, 2] *= 1 + severity
        info.update(nodes=nodes.tolist(), feature=series.features[2],
                    interpretation='sensor calibration feature shift; target unchanged')
    elif name == 'input_masking':
        # Separate input-only availability is recorded below; target support stays fixed.
        info['input_keep_hash'] = array_hash(rng.random(series.observed.shape) >= severity)
    elif name == 'temporal_shift':
        local = pd.to_datetime(series.timestamps, unit='s', utc=True).tz_convert('Asia/Ho_Chi_Minh')
        weekend = np.asarray(local.dayofweek >= 5)
        for split in ('train', 'validation'):
            splits[split] = [i for i in splits[split]
                             if not weekend[i+t_in:i+t_in+t_out].any() or rng.random() >= severity]
        splits['test'] = [i for i in splits['test'] if weekend[i+t_in:i+t_in+t_out].all()]
        if not all(splits.values()):
            raise ValueError('Temporal scenario has insufficient weekday/weekend support')
        info['interpretation'] = 'Reduce weekend exposure in train/validation; evaluate future weekends'
    elif name == 'concept_drift':
        if series.metadata['source_type'] != 'synthetic':
            raise ValueError('Never inject drift into observed ground truth')
        begin = splits['test'][0] + t_in
        available = len(out.values) - begin
        length = min(96, available // 2)
        ramp = max(1, length // 4)
        profile = np.r_[np.linspace(1, 1+severity, ramp, endpoint=False),
                        np.full(length-2*ramp, 1+severity), np.linspace(1+severity, 1, ramp)]
        chosen = np.sort(rng.choice(n, max(1, n // 3), replace=False))
        ix = np.ix_(np.arange(begin, begin+length), chosen)
        old = out.values[ix].copy()
        factor = profile[:, None]
        out.values[ix[0], ix[1], 0] = old[..., 0] * factor
        out.values[ix[0], ix[1], 2] = old[..., 2] * factor
        out.values[ix[0], ix[1], 3] = old[..., 3] * factor
        free_flow = old[..., 2] / old[..., 3]
        out.values[ix[0], ix[1], 1] = np.maximum(old[..., 2] * factor - free_flow, 0)
        info.update(begin=begin, end=begin+length, nodes=chosen.tolist(), profile=profile.tolist(),
                    interpretation='Controlled incident mechanism shift; not a claim of every type of concept drift')
    elif name != 'iid':
        raise ValueError(name)
    info.update(values_hash=array_hash(out.values), observed_hash=array_hash(out.observed), splits=splits)
    return out, splits, info


def windows(series, splits, t_in, t_out, use_reference=False, input_keep=None):
    """Fit input scaling on unique training-input timestamps only."""
    raw = series.values.copy()
    available = series.observed.copy()
    imputed = np.zeros_like(available)
    if use_reference:
        imputed = series.imputed & ~available
        raw[imputed] = series.reference[imputed]
        available |= imputed
    if input_keep is not None:
        available &= input_keep
        imputed &= input_keep
    train_times = np.unique(np.concatenate([np.arange(i, i+t_in) for i in splits['train']]))
    fit = raw[train_times][available[train_times]]
    if not len(fit):
        raise ValueError('No available training inputs')
    mean, std = fit.mean(axis=0), np.maximum(fit.std(axis=0), 1e-6)
    normal = np.where(available[..., None], (raw-mean)/std, 0).astype(np.float32)
    features = np.concatenate([normal, available[..., None], imputed[..., None]], axis=-1).astype(np.float32)
    samples = len(raw)-t_in-t_out+1
    X = np.stack([features[i:i+t_in].transpose(1, 0, 2) for i in range(samples)])
    Y = np.stack([series.values[i+t_in:i+t_in+t_out, :, 0].T for i in range(samples)])
    M = np.stack([series.observed[i+t_in:i+t_in+t_out].T for i in range(samples)])
    Y[~M] = np.nan
    return X, Y, M, {'mean': mean.tolist(), 'std': std.tolist(),
                     'train_input_timestamps_hash': array_hash(train_times),
                     'available_hash': array_hash(available), 'input_imputed_hash': array_hash(imputed)}
