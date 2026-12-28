"""Read-only Node-Agent data access with explicit input/target provenance.

This interface consumes a versioned Series and an optional checked static
bundle. Partitions and training remain consumer responsibilities.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark.release_data import Series, digest


class NodeDataInterface:
    def __init__(self, series_dir, static_bundle=None):
        self.series_dir=Path(series_dir)
        self.series=Series.load(self.series_dir)
        s=self.series
        if len(set(s.nodes))!=len(s.nodes) or len(s.timestamps)!=len(s.values):
            raise ValueError('Invalid Node IDs or timestamp length')
        if not np.all(np.diff(s.timestamps)==s.metadata['interval_min']*60):
            raise ValueError('Non-regular timestamp grid')
        if s.observed.shape!=s.values.shape[:2] or s.imputed.shape!=s.observed.shape:
            raise ValueError('Mask shapes differ from data')
        if s.values.shape!=s.reference.shape or s.values.shape[2]!=len(s.features):
            raise ValueError('Feature/reference shapes differ from schema')
        if (s.observed & s.imputed).any():
            raise ValueError('A cell cannot be both observed and imputed')
        if not np.isfinite(s.values[s.observed]).all() or not np.isfinite(s.reference[s.imputed]).all():
            raise ValueError('Available values must be finite')
        self.static={}
        self.adjacency=s.adjacency
        self.zones=s.zones
        if static_bundle is not None:
            folder=Path(static_bundle)
            manifest=json.loads((folder/'manifest.json').read_text())
            if manifest.get('series_sha256')!=digest(self.series_dir/'series.npz'):
                raise ValueError('Static bundle belongs to a different series')
            for name,expected in manifest['output_hashes'].items():
                if Path(name).name!=name or digest(folder/name)!=expected:
                    raise ValueError('Static bundle fingerprint mismatch')
            frame=pd.read_csv(folder/'nodes.csv',keep_default_na=False)
            if frame.node_id.duplicated().any() or set(frame.node_id)!=set(s.nodes):
                raise ValueError('Static Node IDs differ from series')
            self.static=frame.set_index('node_id').to_dict('index')
            with np.load(folder/'routing_graph.npz',allow_pickle=False) as graph:
                if graph['nodes'].tolist()!=s.nodes:
                    raise ValueError('Graph node order differs from series')
                self.adjacency=graph['A'].copy()
                if 'Z' in graph.files:self.zones=graph['Z'].copy()
        if self.adjacency.shape!=(len(s.nodes),len(s.nodes)):
            raise ValueError('Invalid adjacency shape')

    def nodes(self):
        return list(self.series.nodes)

    def describe(self, node_id):
        if node_id not in self.series.nodes:raise KeyError(node_id)
        return {'node_id':node_id,'source_type':self.series.metadata['source_type'],
                'interval_min':self.series.metadata['interval_min'],
                'features':list(self.series.features),'target':self.series.metadata['target'],
                'static':dict(self.static.get(node_id,{}))}

    def read(self, node_id, start=None, end=None, use_reference=False):
        """Return [start,end) UTC-aware rows. Caller cannot mutate the stored arrays."""
        s=self.series
        if node_id not in s.nodes:raise KeyError(node_id)
        node=s.nodes.index(node_id)
        def seconds(value):
            stamp=pd.Timestamp(value)
            if stamp.tzinfo is None:raise ValueError('Time bounds must be timezone-aware')
            return stamp.timestamp()
        lower=seconds(start) if start is not None else -np.inf
        upper=seconds(end) if end is not None else np.inf
        if lower>=upper:raise ValueError('Start must be earlier than end')
        times=(s.timestamps>=lower)&(s.timestamps<upper)
        obs=s.observed[times,node].copy()
        imp=(s.imputed[times,node]&~obs) if use_reference else np.zeros(obs.shape,bool)
        values=s.values[times,node].copy()
        values[imp]=s.reference[times,node][imp]
        values[~(obs|imp)]=np.nan
        target=s.values[times,node,0].copy();target[~obs]=np.nan
        return {'timestamp_utc_seconds':s.timestamps[times].copy(),
                'values':values,'input_available':obs|imp,'input_imputed':imp,
                'target':target,'target_valid':obs}
