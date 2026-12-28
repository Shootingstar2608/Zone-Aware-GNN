"""Optional vectorized consumer with the same numerical contract as release_data.windows.

Kept separate from the frozen experiment implementation. Enable in downstream
consumers after verifying equivalence on their dataset; main release results
use the original implementation recorded in execution.json.
"""
from __future__ import annotations
import numpy as np
from benchmark.release_data import array_hash


def optimized_windows(series, splits, t_in, t_out, use_reference=False, input_keep=None):
    raw=series.values.copy()
    available=series.observed.copy()
    imputed=np.zeros_like(available)
    if use_reference:
        imputed=series.imputed & ~available
        raw[imputed]=series.reference[imputed]
        available |= imputed
    if input_keep is not None:
        available &= input_keep
        imputed &= input_keep
    training=np.zeros(len(raw),bool)
    for i in splits['train']:training[i:i+t_in]=True
    train_times=np.flatnonzero(training)
    fit=raw[train_times][available[train_times]]
    if not len(fit):raise ValueError('No available training inputs')
    mean,std=fit.mean(axis=0),np.maximum(fit.std(axis=0),1e-6)
    normal=np.where(available[...,None],(raw-mean)/std,0).astype(np.float32)
    features=np.concatenate([normal,available[...,None],imputed[...,None]],axis=-1).astype(np.float32)
    samples=len(raw)-t_in-t_out+1
    # Views avoid constructing one Python object for every overlapping window.
    X=np.lib.stride_tricks.sliding_window_view(features,t_in,axis=0)[:samples].transpose(0,1,3,2)
    Y=np.lib.stride_tricks.sliding_window_view(series.values[...,0],t_out,axis=0)[t_in:t_in+samples].copy()
    M=np.lib.stride_tricks.sliding_window_view(series.observed,t_out,axis=0)[t_in:t_in+samples]
    Y[~M]=np.nan
    return X,Y,M,{'mean':mean.tolist(),'std':std.tolist(),
        'train_input_timestamps_hash':array_hash(train_times),
        'available_hash':array_hash(available),'input_imputed_hash':array_hash(imputed)}
