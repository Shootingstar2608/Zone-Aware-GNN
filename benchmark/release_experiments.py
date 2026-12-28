"""Masked training and comparable-support metrics for the DACN release."""
from __future__ import annotations

import copy
import time
import numpy as np
import torch
from torch import nn
from benchmark.hcm_real_windows import masked_metrics


class NodeGRU(nn.Module):
    def __init__(self, features, horizon, hidden=16):
        super().__init__()
        self.gru = nn.GRU(features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x, Z=None, time_idx=None, A_static=None):
        b, n, t, f = x.shape
        _, h = self.gru(x.reshape(b*n, t, f))
        return self.head(h[-1]).reshape(b, n, -1)


def fit_predict(name, X, Y, M, splits, series, seed, epochs=30, patience=5, batch_size=128):
    """No target imputation. All models score on the same observed-target support."""
    started = time.perf_counter()
    tr, va, te = (np.array(splits[k], dtype=int) for k in ('train', 'validation', 'test'))
    train_valid = M[tr]
    if not train_valid.any() or not M[va].any() or not M[te].any():
        raise ValueError('Train, validation and test all require observed targets')
    counts = train_valid.sum(axis=(0, 2))
    mean = np.nansum(np.where(train_valid, Y[tr], np.nan), axis=(0, 2)) / np.maximum(counts, 1)
    global_mean = float(Y[tr][train_valid].mean())
    mean[counts == 0] = global_mean
    fallback = np.broadcast_to(mean[None, :, None], (len(te), len(mean), Y.shape[-1])).copy()
    info = {'epochs_run': 0, 'best_epoch': None, 'validation_MAE': None,
            'nodes_without_training_labels': np.flatnonzero(counts == 0).tolist()}
    if name == 'mean_by_node':
        pred = fallback
    elif name == 'persistence':
        # Last available input (original units), else train-only node mean.
        pred = fallback
        t_in = X.shape[2]
        has_reference = X[..., -1].any()
        raw = series.values.copy()
        available = series.observed.copy()
        if has_reference:
            raw[series.imputed] = series.reference[series.imputed]
            available |= series.imputed
        used = 0
        for j, start in enumerate(te):
            for node in range(len(mean)):
                # Respect input-only masks as well as original missingness.
                ok = np.flatnonzero(X[start, node, :, -2] > .5)
                if len(ok):
                    pred[j, node] = raw[start+ok[-1], node, 0]
                    used += 1
        info['fallback_node_windows'] = len(te)*len(mean) - used
        info['policy'] = 'latest available input; train-only node mean fallback'
    elif name == 'ridge':
        pred = fallback
        # Independent direct linear forecasts, alpha=1 fixed without test tuning.
        for node in range(len(mean)):
            features = X[:, node].reshape(len(X), -1).astype(np.float64)
            features = np.c_[features, np.ones(len(X))]
            penalty = np.eye(features.shape[1]); penalty[-1, -1] = 0
            for h in range(Y.shape[2]):
                use = tr[M[tr, node, h]]
                if not len(use):
                    continue
                a, y = features[use], Y[use, node, h]
                coef = np.linalg.solve(a.T @ a + penalty, a.T @ y)
                pred[:, node, h] = features[te] @ coef
    else:
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        if name == 'gru':
            model = NodeGRU(X.shape[-1], Y.shape[-1])
        elif name == 'gcn_gru':
            from models.baselines import GCNGRUBaseline
            model = GCNGRUBaseline(X.shape[1], X.shape[-1], Y.shape[-1], hidden_dim=16)
        elif name == 'lstm':
            from models.baselines import LSTMBaseline
            model = LSTMBaseline(X.shape[1], X.shape[-1], Y.shape[-1], hidden_dim=32, num_layers=1)
        else:
            raise ValueError(name)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        tx, ty, tm = torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)
        adjacency = torch.from_numpy(series.adjacency.astype(np.float32))
        ym = float(Y[tr][M[tr]].mean()); ys = max(float(Y[tr][M[tr]].std()), .01)
        rng = np.random.default_rng(seed)
        best, best_state, stale = float('inf'), None, 0
        for epoch in range(epochs):
            model.train()
            shuffled = rng.permutation(tr)
            for begin in range(0, len(shuffled), batch_size):
                indices = shuffled[begin:begin+batch_size]
                valid = tm[indices]
                if not valid.any():
                    continue
                optimizer.zero_grad()
                prediction = model(tx[indices], A_static=adjacency)
                loss = ((prediction[valid] - (ty[indices][valid]-ym)/ys)**2).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                vp = torch.cat([model(tx[va[b:b+batch_size]], A_static=adjacency)
                                for b in range(0, len(va), batch_size)]) * ys + ym
                score = float(torch.abs(vp[tm[va]]-ty[va][tm[va]]).mean())
            info['epochs_run'] = epoch+1
            if score < best - 1e-6:
                best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
                info.update(best_epoch=epoch+1, validation_MAE=score)
            else:
                stale += 1
            if stale >= patience:
                break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(tx[te[b:b+batch_size]], A_static=adjacency)
                              for b in range(0, len(te), batch_size)]).numpy()*ys+ym
        info['parameters'] = sum(p.numel() for p in model.parameters())
    info['seconds'] = time.perf_counter()-started
    metric = masked_metrics(pred, Y[te], M[te])
    detail = {'by_node': {}, 'by_horizon': {}}
    for n, node in enumerate(series.nodes):
        detail['by_node'][node] = masked_metrics(pred[:, n], Y[te, n], M[te, n])
    for h in range(Y.shape[-1]):
        detail['by_horizon'][str(h+1)] = masked_metrics(pred[..., h], Y[te, :, h], M[te, :, h])
    return dict(metric, **info), detail, pred


def summarize(rows):
    from scipy.stats import t
    import pandas as pd
    frame = pd.DataFrame(rows)
    output = []
    for keys, group in frame.groupby(['dataset', 'scenario', 'severity', 'model', 'use_reference']):
        d = dict(zip(['dataset', 'scenario', 'severity', 'model', 'use_reference'], keys))
        d['n_seeds'] = len(group)
        for metric in ('MAE', 'RMSE', 'WAPE'):
            x = group[metric].dropna().to_numpy(float)
            mean = float(x.mean()) if len(x) else None
            std = float(x.std(ddof=1)) if len(x)>1 else None
            half = float(t.ppf(.975, len(x)-1)*std/np.sqrt(len(x))) if len(x)>1 else None
            d.update({metric+'_mean': mean, metric+'_std': std,
                      metric+'_ci_low': mean-half if half is not None else None,
                      metric+'_ci_high': mean+half if half is not None else None})
        output.append(d)
    return output
