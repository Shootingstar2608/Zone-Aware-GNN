#!/usr/bin/env python3
"""Build and evaluate the reproducible DACN release; all paths are configurable."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from benchmark.release_data import (load_sim, load_reference, scenario, windows, write_json,
                                    digest, array_hash, Series)
from benchmark.release_experiments import fit_predict, summarize
from benchmark.observed_traffic import purged_splits


_write_json_direct = write_json


def write_json(path, value):
    """Keep the previous complete result intact if a process is interrupted."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    _write_json_direct(temporary, value)
    os.replace(temporary, path)


def write_table(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, path)


def git_metadata():
    """ZIP exports retain code hashes even when Git history is unavailable."""
    try:
        top = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT,
                                      stderr=subprocess.DEVNULL, text=True).strip()
        if Path(top).resolve() != ROOT.resolve():
            return {'git_commit': None, 'working_tree': 'Export outside original Git checkout; see source_hashes'}
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True)
        return {'git_commit': commit, 'working_tree': status}
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {'git_commit': None, 'working_tree': 'Git metadata unavailable; see source_hashes'}


def source_fingerprint():
    paths = sorted(set(ROOT.glob('benchmark/*.py')) | set(ROOT.glob('models/*.py')) |
                   set(ROOT.glob('utils/*.py')) | {Path(__file__).resolve()})
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def run(args):
    cfg = json.loads(args.config.read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get('threads', 2))
    sources = source_fingerprint()
    execution_path = out / 'execution.json'
    resume = getattr(args, 'resume', False)
    if resume:
        previous = json.loads(execution_path.read_text())
        if previous['config'] != cfg:
            raise ValueError('Resume requires identical experiment configuration')
        if previous['python'] != sys.version or previous['torch'] != torch.__version__:
            raise ValueError('Resume requires the same Python and torch runtime')
        # The runner can acquire resume support; every model/data/math source must match.
        changed = [p for p in set(previous['source_hashes']) | set(sources)
                   if sources.get(p) != previous['source_hashes'].get(p)
                   and p != 'scripts/run_dacn_release.py']
        if changed:
            raise ValueError(f'Resume rejected: numerical sources changed: {changed}')
        write_json(out / 'resume.json', {'original_execution': previous,
                   'current_source_hashes': sources,
                   'resumed_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    else:
        if execution_path.exists():
            raise ValueError('Output already exists; use --resume or select a new --out')
        write_json(execution_path, {'config': cfg, 'source_hashes': sources,
               **git_metadata(),
               'python': sys.version, 'torch': torch.__version__, 'device': 'cpu',
                   'created_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    rows = []
    for ds in cfg['datasets']:
        print('BUILD', ds['name'], flush=True)
        build_start = time.perf_counter()
        if ds['kind'] == 'synthetic':
            series = load_sim(ROOT / ds['csv'], ROOT / ds['graph'])
        else:
            series = load_reference(ROOT / ds['csv'], ROOT / ds['static'])
        series.save(out / ds['name'] / 'dataset')
        write_json(out / ds['name'] / 'build.json', {'seconds': time.perf_counter()-build_start,
                   'rows': int(series.observed.size), 'observed': int(series.observed.sum()),
                   'imputed_input_candidates': int(series.imputed.sum()),
                   'observed_coverage': float(series.observed.mean()),
                   'source_type': series.metadata['source_type']})
        for spec in ds['scenarios']:
            for severity in spec['levels']:
                for seed in cfg['seeds']:
                    data, splits, info = scenario(series, spec['name'], severity, seed, ds['t_in'], ds['t_out'])
                    keep = None
                    if spec['name'] == 'input_masking':
                        keep = np.random.default_rng(seed).random(data.observed.shape) >= severity
                    for use_ref in ds.get('reference_modes', [False]):
                        ident = f"{spec['name']}_{severity:g}_seed{seed}_ref{int(use_ref)}"
                        run_dir = out / ds['name'] / ident
                        X, Y, M, scaler = windows(data, splits, ds['t_in'], ds['t_out'], use_ref, keep)
                        support = {k: {'windows': len(ix), 'valid_targets': int(M[ix].sum()),
                                      'total_targets': int(M[ix].size)} for k, ix in splits.items()}
                        protocol = dict(info, scaler=scaler, support=support,
                                   t_in=ds['t_in'], t_out=ds['t_out'], use_reference=use_ref,
                                   target_mask_hash=array_hash(M),
                                   dataset_source_hashes=series.metadata['source_hashes'])
                        protocol_path = run_dir / 'protocol.json'
                        reuse = resume and protocol_path.exists()
                        if reuse and json.loads(protocol_path.read_text()) != protocol:
                            raise ValueError(f'Resume protocol mismatch: {protocol_path}')
                        write_json(protocol_path, protocol)
                        for model in ds['models']:
                            cache = run_dir / (model + '.json')
                            if reuse and cache.exists():
                                cached = json.loads(cache.read_text())
                                row = {k: v for k, v in cached.items() if k != 'detail'}
                                expected = dict(dataset=ds['name'], scenario=spec['name'], severity=severity,
                                                seed=seed, model=model, use_reference=use_ref)
                                if any(row.get(k) != v for k, v in expected.items()):
                                    raise ValueError(f'Resume result identity mismatch: {cache}')
                                if row['valid_targets'] != support['test']['valid_targets']:
                                    raise ValueError(f'Resume target support mismatch: {cache}')
                                metrics = row
                            else:
                                metrics, details, pred = fit_predict(model, X, Y, M, splits, data, seed,
                                    cfg['epochs'], cfg['patience'], cfg.get('batch_size', 128))
                                row = dict(dataset=ds['name'], scenario=spec['name'], severity=severity,
                                           seed=seed, model=model, use_reference=use_ref, **metrics)
                                write_json(cache, dict(row, detail=details))
                            rows.append(row)
                            write_table(out / 'runs.csv', rows)
                            print(ds['name'], ident, model, 'MAE', round(metrics['MAE'], 5),
                                  'seconds', round(metrics['seconds'], 2), flush=True)
    write_table(out / 'summary.csv', summarize(rows))
    write_json(out / 'completion.json', {'runs': len(rows), 'status': 'complete',
               'source_hashes_unchanged': sources == source_fingerprint(),
               'verified_source_hashes': sources})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/dacn_release.json')
    p.add_argument('--out', type=Path, default=ROOT / 'data/release_private/dacn_20261219')
    p.add_argument('--resume', action='store_true', help='Reuse results only with identical numerical sources and protocol')
    run(p.parse_args())
