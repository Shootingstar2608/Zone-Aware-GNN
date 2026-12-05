"""Build cadence-aware masked windows and a readiness report, without training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.hcm_real_windows import build_windows, masked_metrics, FEATURES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--interval-min", type=int, default=60)
    p.add_argument("--t-in", type=int, default=6)
    p.add_argument("--t-out", type=int, default=3)
    p.add_argument("--min-confidence", type=float, default=.5)
    p.add_argument("--target", choices=FEATURES, default="congestion_ratio")
    args = p.parse_args()
    content = args.canonical.read_bytes()
    # Parse precisely the bytes fingerprinted below, even if another process rebuilds the file.
    rows = list(csv.DictReader(content.decode("utf-8").splitlines()))
    arrays, report = build_windows(rows, interval_min=args.interval_min, t_in=args.t_in,
                                    t_out=args.t_out, min_confidence=args.min_confidence, target=args.target)
    report["canonical_sha256"] = hashlib.sha256(content).hexdigest()
    report["min_confidence"] = args.min_confidence
    report["masked_persistence"] = {}
    if len(arrays["X"]):
        # Same information budget: last input timestep only; no hidden-value fallback.
        pred = np.broadcast_to(arrays["X"][:, :, -1, FEATURES.index(args.target), None], arrays["Y"].shape)
        available = arrays["Y_valid"] & arrays["X_observed"][:, :, -1, None]
        for name, indices in report["splits"].items():
            stats = masked_metrics(pred[indices], arrays["Y"][indices], available[indices])
            stats["target_support_before_baseline_availability"] = int(arrays["Y_valid"][indices].sum())
            report["masked_persistence"][name] = stats
    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact = args.out_dir / "masked_windows.npz"
    np.savez_compressed(artifact, **arrays)
    report["windows_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (args.out_dir / "readiness.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ["n_snapshots", "n_samples", "T_in", "T_out", "nodes_without_usable_traffic", "ready_for_masked_pilot", "split_support"]}, indent=2))
    return 0 if report["ready_for_masked_pilot"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
