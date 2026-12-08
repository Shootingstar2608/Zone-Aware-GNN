"""Validate external METR-LA, freeze lazy-window splits and evaluate persistence."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.observed_traffic import ObservedTrafficWindows, purged_splits


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def persistence(values, indices, t_in, t_out):
    count = total = 0
    absolute = squared = denominator = 0.
    horizons = {str(step): {"n": 0, "abs": 0.} for step in (3, 6, 12) if step <= t_out}
    for offset in range(0, len(indices), 256):
        batch = np.array(indices[offset:offset+256])
        y = values[batch[:, None]+t_in+np.arange(t_out), :, 0].transpose(0, 2, 1)
        last = values[batch+t_in-1, :, 0][:, :, None]
        valid = np.isfinite(y) & (y > 0) & np.isfinite(last) & (last > 0)
        error = np.abs(last-y)
        scored = error[valid]
        absolute += float(scored.sum())
        squared += float((scored**2).sum())
        denominator += float(y[valid].sum())
        count += int(valid.sum())
        total += valid.size
        for step, result in horizons.items():
            mask = valid[:, :, int(step)-1]
            result["n"] += int(mask.sum())
            result["abs"] += float(error[:, :, int(step)-1][mask].sum())
    return {"valid_targets": count, "possible_targets": total,
            "MAE": absolute/count if count else None, "RMSE": (squared/count)**.5 if count else None,
            "WAPE": absolute/denominator*100 if denominator else None,
            "horizon_MAE": {str(int(step)*5)+"min": result["abs"]/result["n"] if result["n"] else None for step, result in horizons.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT/"data/raw/metr_la")
    parser.add_argument("--out-dir", type=Path, default=ROOT/"data/processed/metr_la")
    parser.add_argument("--t-in", type=int, default=12)
    parser.add_argument("--t-out", type=int, default=12)
    args = parser.parse_args()
    values_path, adjacency_path = args.raw_dir/"node_values.npy", args.raw_dir/"adj_mat.npy"
    values = np.load(values_path, mmap_mode="r", allow_pickle=False)
    A = np.load(adjacency_path, allow_pickle=False)
    if values.ndim != 3 or values.shape[2] != 2 or A.shape != (values.shape[1], values.shape[1]):
        raise ValueError("Raw array shapes do not match the distributed METR-LA contract")
    if not np.isfinite(A).all() or (A < 0).any() or not np.isfinite(values[:, :, 1]).all():
        raise ValueError("Invalid adjacency or time-of-day feature")
    if args.t_in <= 0 or args.t_out <= 0:
        raise ValueError("Positive window sizes required")
    samples = len(values)-args.t_in-args.t_out+1
    splits = purged_splits(samples, args.t_in, args.t_out)
    train_end = splits["train"][-1]+args.t_in
    training = values[:train_end, :, 0]
    visible = np.isfinite(training) & (training > 0)
    mean, std = float(training[visible].mean()), max(float(training[visible].std()), 1e-6)
    invalid = ~np.isfinite(values[:, :, 0]) | (values[:, :, 0] <= 0)
    report = {"dataset": "METR-LA", "data_source": "external_observed", "contract": "observed-lazy-windows-v1",
              "raw_manifest": str(args.raw_dir/"source_manifest.json"),
              "values_sha256": sha256(values_path), "adjacency_sha256": sha256(adjacency_path),
              "N": values.shape[1], "snapshots": len(values), "interval_min": 5,
              "equivalent_days": len(values)/288, "T_in": args.t_in, "T_out": args.t_out, "samples": samples,
              "target": "traffic_speed", "target_units": "source_speed_units (METR-LA convention: mph)",
              "invalid_speed_fraction": float(invalid.mean()),
              "missing_value_policy": "Zero/non-finite speeds treated as unavailable; retain mask, never score these as labels",
              "X_features": ["train_normalized_speed", "time_of_day_fraction", "is_speed_observed"],
              "scaler": {"mean": mean, "std": std, "fit_raw_input_end_exclusive": train_end},
              "purge_gap": args.t_in+args.t_out-1, "splits": splits,
              "split_sizes": {name: len(indices) for name, indices in splits.items()},
              "zones": None, "calendar_timestamps": None,
              "limitations": "No HCM correspondence/OSM labels. Do not synthesize zone labels or calendar dates. Not a replacement for local HCM validation.",
              "persistence": {name: persistence(values, indices, args.t_in, args.t_out) for name, indices in splits.items()}}
    consumer = ObservedTrafficWindows(values, splits["train"], mean=mean, std=std, t_in=args.t_in, t_out=args.t_out)
    report["first_sample_shapes"] = {key: list(value.shape) for key, value in consumer[0].items() if isinstance(value, np.ndarray)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/"protocol.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key:report[key] for key in ["N", "snapshots", "equivalent_days", "samples", "split_sizes", "invalid_speed_fraction", "first_sample_shapes", "persistence"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
