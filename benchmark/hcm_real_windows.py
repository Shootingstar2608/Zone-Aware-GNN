"""Hourly observed-data windows with explicit input and target validity.

This contract is separate from legacy graph_dataset.pt: a consumer MUST use
Y_valid for both loss and metrics. Missing targets remain NaN to catch misuse.
No interpolation or imputation from future observations is performed.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import numpy as np

FEATURES = ("congestion_ratio", "current_speed_kmh", "current_travel_time_s", "free_flow_speed_kmh")


def build_windows(rows: list[dict], *, interval_min: int = 60, t_in: int = 6,
                  t_out: int = 3, min_confidence: float = .5,
                  target: str = "congestion_ratio") -> tuple[dict, dict]:
    if interval_min <= 0 or t_in <= 0 or t_out <= 0 or not 0 <= min_confidence <= 1:
        raise ValueError("Cadence/window sizes must be positive; confidence must be in [0,1]")
    if target not in FEATURES or not rows:
        raise ValueError("Choose a supported target and provide canonical records")
    if len({row["dataset_version"] for row in rows}) != 1 or len({row["registry_config_sha256"] for row in rows}) != 1:
        raise ValueError("Do not combine registry/dataset versions in a time series")
    identities = {}
    indexed = {}
    for row in rows:
        if row["observation_status"] not in {"observed", "road_closed", "missing", "invalid_payload"}:
            raise ValueError("Unknown canonical observation status")
        node = row["node_id"]
        identity = (row["segment_id"], row["approved_openlr"])
        if node in identities and identities[node] != identity:
            raise ValueError("Segment changed within a node series")
        identities[node] = identity
        stamp = datetime.fromisoformat(row["timestamp_utc"])
        if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
            raise ValueError("Canonical timestamps must be UTC-aware")
        if stamp.second or stamp.microsecond or (stamp.hour * 60 + stamp.minute) % interval_min:
            raise ValueError("Timestamp is not on the declared time grid")
        key = (stamp, node)
        if key in indexed:
            raise ValueError("Duplicate timestamp/node in canonical input")
        indexed[key] = row
    nodes = sorted(identities)
    start, end = min(key[0] for key in indexed), max(key[0] for key in indexed)
    count = int((end - start).total_seconds() // (interval_min * 60)) + 1
    times = [start + timedelta(minutes=interval_min * i) for i in range(count)]
    raw = np.zeros((count, len(nodes), len(FEATURES)), dtype=np.float32)
    observed = np.zeros((count, len(nodes)), dtype=bool)
    closed = np.zeros_like(observed)
    for ti, stamp in enumerate(times):
        for ni, node in enumerate(nodes):
            row = indexed.get((stamp, node))
            if row is None:
                continue  # Materialise a truly missing timestamp, never compress time.
            status = row["observation_status"]
            closed[ti, ni] = status == "road_closed"
            if status != "observed":
                continue
            confidence = float(row["confidence"])
            values = [float(row[key]) for key in FEATURES]
            if not math.isfinite(confidence) or not 0 <= confidence <= 1 or not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError("Invalid observed numeric values")
            if confidence >= min_confidence:
                raw[ti, ni] = values
                observed[ti, ni] = True
    width = t_in + t_out
    samples = max(0, count - width + 1)
    X = np.zeros((samples, len(nodes), t_in, len(FEATURES) + 2), dtype=np.float32)
    Y = np.full((samples, len(nodes), t_out), np.nan, dtype=np.float32)
    xm = np.zeros((samples, len(nodes), t_in), dtype=bool)
    ym = np.zeros((samples, len(nodes), t_out), dtype=bool)
    target_i = FEATURES.index(target)
    for i in range(samples):
        X[i, :, :, :len(FEATURES)] = raw[i:i+t_in].transpose(1, 0, 2)
        xm[i] = observed[i:i+t_in].T
        X[i, :, :, -2] = xm[i]
        X[i, :, :, -1] = closed[i:i+t_in].T
        ym[i] = observed[i+t_in:i+width].T
        Y[i] = np.where(ym[i], raw[i+t_in:i+width, :, target_i].T, np.nan)
    # Keep contiguous window positions, including gaps, so purge is in real time.
    gap = width - 1
    n_train, n_val = int(samples * .7), int(samples * .1)
    val_start, test_start = n_train + gap, n_train + gap + n_val + gap
    split = {"train": list(range(n_train)), "validation": list(range(val_start, val_start+n_val)),
             "test": list(range(test_start, samples))}
    if not n_train or not n_val or test_start >= samples:
        split = {name: [] for name in split}
    arrays = {"X": X, "X_observed": xm, "Y": Y, "Y_valid": ym,
              "forecast_start_utc": np.array([t.isoformat() for t in times[t_in:t_in+samples]], dtype="U32")}
    readiness = {"contract": "hcm-real-masked-windows-v1", "nodes": nodes,
                 "dataset_version": rows[0]["dataset_version"], "registry_config_sha256": rows[0]["registry_config_sha256"],
                 "interval_min": interval_min, "T_in": t_in, "T_out": t_out,
                 "input_history_hours": t_in * interval_min / 60, "forecast_hours": t_out * interval_min / 60,
                 "feature_names": [*FEATURES, "is_observed", "is_road_closed"], "target": target,
                 "target_unit": "ratio" if target == "congestion_ratio" else ("seconds" if target == "current_travel_time_s" else "km/h"),
                 "n_snapshots": count, "n_samples": samples, "purge_gap": gap, "splits": split,
                 "usable_by_node": dict(zip(nodes, map(int, observed.sum(axis=0)))),
                 "nodes_without_usable_traffic": [node for i, node in enumerate(nodes) if not observed[:, i].any()],
                 "split_support": {}, "ready_for_masked_pilot": False,
                 "warning": "This NPZ requires masked loss/metrics; do not pass to legacy train.py."}
    for name, indices in split.items():
        mask = ym[indices]
        readiness["split_support"][name] = {
            "windows": len(indices), "valid_targets": int(mask.sum()),
            "total_targets": int(mask.size),
            "valid_targets_by_node": dict(zip(nodes, map(int, mask.sum(axis=(0, 2))))) if indices else {node: 0 for node in nodes},
            "windows_with_input_and_target": int((xm[indices].any(axis=(1, 2)) & mask.any(axis=(1, 2))).sum())}
    if split["train"]:
        # Fit on unique raw input timestamps visible in training, never val/test.
        train_input_end = split["train"][-1] + t_in
        values = raw[:train_input_end][observed[:train_input_end]]
        if len(values):
            mean, std = values.mean(axis=0), values.std(axis=0)
            std = np.maximum(std, 1e-6)
            normal = X.copy()
            normal[..., :len(FEATURES)] = np.where(xm[..., None], (X[..., :len(FEATURES)] - mean) / std, 0.)
            arrays.update(X_normalized=normal, x_train_mean=mean, x_train_std=std)
    readiness["ready_for_masked_pilot"] = "X_normalized" in arrays and all(
        stats["windows_with_input_and_target"] > 0 for stats in readiness["split_support"].values())
    readiness["ready_for_all_node_benchmark"] = readiness["ready_for_masked_pilot"] and all(
        min(stats["valid_targets_by_node"].values()) > 0 for stats in readiness["split_support"].values())
    return arrays, readiness


def masked_metrics(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict:
    if prediction.shape != target.shape or target.shape != valid.shape:
        raise ValueError("Prediction, target and validity shapes must match")
    if not valid.any():
        return {"valid_targets": 0, "MAE": None, "RMSE": None, "WAPE": None}
    p, y = prediction[valid], target[valid]
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite predictions/targets at scored locations")
    error = np.abs(p - y)
    denominator = float(np.abs(y).sum())
    return {"valid_targets": int(valid.sum()), "MAE": float(error.mean()),
            "RMSE": float(np.sqrt(((p-y)**2).mean())),
            "WAPE": float(error.sum()) / denominator * 100 if denominator else None}
