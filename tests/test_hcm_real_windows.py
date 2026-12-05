"""Check time gaps, hidden targets, causality, and per-node support on real data."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.hcm_real_windows import build_windows, masked_metrics


def records(count=160):
    rows = []
    for i in range(count):
        for node in ("a", "b"):
            rows.append({"node_id": node, "timestamp_utc": (datetime(2026, 1, 1, tzinfo=timezone.utc)+timedelta(hours=i)).isoformat(),
                         "dataset_version": "test", "registry_config_sha256": "a"*64,
                         "segment_id": node, "approved_openlr": node,
                         "observation_status": "observed", "confidence": .9,
                         "congestion_ratio": 1 + i/100, "current_speed_kmh": 30.,
                         "current_travel_time_s": 120., "free_flow_speed_kmh": 40.})
    return rows


def test_gaps_keep_real_time_and_missing_targets_are_not_zero_labels():
    rows = records()
    # Drop a whole hour, not just a sensor row; later samples must not shift.
    stamp = rows[20]["timestamp_utc"]
    rows = [r for r in rows if r["timestamp_utc"] != stamp]
    data, report = build_windows(rows, t_in=6, t_out=3)
    assert report["n_snapshots"] == 160
    assert not data["X_observed"][10, :, 0].any()
    assert np.all(data["X"][10, :, 0, :4] == 0)
    assert not data["Y_valid"][4, :, 0].any()
    assert np.isnan(data["Y"][4, :, 0]).all()
    assert data["forecast_start_utc"][4].startswith("2026-01-01T10:00")
    assert masked_metrics(np.ones_like(data["Y"]), data["Y"], data["Y_valid"])["MAE"] is not None


def test_closure_and_low_confidence_are_distinct_and_never_scored_as_speed():
    rows = records()
    for r in rows:
        if r["node_id"] == "b":
            r["observation_status"] = "road_closed"
            for field in ("confidence", "congestion_ratio", "current_speed_kmh", "current_travel_time_s", "free_flow_speed_kmh"):
                r[field] = None
    rows[0]["confidence"] = .1
    data, report = build_windows(rows)
    assert not data["X_observed"][0, 0, 0]
    assert np.all(data["X"][:, 1, :, -1] == 1)
    assert not data["Y_valid"][:, 1].any()
    assert report["nodes_without_usable_traffic"] == ["b"]
    assert report["ready_for_masked_pilot"]
    assert not report["ready_for_all_node_benchmark"]


def test_scaler_and_predictions_cannot_read_future_or_cross_split_footprints():
    rows = records()
    first, report = build_windows(rows)
    split = report["splits"]
    width = report["T_in"]+report["T_out"]
    for left, right in (("train", "validation"), ("validation", "test")):
        assert max(split[left])+width-1 < min(split[right])
    for row in rows:
        if row["timestamp_utc"] >= first["forecast_start_utc"][split["test"][0]]:
            row["current_speed_kmh"] = 9999.
    second, _ = build_windows(rows)
    np.testing.assert_array_equal(first["x_train_mean"], second["x_train_mean"])
    np.testing.assert_array_equal(first["X"][0], second["X"][0])


def test_reject_mixed_identity_version_and_duplicates():
    for field, value in (("approved_openlr", "changed"), ("dataset_version", "v2"), ("registry_config_sha256", "b"*64)):
        rows = records()
        rows[-1][field] = value
        with pytest.raises(ValueError): build_windows(rows)
    rows = records()
    with pytest.raises(ValueError, match="Duplicate"): build_windows(rows+[rows[0]])


def test_short_pilot_reports_not_ready_without_inventing_windows():
    data, report = build_windows(records(2))
    assert len(data["Y"]) == 0
    assert not report["ready_for_masked_pilot"]
    assert all(not indices for indices in report["splits"].values())


def test_metrics_require_finite_values_only_where_target_is_valid():
    target = np.array([1., np.nan])
    valid = np.array([True, False])
    assert masked_metrics(np.array([2., np.nan]), target, valid)["MAE"] == 1.
    with pytest.raises(ValueError, match="Non-finite"):
        masked_metrics(np.array([np.nan, 1]), target, valid)
