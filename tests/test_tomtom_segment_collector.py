"""Unit tests for the HCM TomTom segment collector; no network/API key needed."""

import importlib.util
import json
import pytest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/collect_tomtom_segments.py"
SPEC = importlib.util.spec_from_file_location("tomtom_segments", SCRIPT)
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


def test_checked_config_contains_exactly_17_unique_hcm_anchors():
    config = collector.load_config(collector.DEFAULT_CONFIG)
    assert len(config["segments"]) == 17
    assert len({s["node_id"] for s in config["segments"]}) == 17


def test_ratio_prefers_travel_times_then_speed_fallback():
    assert collector.ratio_from_flow({"currentTravelTime": 180, "freeFlowTravelTime": 120}) == 1.5
    assert collector.ratio_from_flow({"currentSpeed": 20, "freeFlowSpeed": 40}) == 2.0
    assert collector.ratio_from_flow({"currentSpeed": 0, "freeFlowSpeed": 40}) is None


def test_request_asks_tomtom_for_openlr(monkeypatch):
    requested = {}

    class Response:
        status = 200

        def read(self):
            return b'{"flowSegmentData": {}}'

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def fake_urlopen(url, timeout):
        requested["url"] = url
        return Response()

    monkeypatch.setattr(collector, "urlopen", fake_urlopen)
    result = collector.request_segment("secret", {"lat": 10.0, "lon": 106.0})
    assert result["ok"] is True
    assert "openLr=true" in requested["url"]


def test_normalized_row_preserves_observed_provenance(tmp_path):
    segment = {"node_id": "test", "node_name": "Test", "lat": 10.0, "lon": 106.0}
    payload = {"flowSegmentData": {"currentSpeed": 20, "freeFlowSpeed": 40,
                                    "currentTravelTime": 180, "freeFlowTravelTime": 120,
                                    "confidence": 0.9, "roadClosure": False}}
    row = collector.normalise_response(
        segment, payload, collector.datetime(2026, 1, 1, tzinfo=collector.timezone.utc), "abc", "raw/x.json"
    )
    assert row["source_type"] == "observed_traffic_flow_segment_api"
    assert row["congestion_ratio"] == 1.5
    assert set(row) == set(collector.NORMALIZED_COLUMNS)


def test_append_csv_writes_header_only_once(tmp_path):
    path = tmp_path / "out.csv"
    row = {key: "x" for key in collector.NORMALIZED_COLUMNS}
    collector.append_csv(path, [row])
    collector.append_csv(path, [row])
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def valid_payload(openlr="expected", closed=False):
    return {"flowSegmentData": {"openlr": openlr, "roadClosure": closed,
                                "confidence": .9, "currentSpeed": 20, "freeFlowSpeed": 40,
                                "currentTravelTime": 180, "freeFlowTravelTime": 120,
                                "coordinates": {"coordinate": [{"latitude": 10., "longitude": 106.}]}}}


def test_collection_rejects_identity_drift_and_preserves_raw(monkeypatch, tmp_path):
    config = {"segments": [{"node_id": "a", "node_name": "A", "lat": 10., "lon": 106., "approved_openlr": "expected"}]}
    monkeypatch.setattr(collector, "request_segment", lambda *args: {"ok": True, "status": 200, "payload": valid_payload("changed")})
    assert collector.collect_snapshot("secret", config, "a"*64, tmp_path) == (0, 1)
    assert len(list((tmp_path/"raw").glob("*.json"))) == 1
    assert not (tmp_path/"tomtom_hcm_segments_observed.csv").exists()
    assert json.loads((tmp_path/"latest_health.json").read_text())["status"] == "degraded"


def test_closed_response_is_retained_but_not_a_usable_traffic_target(monkeypatch, tmp_path):
    config = {"segments": [{"node_id": "a", "node_name": "A", "lat": 10., "lon": 106., "approved_openlr": "expected"}]}
    monkeypatch.setattr(collector, "request_segment", lambda *args: {"ok": True, "status": 200, "payload": valid_payload(closed=True)})
    assert collector.collect_snapshot("secret", config, "a"*64, tmp_path) == (1, 0)
    health = json.loads((tmp_path/"latest_health.json").read_text())
    assert health["retrieved_nodes"] == 1
    assert health["usable_traffic_nodes"] == 0
    assert health["closed_node_ids"] == ["a"]
    with pytest.raises(ValueError, match="Registry changed"):
        collector.collect_snapshot("secret", config, "b"*64, tmp_path)


def test_retries_transient_failure_and_does_not_leak_secret(monkeypatch, tmp_path):
    config = {"segments": [{"node_id": "a", "node_name": "A", "lat": 10., "lon": 106., "approved_openlr": "expected"}]}
    responses = iter([{"ok": False, "status": 503, "error": "temporary"}, {"ok": True, "status": 200, "payload": valid_payload()}])
    monkeypatch.setattr(collector, "request_segment", lambda *args: next(responses))
    monkeypatch.setattr(collector.time, "sleep", lambda seconds: None)
    assert collector.collect_snapshot("secret", config, "a"*64, tmp_path) == (1, 0)


def test_geometry_checks_polyline_interior_not_only_vertices():
    segment = {"lat": 10., "lon": 106., "approved_openlr": "expected"}
    payload = valid_payload()
    payload["flowSegmentData"]["coordinates"]["coordinate"] = [
        {"latitude": 10., "longitude": 105.99}, {"latitude": 10., "longitude": 106.01}]
    assert collector.validate_flow(segment, payload["flowSegmentData"], max_distance_km=.1) < .001
    payload["flowSegmentData"]["coordinates"]["coordinate"] = [{"latitude": 11., "longitude": 106.}]
    with pytest.raises(ValueError, match="too_far"):
        collector.validate_flow(segment, payload["flowSegmentData"])


def test_budget_exhaustion_keeps_earlier_successful_nodes(monkeypatch, tmp_path):
    segments = [{"node_id": node, "node_name": node, "lat": 10., "lon": 106., "approved_openlr": "expected"} for node in ("a", "b")]
    calls = []
    def request(*args):
        calls.append(1)
        return {"ok": True, "status": 200, "payload": valid_payload()}
    class Budget:
        n = 0
        def consume(self):
            if self.n:
                raise collector.BudgetExceeded("cap")
            self.n += 1
    monkeypatch.setattr(collector, "request_segment", request)
    with pytest.raises(collector.BudgetExceeded):
        collector.collect_snapshot("secret", {"segments": segments}, "a"*64, tmp_path, budget=Budget())
    assert len(calls) == 1
    import csv
    with (tmp_path/"tomtom_hcm_segments_observed.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["node_id"] for row in rows] == ["a"]
    assert json.loads((tmp_path/"latest_health.json").read_text())["retrieved_nodes"] == 1
