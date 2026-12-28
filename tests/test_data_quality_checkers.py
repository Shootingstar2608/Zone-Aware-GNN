"""Completeness / Validity / Consistency / Source Reliability on tiny hand-checkable inputs.

Checkers work on numpy, so no torch is needed here (real code feeds .pt tensors via to_numpy).
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmark.checkers import (CompletenessChecker, ConsistencyChecker,
                                SourceReliabilityChecker, ValidityChecker)


def loader(**kw):
    base = dict(has_dataset=False, dataset=None, meta=None, canonical_df=None, has_zones=False,
                df_zones=None, has_raw_osrm=False, has_raw_tomtom=False, osrm_path="", tomtom_path="",
                raw_meta=None)
    base.update(kw)
    return SimpleNamespace(**base)


def tiny_ds(**over):
    ds = {"X": np.ones((2, 2, 4)), "Y": np.ones((2, 2, 3)), "A": np.array([[0.0, 1.0], [1.0, 0.0]]),
          "Z": np.array([[1.0, 0.0], [0.0, 1.0]]), "time_labels": [0, 1], "nodes": ["a", "b"],
          "feature_names": ["congestion_ratio", "traffic_delay_s", "travel_time_s", "ff_ratio"],
          "zone_types": ["commercial", "residential"]}
    ds.update(over)
    return ds


def canon(rows):
    cols = ["node_id", "observation_status", "missing_reason", "confidence", "current_speed_kmh",
            "free_flow_speed_kmh", "current_travel_time_s", "free_flow_travel_time_s", "congestion_ratio"]
    return pd.DataFrame(rows, columns=cols)


# ───────────────────────── Completeness ─────────────────────────

def test_completeness_nothing_to_measure_is_not_evaluated():
    r = CompletenessChecker().check(loader())
    assert r.status == "not_evaluated" and r.score is None          # old code: 0.0 + warning


def test_completeness_finite_values_hand_computed():
    Y = np.ones((2, 2, 3)); Y[0, 0, 0] = np.nan                      # 1 NaN of 12
    r = CompletenessChecker().check(loader(has_dataset=True, dataset=tiny_ds(Y=Y), meta={"N": 2, "K": 2, "S": 2}))
    fv = r.details["finite_values"]
    assert fv["score"] == pytest.approx((1 + 11 / 12 + 1 + 1) / 4, abs=1e-4)
    assert fv["rates"]["Y"]["nan"] == pytest.approx(1 / 12)


def test_completeness_missing_meta_is_not_a_pass_and_mismatch_is_counted():
    ds = tiny_ds()
    no_meta = CompletenessChecker().check(loader(has_dataset=True, dataset=ds)).details["shape_vs_meta"]
    assert no_meta["status"] == "not_evaluated"                      # old code: shape_ok=True
    bad = CompletenessChecker().check(loader(has_dataset=True, dataset=ds, meta={"N": 2, "K": 9, "S": 5}))
    s = bad.details["shape_vs_meta"]
    assert s["score"] == pytest.approx(1 / 3, abs=1e-4) and set(s["mismatches"]) == {"K", "S"}


def test_completeness_zone_coverage_and_required_keys():
    ds = tiny_ds(Z=np.array([[1.0, 0.0], [0.0, 0.0]]))
    del ds["zone_types"]
    r = CompletenessChecker().check(loader(has_dataset=True, dataset=ds, meta={"N": 2, "K": 2, "S": 2}))
    assert r.details["zone_coverage"]["score"] == 0.5 and r.details["zone_coverage"]["nodes_no_zone"] == 1
    assert r.details["required_keys"]["score"] == pytest.approx(7 / 8, abs=1e-4)


def test_completeness_canonical_fields():
    df = canon([("a", "observed", "", 0.9, 30, 40, 100, 80, 1.2),
                ("a", "observed", "", np.nan, 30, 40, 100, 80, 1.2),     # 1 null cell of 12
                ("a", "missing", "network_error", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)])  # ignored
    s = CompletenessChecker().check(loader(canonical_df=df)).details["canonical_fields"]
    assert s["score"] == pytest.approx(11 / 12, abs=1e-4) and s["n_observed_rows"] == 2


# ───────────────────────── Validity ─────────────────────────

def test_validity_counts_nan_and_out_of_range_elementwise():
    X = np.ones((1, 1, 4))                      # T_in=1, F=4
    X[0, 0, 0] = 9.0                            # congestion_ratio > 5   -> invalid
    X[0, 0, 1] = np.nan                         # traffic_delay_s NaN    -> invalid (no 0.9 multiplier)
    ds = tiny_ds(X=X)
    s = ValidityChecker().check(loader(has_dataset=True, dataset=ds)).details["X_features"]
    # ff_ratio=1 ok (>=0.5), travel_time ok -> 2 of 4 valid
    assert s["score"] == pytest.approx(0.5)
    assert s["features"]["congestion_ratio"]["above_max"] == 1
    assert s["features"]["traffic_delay_s"]["n_nonfinite"] == 1


def test_validity_unsplittable_x_is_not_evaluated_not_valid():
    ds = tiny_ds(X=np.ones((2, 2, 5)))          # 5 not divisible by 4 features
    s = ValidityChecker().check(loader(has_dataset=True, dataset=ds)).details["X_features"]
    assert s["status"] == "not_evaluated"       # old code: counted every element as valid


def test_validity_adjacency_zone_target():
    r = ValidityChecker().check(loader(has_dataset=True, dataset=tiny_ds(
        A=np.array([[0.5, 2.0], [0.0, 0.0]]), Z=np.array([[1.0, 0.5], [0.0, 1.0]]),
        Y=np.array([[[-1.0, 1.0, 9.0]]]))))
    adj = r.details["adjacency"]
    assert adj["in_01_rate"] == 0.75 and adj["self_loop_free_rate"] == 0.5
    assert r.details["zone_tensor"]["n_not_binary"] == 1
    y = r.details["Y_target"]
    assert (y["n_below_min"], y["n_above_max"]) == (1, 1) and y["score"] == pytest.approx(1 / 3, abs=1e-4)


def test_validity_canonical_ranges_use_observed_rows_only():
    df = canon([("a", "observed", "", 0.9, 30, 40, 100, 80, 1.2),
                ("a", "observed", "", 1.7, 200, 40, 100, 80, 1.2),        # confidence>1 and speed>150
                ("a", "missing", "api_timeout", np.nan, 999, 999, 999, 999, 999)])   # must be ignored
    s = ValidityChecker().check(loader(canonical_df=df)).details["canonical_ranges"]
    assert s["score"] == pytest.approx(8 / 10) and s["n_observed_rows"] == 2


# ───────────────────────── Consistency ─────────────────────────

def test_adjacency_row_normalisation():
    ok = ConsistencyChecker()._adjacency(np.array([[0.0, 1.0], [0.5, 0.5]]))
    bad = ConsistencyChecker()._adjacency(np.array([[0.0, 1.0], [0.5, 0.4]]))
    assert ok["score"] == 1.0 and bad["score"] == 0.5
    assert ConsistencyChecker()._adjacency(np.array([[np.nan, 1.0], [0.5, 0.5]]))["status"] == "not_evaluated"


def test_zone_node_absent_node_counts_as_mismatch():
    cols = ["commercial", "residential", "industrial", "school", "university", "hospital", "transport", "park"]
    Z = np.zeros((3, 8)); Z[0, 0] = 1; Z[1, 1] = 1; Z[2, 2] = 1
    df = pd.DataFrame({"node": ["a", "b"], **{c: [0, 0] for c in cols}})
    df.loc[0, "commercial"] = 1                                              # a matches
    df.loc[1, "residential"] = 0                                             # b differs from Z row 1
    ds = {"Z": Z, "nodes": ["a", "b", "c"]}                                  # c is not in the CSV
    s = ConsistencyChecker()._zone_node(ds, df)
    assert s["score"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["absent_in_csv"] == ["c"] and s["differing"] == ["b"]


def _write_raw(tmp_path, osrm_cols=("origin", "destination"), other_cols=("src_name", "dst_name"), other_len=(1000, 2000, 5000)):
    o = pd.DataFrame({osrm_cols[0]: ["a", "a", "b"], osrm_cols[1]: ["b", "c", "c"], "distance_m": [1000, 2000, 3000]})
    t = pd.DataFrame({other_cols[0]: ["a", "a", "b"], other_cols[1]: ["b", "c", "c"], "length_m": list(other_len)})
    o.to_csv(tmp_path / "osrm.csv", index=False); t.to_csv(tmp_path / "tt.csv", index=False)
    return dict(has_raw_osrm=True, has_raw_tomtom=True, osrm_path=str(tmp_path / "osrm.csv"), tomtom_path=str(tmp_path / "tt.csv"))


def test_cross_source_unusable_columns_is_not_evaluated_not_0_95(tmp_path):
    # real column names of the repo: 'origin/destination' vs 'src_name/dst_name' ... but no length column
    pd.DataFrame({"origin": ["a"], "destination": ["b"], "distance_m": [1]}).to_csv(tmp_path / "osrm.csv", index=False)
    pd.DataFrame({"src_name": ["a"], "dst_name": ["b"], "travel_time_s": [5]}).to_csv(tmp_path / "tt.csv", index=False)
    ld = loader(has_raw_osrm=True, has_raw_tomtom=True, osrm_path=str(tmp_path / "osrm.csv"), tomtom_path=str(tmp_path / "tt.csv"))
    w = []
    s = ConsistencyChecker()._cross_source(ld, w)
    assert s["status"] == "not_evaluated" and s["score"] is None


def test_cross_source_synthetic_is_not_an_independent_check(tmp_path):
    ld = loader(raw_meta={"data_source": "synthetic"}, **_write_raw(tmp_path))
    s = ConsistencyChecker()._cross_source(ld, [])
    assert s["status"] == "not_evaluated" and "synthetic" in s["reason"]
    assert s["n_joined_pairs"] == 3 and s["synthetic_length_agreement"] == pytest.approx(2 / 3, abs=1e-4)


def test_cross_source_measured_when_provenance_allows(tmp_path):
    # pair (b,c): 3000 vs 5000 -> rel diff 0.4 > 0.25 ; others equal -> 2/3 agree
    ld = loader(raw_meta={"data_source": "observed"}, **_write_raw(tmp_path))
    s = ConsistencyChecker()._cross_source(ld, [])
    assert s["status"] == "measured" and s["score"] == pytest.approx(2 / 3, abs=1e-4)


def test_cross_source_no_overlap_and_unknown_provenance(tmp_path):
    kw = _write_raw(tmp_path)
    pd.DataFrame({"src_name": ["x"], "dst_name": ["y"], "length_m": [1]}).to_csv(tmp_path / "tt.csv", index=False)
    assert ConsistencyChecker()._cross_source(loader(**kw), [])["status"] == "not_evaluated"
    kw = _write_raw(tmp_path)
    warnings = []
    assert ConsistencyChecker()._cross_source(loader(**kw), warnings)["status"] == "measured"
    assert any("provenance" in w for w in warnings)


def test_consistency_without_any_evidence_is_not_evaluated():
    r = ConsistencyChecker().check(loader())
    assert r.status == "not_evaluated"


# ───────────────────────── Source reliability ─────────────────────────

def test_source_reliability_synthetic_and_no_evidence_are_not_evaluated():
    syn = SourceReliabilityChecker().check(loader(has_dataset=True, meta={"data_source": "synthetic"}))
    assert syn.status == "not_evaluated" and "synthetic" in syn.reason
    # structurally perfect data must NOT yield a reliability score by itself
    other = SourceReliabilityChecker().check(loader(has_dataset=True, dataset=tiny_ds(), meta={}))
    assert other.status == "not_evaluated" and other.score is None


def test_source_reliability_from_canonical_hand_computed():
    rows = []
    rows += [("a", "observed", "", c, 30, 40, 100, 80, 1.2) for c in (0.9, 0.9, 0.4, 0.95)]      # 3/4 >= 0.5
    rows += [("b", "road_closed", "road_closure", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)] * 4  # b always closed
    rows += [("a", "missing", "network_error", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)]          # 1 failure
    rows += [("a", "missing", "not_collected", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)] * 5     # never attempted
    r = SourceReliabilityChecker().check(loader(canonical_df=canon(rows)))
    d = r.details
    assert d["confidence"]["score"] == pytest.approx(3 / 4)
    assert d["retrieval_errors"]["score"] == pytest.approx(1 - 1 / 9, abs=1e-4)     # attempts = 4 obs + 4 closed + 1 fail
    assert d["retrieval_errors"]["n_not_collected"] == 5
    assert d["persistent_closure"]["score"] == 0.5 and d["persistent_closure"]["persistent_closure_nodes"] == ["b"]
    assert any("road_closed" in w for w in r.warnings)
    assert (r.n_evaluated, r.n_total) == (3, 3)
    json.dumps(r.to_dict())


def test_source_reliability_missing_columns_not_evaluated():
    df = pd.DataFrame({"node_id": ["a"], "observation_status": ["observed"]})
    r = SourceReliabilityChecker().check(loader(canonical_df=df))
    assert r.details["confidence"]["status"] == "not_evaluated"
    assert r.details["retrieval_errors"]["status"] == "not_evaluated"
    assert r.details["persistent_closure"]["status"] == "measured"


# ───────────── follow-ups from the Windows test report ─────────────

def test_validity_unmeasurable_subchecks_are_not_evaluated_not_zero():
    # non-square A and an empty Y used to be "measured 0.0"
    r = ValidityChecker().check(loader(has_dataset=True, dataset=tiny_ds(A=np.ones((2, 3)), Y=np.zeros((0, 2, 3)))))
    assert r.details["adjacency"]["status"] == "not_evaluated"
    assert r.details["Y_target"]["status"] == "not_evaluated"


def test_cross_source_zero_distance_pair_is_agreement_not_nan(tmp_path):
    pd.DataFrame({"origin": ["a", "a"], "destination": ["b", "c"], "distance_m": [0, 1000]}).to_csv(tmp_path / "o.csv", index=False)
    pd.DataFrame({"src_name": ["a", "a"], "dst_name": ["b", "c"], "length_m": [0, 1000]}).to_csv(tmp_path / "t.csv", index=False)
    ld = loader(raw_meta={"data_source": "observed"}, has_raw_osrm=True, has_raw_tomtom=True,
                osrm_path=str(tmp_path / "o.csv"), tomtom_path=str(tmp_path / "t.csv"))
    s = ConsistencyChecker()._cross_source(ld, [])
    assert s["status"] == "measured" and s["score"] == 1.0


def test_hour_dow_accepts_plain_numpy():
    from benchmark.checkers import FreshnessChecker
    s = FreshnessChecker()._hour_dow({"hour": np.arange(24), "dow": np.arange(24) % 7})
    assert s["status"] == "measured" and s["hour_coverage"] == 1.0


def test_scope_note_when_two_datasets_are_mixed():
    from benchmark.data_quality import DataQualityAssessor
    a = DataQualityAssessor.__new__(DataQualityAssessor)
    a.loader = SimpleNamespace(has_dataset=True, has_canonical=True)
    assert a._scope_notes() and "mixes two datasets" in a._scope_notes()[0]
    a.loader = SimpleNamespace(has_dataset=False, has_canonical=True)
    assert a._scope_notes() == []


def test_cli_rejects_missing_canonical_csv(tmp_path):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "scripts", "generate_quality_report.py")
    env = dict(os.environ, PYTHONIOENCODING="cp1252")   # non-UTF-8 pipe: must not crash on emoji
    p = subprocess.run([sys.executable, script, "--project-root", str(tmp_path),
                        "--canonical-csv", str(tmp_path / "TYPO.csv")], capture_output=True, env=env)
    assert p.returncode == 1                             # clear error, not a silent score
    assert b"UnicodeEncodeError" not in p.stderr
