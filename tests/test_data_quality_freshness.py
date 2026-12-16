"""Tests for the not_evaluated contract and the real-timestamp FreshnessChecker."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from benchmark.checkers import CheckResult, FreshnessChecker
from benchmark.checkers.base import sub_measured, sub_not_evaluated
from benchmark.data_quality import DataQualityAssessor


def make_df(rows):
    """rows: (hour, node, status) -> minimal canonical frame; hour counts from 2026-01-01T00:00Z."""
    base = pd.Timestamp("2026-01-01", tz="UTC")
    return pd.DataFrame([
        {"timestamp_utc": (base + pd.Timedelta(hours=h)).isoformat(), "node_id": n, "observation_status": s}
        for h, n, s in rows
    ])


def loader_for(df):
    return SimpleNamespace(canonical_df=df, has_dataset=False, dataset=None, meta=None)


# ── contract ──

def test_measured_needs_score_and_others_forbid_it():
    with pytest.raises(ValueError):
        CheckResult(name="x", score=None)                       # measured but no score
    with pytest.raises(ValueError):
        CheckResult(name="x", score=1.5)                        # out of range
    with pytest.raises(ValueError):
        CheckResult(name="x", score=0.9, status="not_evaluated", reason="r")
    with pytest.raises(ValueError):
        CheckResult.not_evaluated("x", reason="")               # reason is mandatory
    assert CheckResult.not_evaluated("x", "why").score is None


def test_from_subchecks_excludes_not_evaluated_and_counts():
    r = CheckResult.from_subchecks("x", {"a": sub_measured(1.0), "b": sub_measured(0.5),
                                         "c": sub_not_evaluated("no data")})
    assert r.score == pytest.approx(0.75)           # mean of measured only
    assert (r.n_evaluated, r.n_total) == (2, 3)
    none = CheckResult.from_subchecks("x", {"c": sub_not_evaluated("no data")})
    assert none.score is None and none.status == "not_evaluated"


# ── freshness: hand-computed answers ──

def test_no_data_is_not_evaluated_not_a_pass():
    r = FreshnessChecker().check(SimpleNamespace(canonical_df=None, has_dataset=False, meta=None))
    assert r.status == "not_evaluated" and r.score is None      # old code returned 1.0 / 0.9


def test_coverage_excludes_road_closed_from_denominator():
    # node A: obs, obs, missing, obs  -> 3/4 ; node B: always road_closed (excluded)
    rows = [(0, "A", "observed"), (1, "A", "observed"), (2, "A", "missing"), (3, "A", "observed")]
    rows += [(h, "B", "road_closed") for h in range(4)]
    c = FreshnessChecker(interval_min=60, window_len=2).check(loader_for(make_df(rows))).details["coverage"]
    assert c["score"] == pytest.approx(3 / 4)
    assert (c["n_rows"], c["n_observed"], c["n_road_closed"], c["n_missing"]) == (8, 3, 4, 1)
    assert c["per_node"] == {"A": 0.75, "B": None}


def test_continuity_counts_only_fully_observed_windows():
    # A,B both observed at h = 0,1,2 and 4,5 ; h=3 has B missing.  complete = [T,T,T,F,T,T]
    rows = []
    for h in range(6):
        rows.append((h, "A", "observed"))
        rows.append((h, "B", "missing" if h == 3 else "observed"))
    c = FreshnessChecker(interval_min=60, window_len=2).check(loader_for(make_df(rows))).details["continuity"]
    assert (c["n_complete_snapshots"], c["longest_run"], c["n_runs"]) == (5, 3, 2)
    assert c["n_windows"] == 5 and c["n_complete_windows"] == 3      # (0,1) (1,2) (4,5)
    assert c["score"] == pytest.approx(3 / 5)
    # window longer than any complete run -> measured 0.0, a real result (not a pass)
    c4 = FreshnessChecker(interval_min=60, window_len=4).check(loader_for(make_df(rows))).details["continuity"]
    assert c4["score"] == 0.0 and c4["n_complete_windows"] == 0


def test_absent_timestamp_breaks_a_run():
    # no rows at all for h=2 (a hole in the grid, not a 'missing' row)
    rows = [(h, "A", "observed") for h in (0, 1, 3, 4)]
    c = FreshnessChecker(interval_min=60, window_len=2).check(loader_for(make_df(rows))).details["continuity"]
    assert c["n_snapshots"] == 5 and c["longest_run"] == 2 and c["n_complete_windows"] == 2


def test_duplicates_and_misaligned_timestamps_are_reported():
    df = make_df([(0, "A", "observed"), (1, "A", "observed"), (1, "A", "observed")])
    odd = df.iloc[[0]].copy()
    odd["timestamp_utc"] = "2026-01-01T02:07:00+00:00"          # off the hourly grid
    df = pd.concat([df, odd], ignore_index=True)
    r = FreshnessChecker(interval_min=60, window_len=2).check(loader_for(df))
    cad = r.details["cadence"]
    assert cad["n_duplicate_keys"] == 1 and cad["n_misaligned"] == 1
    assert cad["score"] == pytest.approx(2 / 3, abs=1e-4)                 # 3 unique timestamps, 2 aligned
    assert any("duplicate" in w for w in r.warnings)


def test_undeclared_interval_is_not_guessed():
    r = FreshnessChecker().check(loader_for(make_df([(0, "A", "observed"), (1, "A", "observed")])))
    assert r.details["cadence"]["status"] == "not_evaluated"
    assert r.details["continuity"]["status"] == "not_evaluated"
    assert r.details["coverage"]["status"] == "measured"        # still measured without an interval


def test_cadence_declared_15_vs_60():
    df = make_df([(h, "A", "observed") for h in range(4)])      # hourly data
    r60 = FreshnessChecker(interval_min=60, window_len=2).check(loader_for(df))
    r15 = FreshnessChecker(interval_min=15, window_len=2).check(loader_for(df))
    assert r60.details["continuity"]["score"] == 1.0
    assert r15.details["continuity"]["score"] == 0.0            # 15-min grid is mostly empty


def test_age_needs_configuration_then_compares_to_limit():
    df = make_df([(0, "A", "observed"), (5, "A", "observed")])  # newest = 05:00
    loader = loader_for(df)
    assert FreshnessChecker(interval_min=60).check(loader).details["age"]["status"] == "not_evaluated"
    ok = FreshnessChecker(interval_min=60, as_of="2026-01-01T07:00Z", max_age_hours=3).check(loader)
    stale = FreshnessChecker(interval_min=60, as_of="2026-01-01T12:00Z", max_age_hours=3).check(loader)
    assert ok.details["age"]["score"] == 1.0 and ok.details["age"]["age_hours"] == 2.0
    assert stale.details["age"]["score"] == 0.0


def test_missing_required_columns_is_not_evaluated():
    r = FreshnessChecker(interval_min=60).check(loader_for(pd.DataFrame({"timestamp_utc": ["2026-01-01T00:00:00+00:00"]})))
    assert r.status == "not_evaluated" and "lacks columns" in r.reason


# ── aggregator / renderer ──

class _Fixed:
    def __init__(self, result): self.result = result
    def check(self, loader): return self.result


class _Boom:
    def check(self, loader): raise RuntimeError("boom")


def _assessor(tmp_path, **checkers):
    a = DataQualityAssessor(project_root=str(tmp_path))
    a.checkers = checkers
    return a


def test_overall_is_mean_of_measured_with_published_coverage(tmp_path):
    a = _assessor(tmp_path,
                  one=_Fixed(CheckResult(name="One", score=0.8)),
                  two=_Fixed(CheckResult.not_evaluated("Two", "no raw file")),
                  three=_Boom())
    rep = a.run_all()
    assert rep["overall_score"] == pytest.approx(0.8)
    assert rep["evaluation_coverage"] == {"measured": 1, "total": 3}
    assert a.get_results()["three"].status == "error"           # a crash is not a 0.0 score
    md = a.generate_markdown_report()                            # must not crash
    assert "not_evaluated" in md and "no raw file" in md and "1/3 measured" in md
    json.dumps(a.to_dict())                                      # JSON-serialisable


def test_nothing_measured_still_renders_md_and_json(tmp_path):
    a = _assessor(tmp_path, one=_Fixed(CheckResult.not_evaluated("One", "x")), two=_Boom())
    rep = a.run_all()
    assert rep["overall_score"] is None and rep["evaluation_coverage"]["measured"] == 0
    assert "n/a" in a.generate_markdown_report()
    assert json.loads(json.dumps(a.to_dict()))["overall_score"] is None
