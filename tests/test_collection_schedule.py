from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.collection_schedule import BudgetExceeded, RequestBudget, collection_due, interval_at


POLICY = {"fast_until_utc": "2026-12-03T05:14:00+00:00", "fast_interval_min": 15, "steady_interval_min": 60}


def stamp(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def test_burst_expires_and_slots_are_not_collected_twice():
    now = stamp("2026-11-30T05:15:08")
    assert interval_at(POLICY, now) == 15
    assert collection_due(POLICY, now, None)
    assert not collection_due(POLICY, now, {"timestamp_utc": "2026-11-30T05:15:02+00:00"})
    assert not collection_due(POLICY, stamp("2026-11-30T05:16:00"), None)
    assert interval_at(POLICY, stamp("2026-12-03T05:14:00")) == 60
    assert not collection_due(POLICY, stamp("2026-12-03T05:15:00"), None)
    assert collection_due(POLICY, stamp("2026-12-03T06:00:08"), None)
    future_start = dict(POLICY, effective_start_utc="2026-11-30T06:00:00+00:00")
    assert not collection_due(future_start, now, None)


def test_budget_persists_across_instances_and_resets_at_utc_month(tmp_path):
    path = tmp_path/"budget.json"
    now = stamp("2026-11-30T23:59:00")
    RequestBudget(path, 2, []).consume(now)
    RequestBudget(path, 2, []).consume(now)
    with pytest.raises(BudgetExceeded): RequestBudget(path, 2, []).consume(now)
    RequestBudget(path, 2, []).consume(stamp("2026-12-01T00:00:00"))
    data = json.loads(path.read_text())
    assert data["months"]["2026-11"]["attempts"] == 2
    assert data["months"]["2026-12"]["attempts"] == 1


def test_bootstrap_does_not_double_count_raw_files_after_ledger_initialization(tmp_path):
    raw = tmp_path/"raw"
    raw.mkdir()
    (raw/"20261120T120000Z_a.json").write_text("{}")
    (raw/"20261130T120000000Z_a.json").write_text("{}")
    path = tmp_path/"budget.json"
    budget = RequestBudget(path, 10, [raw])
    budget.consume(stamp("2026-11-30T13:00:00"))
    budget.consume(stamp("2026-11-30T13:01:00"))
    record = json.loads(path.read_text())["months"]["2026-11"]
    assert record["bootstrap_estimate"] == 4
    assert record["attempts"] == 6
