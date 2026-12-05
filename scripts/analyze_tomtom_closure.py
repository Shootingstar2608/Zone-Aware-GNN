"""Audit closure flags without changing raw data or the production target policy.

Produces a side-by-side eligibility study. Numeric eligibility only means
reported fields pass numeric checks; it does not validate a speed as truth.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def numeric_eligible(row: dict, min_confidence: float) -> bool:
    try:
        fields = {key: float(row[key]) for key in (
            "current_speed_kmh", "free_flow_speed_kmh", "current_travel_time_s",
            "free_flow_travel_time_s", "congestion_ratio", "confidence")}
        if not all(math.isfinite(value) for value in fields.values()):
            return False
        if not min_confidence <= fields["confidence"] <= 1:
            return False
        if any(value <= 0 for key, value in fields.items() if key != "confidence"):
            return False
        return abs(fields["congestion_ratio"] - fields["current_travel_time_s"]/fields["free_flow_travel_time_s"]) <= 1e-4
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-csv", type=Path, default=ROOT/"data/raw/tomtom_hcm_segments/tomtom_hcm_segments_observed.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT/"data/processed/hcm_real_tomtom_v1/closure_policy_study_20261130")
    parser.add_argument("--min-confidence", type=float, default=.5)
    args = parser.parse_args()
    if not 0 <= args.min_confidence <= 1:
        raise ValueError("Confidence threshold must be in [0,1]")
    content = args.raw_csv.read_bytes()
    reader = csv.DictReader(content.decode("utf-8").splitlines())
    columns = reader.fieldnames
    rows = list(reader)
    if not rows:
        raise ValueError("Empty raw CSV")
    by_hour = {}
    for row in rows:
        if row["road_closure"].lower() not in {"true", "false"}:
            raise ValueError("Unknown closure flag; do not assume road is open")
        stamp = datetime.fromisoformat(row["timestamp_utc"])
        if stamp.tzinfo is None:
            raise ValueError("Raw timestamp must have timezone")
        bucket = stamp.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        key = (bucket, row["node_id"])
        previous = by_hour.get(key)
        if previous is None or (row["timestamp_utc"], row["raw_response_file"], json.dumps(row, sort_keys=True)) > (
                previous["timestamp_utc"], previous["raw_response_file"], json.dumps(previous, sort_keys=True)):
            by_hour[key] = row
    output, stats = [], defaultdict(Counter)
    for (_, node), row in sorted(by_hour.items()):
        numeric = numeric_eligible(row, args.min_confidence)
        closed = row["road_closure"].lower() == "true"
        stats[node]["retrieved_hourly_rows"] += 1
        stats[node]["reported_closed_rows"] += closed
        stats[node]["open_road_eligible_rows"] += numeric and not closed
        stats[node]["numeric_eligible_rows_including_closed"] += numeric
        output.append(dict(row, numeric_eligible=numeric, open_road_eligible=numeric and not closed))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir/"reported_metrics_with_policy_flags.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*columns, "numeric_eligible", "open_road_eligible"])
        writer.writeheader()
        writer.writerows(output)
    totals = Counter()
    for count in stats.values():
        totals.update(count)
    report = {"study": "closure-policy-sensitivity", "source_csv_sha256": hashlib.sha256(content).hexdigest(),
              "raw_rows": len(rows), "hourly_retrieved_rows": len(output),
              "min_confidence": args.min_confidence, "per_node": dict(stats), "totals": dict(totals),
              "preserved_fields": ["road_closure", "reported speed/travel time", "raw_response_file", "config_sha256"],
              "warning": "Exploratory eligibility comparison only. Numeric pass does not prove an API-reported speed is valid physical ground truth. No production mask/schema/registry was changed. Missing time/node rows are not created in this study CSV.",
              "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.out_dir/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
