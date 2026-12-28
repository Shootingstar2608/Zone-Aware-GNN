"""Build a clearly labelled historical-imputation reference, preserving observations.

Reference columns are for descriptive exploration, not observed test targets.
Donors must match node, OpenLR, weekday and hour in Asia/Ho_Chi_Minh.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


FIELDS = (
    "current_speed_kmh", "free_flow_speed_kmh", "current_travel_time_s",
    "free_flow_travel_time_s", "congestion_ratio",
)
LOCAL = ZoneInfo("Asia/Ho_Chi_Minh")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def timestamp(row):
    return datetime.fromisoformat(row["timestamp_utc"]).astimezone(LOCAL)


def key(row):
    dt = timestamp(row)
    return row["node_id"], row["approved_openlr"], dt.weekday(), dt.hour


def usable(row):
    try:
        return (
            row["observation_status"] == "observed"
            and row["source_type"] == "observed_traffic_flow_segment_api"
            and row["source_name"] == "tomtom"
            and row["road_closure"].lower() == "false"
            and bool(row["approved_openlr"])
            and float(row["confidence"]) >= 0.5
            and all(math.isfinite(float(row[f])) for f in FIELDS)
        )
    except (ValueError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path(
        "data/processed/hcm_real_tomtom_v1/snapshots/20261130-recovery/hcm_real_tomtom_canonical.csv"))
    parser.add_argument("--target", type=Path, default=Path(
        "data/processed/hcm_real_tomtom_v2/live_hourly/hcm_real_tomtom_canonical.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path(
        "data/reference/hcm_real_historical_imputation_20261216"))
    args = parser.parse_args()
    columns, targets = read_csv(args.target)
    _, history = read_csv(args.history)
    # Capture only the requested period; never consume later observations.
    start = datetime(2026, 11, 30, tzinfo=LOCAL)
    end = datetime(2026, 12, 17, tzinfo=LOCAL)
    donors = {}
    for row in sorted(history, key=timestamp):
        dt = timestamp(row)
        if dt.year == 2026 and dt.month in (10, 11) and dt < start and usable(row):
            donors[key(row)] = row  # Latest eligible matching weekday/hour.
    extra = ["reference_" + f for f in FIELDS] + [
        "reference_status", "is_imputed", "donor_timestamp_utc",
        "donor_raw_response_file", "donor_registry_config_sha256",
    ]
    if set(columns) & set(extra):
        raise ValueError("Target already contains reference columns")
    counts = Counter()
    per_node = {}
    output = []
    for original in targets:
        row = dict(original)
        row.update({c: "" for c in extra})
        row["is_imputed"] = "False"
        row["reference_status"] = "unfilled"
        if usable(original):
            row["reference_status"] = "observed"
            row.update({"reference_" + f: original[f] for f in FIELDS})
        elif (start <= timestamp(original) < end
              and original["is_missing"].lower() == "true"
              and original["observation_status"] != "road_closed"):
            donor = donors.get(key(original))
            if donor is not None:
                row.update({"reference_" + f: donor[f] for f in FIELDS})
                row.update(reference_status="historical_weekday_hour_imputation",
                           is_imputed="True", donor_timestamp_utc=donor["timestamp_utc"],
                           donor_raw_response_file=donor["raw_response_file"],
                           donor_registry_config_sha256=donor["registry_config_sha256"])
        counts[row["reference_status"]] += 1
        per_node.setdefault(row["node_id"], Counter())[row["reference_status"]] += 1
        output.append(row)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "historical_reference.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns + extra)
        writer.writeheader()
        writer.writerows(output)
    report = {
        "purpose": "Descriptive reference only; imputed values are not observed evaluation labels.",
        "method": "Latest pre-2026-11-30 donor with identical node/OpenLR/local weekday/hour; no fallback.",
        "original_columns_preserved": True,
        "counts": dict(counts), "per_node": per_node,
        "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (args.history, args.target)},
        "output_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "reporting_text_vi": (
            "Dữ liệu gồm quan sát TomTom và giá trị điền khuyết từ quan sát lịch sử "
            "tháng 10–11/2026, ghép theo cùng đoạn đường, thứ trong tuần và giờ địa phương. "
            "Giá trị điền khuyết chỉ phục vụ tham khảo, không phải phép đo tại thời điểm thiếu "
            "và không được tính vào coverage quan sát hoặc target đánh giá mô hình."
        ),
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(csv_path), "counts": dict(counts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
