"""Collect observed HCM road-segment traffic from TomTom at a sustainable rate.

This script deliberately collects 17 fixed road anchors, rather than all
17 x 16 OD pairs.  At the default hourly interval it uses approximately
12,240 Traffic Flow Segment Data requests in a 30-day month.

Usage:
  export TOMTOM_API_KEY='...'
  python scripts/collect_tomtom_segments.py --validate-only
  python scripts/collect_tomtom_segments.py --hours 24 --interval-min 60

Raw responses default to data/raw/tomtom_hcm_segments_v2/ (ignored by Git). The
normalised CSV is sufficient for the later schema adapter; neither file may
contain an API key.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.hcm_real_observations import validate_flow
from benchmark.collection_schedule import BudgetExceeded, RequestBudget, collection_due, interval_at

DEFAULT_CONFIG = ROOT / "data/config/hcm_tomtom_segments.v2.json"
DEFAULT_OUT_DIR = ROOT / "data/raw/tomtom_hcm_segments_v2"
LOCAL_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
FLOW_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

NORMALIZED_COLUMNS = [
    "timestamp_local", "timestamp_utc", "node_id", "node_name",
    "anchor_lat", "anchor_lon", "road_closure", "current_speed_kmh",
    "free_flow_speed_kmh", "current_travel_time_s", "free_flow_travel_time_s",
    "confidence", "congestion_ratio", "source_name", "source_type",
    "config_sha256", "raw_response_file",
]


def config_sha256(config_path: Path) -> str:
    return hashlib.sha256(config_path.read_bytes()).hexdigest()


def load_config(path: Path, require_approved: bool = True) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    segments = config.get("segments", [])
    if len(segments) != 17:
        raise ValueError(f"Config phải có đúng 17 segment, đang có {len(segments)}")
    ids = [s.get("node_id") for s in segments]
    if len(set(ids)) != len(ids) or any(not x for x in ids):
        raise ValueError("node_id phải tồn tại và không được trùng")
    for s in segments:
        if not (-90 <= float(s["lat"]) <= 90 and -180 <= float(s["lon"]) <= 180):
            raise ValueError(f"Toạ độ không hợp lệ: {s['node_id']}")
    if require_approved:
        openlrs = [s.get("approved_openlr") for s in segments]
        if any(s.get("status") != "approved" for s in segments) or not all(openlrs) or len(set(openlrs)) != len(segments):
            raise ValueError("Production collection requires approved, distinct OpenLR segments")
    return config


def request_segment(api_key: str, segment: dict[str, Any], timeout: int = 20) -> dict[str, Any]:
    query = urlencode({
        "point": f"{segment['lat']},{segment['lon']}",
        "unit": "KMPH",
        # Ask TomTom for a stable location reference when it is available.
        # It makes the one-time anchor validation auditable without relying
        # only on a point visually inspected on a map.
        "openLr": "true",
        "key": api_key,
    })
    try:
        with urlopen(f"{FLOW_URL}?{query}", timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return {"ok": True, "status": response.status, "payload": json.loads(body)}
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "status": exc.code, "error": body.replace(api_key, "[REDACTED]")[:500]}
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"ok": False, "status": None, "error": str(exc).replace(api_key, "[REDACTED]")}


def ratio_from_flow(flow: dict[str, Any]) -> float | None:
    current = flow.get("currentTravelTime")
    free = flow.get("freeFlowTravelTime")
    if isinstance(current, (int, float)) and isinstance(free, (int, float)) and free > 0:
        return round(float(current) / float(free), 6)
    current_speed = flow.get("currentSpeed")
    free_speed = flow.get("freeFlowSpeed")
    if isinstance(current_speed, (int, float)) and isinstance(free_speed, (int, float)) and current_speed > 0:
        return round(float(free_speed) / float(current_speed), 6)
    return None


def normalise_response(segment: dict[str, Any], payload: dict[str, Any], now: datetime,
                       config_hash: str, raw_response_file: str) -> dict[str, Any]:
    flow = payload.get("flowSegmentData", {})
    return {
        "timestamp_local": now.astimezone(LOCAL_TZ).isoformat(),
        "timestamp_utc": now.astimezone(timezone.utc).isoformat(),
        "node_id": segment["node_id"],
        "node_name": segment["node_name"],
        "anchor_lat": segment["lat"],
        "anchor_lon": segment["lon"],
        "road_closure": flow.get("roadClosure"),
        "current_speed_kmh": flow.get("currentSpeed"),
        "free_flow_speed_kmh": flow.get("freeFlowSpeed"),
        "current_travel_time_s": flow.get("currentTravelTime"),
        "free_flow_travel_time_s": flow.get("freeFlowTravelTime"),
        "confidence": flow.get("confidence"),
        "congestion_ratio": ratio_from_flow(flow),
        "source_name": "tomtom",
        "source_type": "observed_traffic_flow_segment_api",
        "config_sha256": config_hash,
        "raw_response_file": raw_response_file,
    }


def append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=NORMALIZED_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def collect_snapshot(api_key: str, config: dict[str, Any], config_hash: str,
                     out_dir: Path, validate_only: bool = False, budget=None) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Refuse concurrent writers and prevent an accidental v1/v2 append.
    with (out_dir / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        csv_path = out_dir / "tomtom_hcm_segments_observed.csv"
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as handle:
                if any(row.get("config_sha256") != config_hash for row in csv.DictReader(handle)):
                    raise ValueError("Registry changed: use a new raw directory; never merge segment histories")
        return _collect_snapshot(api_key, config, config_hash, out_dir, validate_only, budget)


def _collect_snapshot(api_key: str, config: dict[str, Any], config_hash: str,
                      out_dir: Path, validate_only: bool, budget=None) -> tuple[int, int]:
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows, failures, validation = [], [], []

    budget_error = None
    for position, segment in enumerate(config["segments"]):
        # Bounded retries for transport/temporary server failures only.
        for attempt in range(3):
            if budget is not None:
                try:
                    budget.consume()
                except BudgetExceeded as exc:
                    budget_error = exc
                    break
            result = request_segment(api_key, segment)
            if result["ok"] or result["status"] not in (None, 429, 500, 502, 503, 504):
                break
            if attempt < 2:
                time.sleep(2 ** attempt)
        if budget_error is not None:
            failures.extend({"node_id": remaining["node_id"], "status": None,
                             "error": "local_request_budget_exhausted"}
                            for remaining in config["segments"][position:])
            break
        raw_file = raw_dir / f"{stamp}_{segment['node_id']}.json"
        raw_file.write_text(json.dumps({"segment": segment, "result": result}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not result["ok"]:
            failures.append({"node_id": segment["node_id"], "status": result["status"], "error": result["error"]})
            continue
        payload = result.get("payload")
        flow = payload.get("flowSegmentData", {}) if isinstance(payload, dict) else {}
        try:
            validate_flow(segment, flow, config.get("quality_policy", {}).get("max_anchor_distance_km", 0.5))
        except (ValueError, KeyError, TypeError) as exc:
            failures.append({"node_id": segment["node_id"], "status": 200,
                             "error": "invalid_payload", "reason": str(exc)})
            continue
        row = normalise_response(segment, result["payload"], now, config_hash, str(raw_file.relative_to(out_dir)))
        rows.append(row)
        validation.append({
            "node_id": segment["node_id"], "node_name": segment["node_name"],
            "anchor_lat": segment["lat"], "anchor_lon": segment["lon"],
            "status": "validated_response_received",
            "functional_road_class": flow.get("frc"),
            "openlr": flow.get("openlr"),
            "returned_segment_coordinates": flow.get("coordinates", {}).get("coordinate"),
            "current_speed_kmh": flow.get("currentSpeed"),
            "free_flow_speed_kmh": flow.get("freeFlowSpeed"),
            "confidence": flow.get("confidence"),
            "road_closure": flow.get("roadClosure"),
            "usable_traffic_target": flow.get("roadClosure") is False and flow.get("confidence", 0) >= config.get("quality_policy", {}).get("min_confidence", 0.5),
            "raw_response_file": str(raw_file.relative_to(out_dir)),
        })

    if validate_only:
        validation_path = out_dir / "segment_validation_pending_review.json"
        validation_path.write_text(json.dumps({
            "generated_at_utc": now.isoformat(), "config_sha256": config_hash,
            "instruction": "Review each raw response and replace pending_api_validation with approved only after checking that the returned segment is the intended road.",
            "validated_responses": validation, "failures": failures,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        append_csv(out_dir / "tomtom_hcm_segments_observed.csv", rows)
        if failures:
            with (out_dir / "collection_errors.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"timestamp_utc": now.isoformat(), "failures": failures}, ensure_ascii=False) + "\n")
    health = {
        "timestamp_utc": now.isoformat(), "config_sha256": config_hash,
        "expected_nodes": len(config["segments"]), "retrieved_nodes": len(rows),
        "usable_traffic_nodes": sum(row["usable_traffic_target"] for row in validation),
        "closed_node_ids": [row["node_id"] for row in validation if row["road_closure"]],
        "unusable_node_ids": [row["node_id"] for row in validation if not row["usable_traffic_target"]],
        "failures": failures,
    }
    health["status"] = "ok" if health["usable_traffic_nodes"] == len(config["segments"]) else "degraded"
    (out_dir / "latest_health.json").write_text(json.dumps(health, indent=2) + "\n", encoding="utf-8")
    if health["status"] != "ok":
        print(f"WARNING: usable traffic {health['usable_traffic_nodes']}/{len(config['segments'])}; "
              f"closed={health['closed_node_ids']}; failed={len(failures)}", file=sys.stderr)
    if budget_error is not None:
        # Persist successful earlier nodes and the missing reasons before
        # reporting the cap to the scheduler. Never discard a partial snapshot.
        raise budget_error
    return len(rows), len(failures)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect hourly observed TomTom traffic for 17 HCM road anchors.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--api-key", default=os.getenv("TOMTOM_API_KEY"))
    parser.add_argument("--interval-min", type=int, default=60)
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--once", action="store_true", help="Exactly one snapshot; do not sleep/repeat")
    parser.add_argument("--schedule", type=Path, help="Scheduled one-shot with bounded fast phase and request cap")
    args = parser.parse_args()

    if not args.api_key:
        print("Missing TOMTOM_API_KEY. Set it in the shell or pass --api-key.", file=sys.stderr)
        return 2
    if args.interval_min < 15:
        print("Use an interval of at least 15 minutes; hourly is recommended for the free tier.", file=sys.stderr)
        return 2
    config = load_config(args.config, require_approved=not args.validate_only)
    config_hash = config_sha256(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    budget = None
    if args.schedule:
        if not args.once or args.validate_only:
            parser.error("--schedule requires --once and cannot be used for validation probes")
        policy = json.loads(args.schedule.read_text())
        args.interval_min = interval_at(policy, datetime.now(timezone.utc))
        budget = RequestBudget(ROOT / "data/raw/tomtom_request_budget.json", int(policy["monthly_local_attempt_cap"]),
                               [ROOT / "data/raw/tomtom_hcm_segments/raw", ROOT / "data/raw/tomtom_hcm_segments_v2/raw"])
        health_path = args.out_dir / "latest_health.json"
        health = json.loads(health_path.read_text()) if health_path.exists() else None
        if not collection_due(policy, datetime.now(timezone.utc), health):
            print("Outside scheduled slot or already collected; no API requests")
            return 0

    if args.validate_only:
        ok, failed = collect_snapshot(args.api_key, config, config_hash, args.out_dir, validate_only=True)
        print(f"Validation responses: {ok}/17 success, {failed} failed. Review {args.out_dir / 'segment_validation_pending_review.json'}.")
        return 0 if ok == 17 else 1

    snapshots = 1 if args.once else max(1, int(args.hours * 60 / args.interval_min))
    requests_per_month = len(config["segments"]) * 24 * 30 * 60 // args.interval_min
    print(f"Collecting {snapshots} snapshot(s), {len(config['segments'])} anchors each; estimated monthly requests at this interval: {requests_per_month:,}.")
    total_failures = 0
    for i in range(snapshots):
        try:
            ok, failed = collect_snapshot(args.api_key, config, config_hash, args.out_dir, budget=budget)
        except BudgetExceeded as exc:
            (args.out_dir / "budget_pause.json").write_text(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "reason": str(exc)})+"\n")
            print(str(exc), file=sys.stderr)
            return 3
        print(f"snapshot {i + 1}/{snapshots}: {ok}/17 written; {failed} failures")
        total_failures += failed
        if i + 1 < snapshots:
            time.sleep(args.interval_min * 60)
    return 1 if total_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
