"""Refresh local hourly/15-minute views after scheduled collection; no API calls."""
from pathlib import Path
from datetime import datetime, timezone
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for interval, tin, tout, name in [(60, 6, 3, "live_hourly"), (15, 24, 12, "live_15min")]:
        output = ROOT / "data/processed/hcm_real_tomtom_v2" / name
        subprocess.run([sys.executable, str(ROOT/"scripts/build_hcm_real_canonical.py"),
                        "--config", str(ROOT/"data/config/hcm_tomtom_segments.v2.json"),
                        "--raw-csv", str(ROOT/"data/raw/tomtom_hcm_segments_v2/tomtom_hcm_segments_observed.csv"),
                        "--errors-jsonl", str(ROOT/"data/raw/tomtom_hcm_segments_v2/collection_errors.jsonl"),
                        "--output-dir", str(output), "--dataset-version", "v2-"+name,
                        "--interval-min", str(interval), "--end-utc", datetime.now(timezone.utc).isoformat()],
                       check=True, stdout=subprocess.DEVNULL)
        result = subprocess.run([sys.executable, str(ROOT/"scripts/build_hcm_real_windows.py"),
                                 "--canonical", str(output/"hcm_real_tomtom_canonical.csv"),
                                 "--out-dir", str(output/"windows"), "--interval-min", str(interval),
                                 "--t-in", str(tin), "--t-out", str(tout)], stdout=subprocess.DEVNULL)
        if result.returncode not in (0, 2):
            return result.returncode
        print(f"{name}: {'pilot splits available' if result.returncode == 0 else 'accumulating history; report refreshed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
