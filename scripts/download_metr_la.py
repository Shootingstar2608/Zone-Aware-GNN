"""Fetch the METR-LA archive distributed by PyTorch Geometric Temporal.

Keeps external observed data separate from HCM/TomTom. Downloads only; never
installs or executes upstream code or its full-series normalization.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://anl.app.box.com/shared/static/plgsv3te0akmqluiuqva34su60nn93c2"
SOURCE = "https://github.com/benedekrozemberczki/pytorch_geometric_temporal/blob/master/torch_geometric_temporal/dataset/metr_la.py"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT/"data/raw/metr_la")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    archive = args.out_dir / "METR-LA.zip"
    if not archive.exists():
        temp = args.out_dir / "METR-LA.zip.part"
        size = 0
        with urlopen(URL, timeout=60) as response, temp.open("wb") as f:
            while block := response.read(1 << 20):
                size += len(block)
                if size > 256 * (1 << 20):
                    raise ValueError("Unexpected archive size; stopped at 256 MiB")
                f.write(block)
        if not zipfile.is_zipfile(temp):
            raise ValueError("Download is not a ZIP archive; no dataset installed")
        temp.replace(archive)
    files = {}
    with zipfile.ZipFile(archive) as z:
        for filename in ("adj_mat.npy", "node_values.npy"):
            candidates = [entry for entry in z.infolist() if Path(entry.filename).name == filename and not entry.filename.startswith("__MACOSX/")]
            if len(candidates) != 1 or candidates[0].file_size > 256 * (1 << 20):
                raise ValueError(f"Missing/ambiguous/oversized {filename}")
            destination = args.out_dir / filename
            with z.open(candidates[0]) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            files[filename] = {"sha256": sha256(destination), "bytes": destination.stat().st_size}
    manifest = {"dataset": "METR-LA", "data_source": "external_observed", "archive_url": URL,
                "source_implementation": SOURCE, "original_work": "https://github.com/liyaguang/DCRNN",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "archive_sha256": sha256(archive),
                "files": files, "license_note": "Local research copy. The loader's software MIT license is not a blanket grant for third-party data redistribution; review dataset terms before public release.",
                "warning": "No OSM zones or HCM identity; do not label this TomTom/HCM data. No upstream whole-series normalization used."}
    (args.out_dir/"source_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"archive_bytes": archive.stat().st_size, "files": files}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
