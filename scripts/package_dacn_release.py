#!/usr/bin/env python3
"""Package an allowlisted public-code/synthetic-data artifact, excluding observed raw data."""
from pathlib import Path
import hashlib
import json
import zipfile
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    files=set()
    for folder in ['benchmark','models','utils','scripts','tests']:
        files.update(p for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts)
    for folder in ['configs','docs/release_20261219','data/samples/dacn_synthetic','data/schema']:
        files.update(p for p in (ROOT/folder).rglob('*') if p.is_file())
    for name in ['README.md','DATA_CARD.md','requirements-release.txt','pytest.ini',
                 'data/generated/hcm_sim_v2/hcm_sim_traffic.csv',
                 'data/generated/hcm_sim_v2/hcm_sim_traffic.meta.json',
                 'data/processed/hcm_sim_v2/graph_dataset.pt']:
        files.add(ROOT/name)
    files.update(ROOT.glob('3.*docx'))
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    artifact=ROOT/'artifacts/dacn_release_20261219.zip';artifact.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(artifact,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(files):archive.write(p,p.relative_to(ROOT))
        archive.writestr('ARTIFACT_MANIFEST.json',json.dumps(manifest,indent=2))
        archive.writestr('START_HERE.txt',
            'Read docs/release_20261219/README.md and ACCEPTANCE.md.\n'
            'Offline sample: python scripts/reproduce_dacn_sample.py\n'
            'Full synthetic benchmark: python scripts/run_dacn_release.py --config configs/dacn_public.json\n'
            'Historical observed data is NOT included. Source/license limits are in SOURCE_REGISTER.md.\n'
            'This local delivery archive is not a grant of redistribution rights.\n')
    with zipfile.ZipFile(artifact) as archive:
        assert archive.testzip() is None
        for name,expected in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==expected
    print(json.dumps({'artifact':str(artifact),'bytes':artifact.stat().st_size,'files':len(files),
                      'sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}))
