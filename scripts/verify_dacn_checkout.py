#!/usr/bin/env python3
"""Create a local release snapshot commit, clone it, and reproduce the public sample.

The main repository's Git metadata is untouched. Uses the current interpreter;
this is a clean-checkout check, not a fresh dependency installation test.
"""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.release_data import write_json


def run():
    base=ROOT/'data/release_private'
    base.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='checkout-',dir=base))
    source=work/'snapshot';source.mkdir()
    for directory in ('benchmark','models','utils','scripts'):
        for path in (ROOT/directory).rglob('*.py'):
            if '__pycache__' in path.parts:continue
            target=source/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
    shutil.copytree(ROOT/'data/samples/dacn_synthetic',source/'data/samples/dacn_synthetic')
    shutil.copy2(ROOT/'requirements-release.txt',source/'requirements-release.txt')
    subprocess.run(['git','init','-q',str(source)],check=True)
    subprocess.run(['git','-C',str(source),'add','.'],check=True)
    subprocess.run(['git','-C',str(source),'-c','user.name=DACN local verification',
                    '-c','user.email=verification@localhost','commit','-qm','Release reproduction snapshot'],check=True)
    clone=work/'clone'
    subprocess.run(['git','clone','-q','--no-local',str(source),str(clone)],check=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    source_result=work/'source_result.json';clone_result=work/'clone_result.json'
    for cwd,result in [(ROOT,source_result),(clone,clone_result)]:
        subprocess.run([sys.executable,'scripts/reproduce_dacn_sample.py','--out',str(result)],
                       cwd=cwd,env=env,check=True)
    a,b=(json.loads(p.read_text()) for p in (source_result,clone_result))
    comparisons={key:a[key]==b[key] for key in ('mask_hash','scaler','splits','prediction_hash')}
    if not all(comparisons.values()):raise RuntimeError(comparisons)
    write_json(ROOT/'docs/release_20261219/reproduction_check.json',{
      'status':'passed','checks':comparisons,'python':sys.version,
      'snapshot_commit':subprocess.check_output(['git','-C',str(clone),'rev-parse','HEAD'],text=True).strip(),
      'scope':'clean local Git clone of release code + synthetic sample, same installed dependencies',
      'not_verified':'fresh environment package installation; full 740-run matrix in second checkout',
      'work_directory':str(work)})
    print('Clean checkout reproduction passed')


if __name__=='__main__':run()
