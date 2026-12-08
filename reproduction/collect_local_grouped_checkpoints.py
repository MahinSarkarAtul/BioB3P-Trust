#!/usr/bin/env python3
"""Optional author-side export; only verified grouped prediction/selector NPZs, no weights or raw data."""
import argparse,csv,hashlib,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1];src=a.project.resolve();out=a.out.resolve();
if out.exists():raise SystemExit('Choose a new export directory (refusing overwrite).')
rows=[r for r in csv.DictReader((root/'evidence/replay_input_requirements.csv').open()) if r['path_relative_to_project'].startswith(('results/BioB3P_Gate04_grouped_v1/','results/BioB3P_Gate03_pilot_safc3le1/')) and r['path_relative_to_project'].endswith('.npz')]
if len(rows)!=101:raise SystemExit('Unexpected checkpoint count')
for r in rows:
 q=src/r['path_relative_to_project'];h=hashlib.sha256(q.read_bytes()).hexdigest()
 if h!=r['expected_sha256']:raise SystemExit('Hash mismatch: '+str(q))
for r in rows:
 rel=r['path_relative_to_project'];q=out/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src/rel,q)
print('CHECKPOINT_EXPORT_PASS: 101 exact NPZ files in',out)
