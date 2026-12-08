#!/usr/bin/env python3
"""
Hash Stage 4A protocol/code artifacts after copying them into the project.
"""
from pathlib import Path
import hashlib, json, time

ROOT=Path.home()/"BioB3P_Trust"
FILES=[
    ROOT/"protocols"/"DATA_PROCESSING_PROTOCOL_v1.0.md",
    ROOT/"protocols"/"MODEL_SELECTION_PROTOCOL_v1.0.yaml",
    ROOT/"protocols"/"BIOCORE_FEATURE_SPEC_v1.0.yaml",
    ROOT/"code"/"11_genealogy_audit_v1.py",
    ROOT/"code"/"12_b3bpfn_artifact_audit_v1.py",
    ROOT/"code"/"13_biocore_provenance_audit_v1.py",
    ROOT/"code"/"14_richrep_preflight_v1.py",
]
OUT=ROOT/"locks"/"stage4a_v1_4"
OUT.mkdir(parents=True,exist_ok=True)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

missing=[str(p) for p in FILES if not p.exists()]
if missing:
    raise SystemExit("Missing files:\n"+"\n".join(missing))

rows=[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size} for p in FILES]
lock={
    "lock_name":"BioB3P-Trust Stage4A v1.4",
    "timestamp_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "files":rows,
    "note":"Any change to these files after this lock requires a new protocol version.",
}
path=OUT/"STAGE4A_PROTOCOL_CODE_LOCK.json"
path.write_text(json.dumps(lock,indent=2))
(OUT/"STAGE4A_PROTOCOL_CODE_LOCK.sha256").write_text(f"{sha(path)}  {path.name}\n")
print(path)
print("STAGE4A LOCK: PASS")
