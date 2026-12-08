#!/usr/bin/env python3
"""Optional cleanup: remove only superseded active v1 heavy runners after v2 lock.

Preserves v1 protocol lock, technical amendment, canary evidence, and common
utilities used as v2 dependencies. Writes a deletion manifest before deleting.
"""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import attempt5_raic_next_v2 as V

EXPECTED={
"code/153_attempt5_raic_seed101_gate_v1.py":"6d95c76b05fbb0875ee6dc889fc0c2af61eec467c06d668d3a8cdeb9ba2cf715",
"code/154_attempt5_raic_full_crossfitted_v1.py":"456ad9f8b7eb8f9c7922eb551765e52c3c625f8fffe0fb43e45a68f1c3456793",
"code/155_attempt5_raic_final_analyze_q1_v1.py":"16657ead6e192b44a70730d10be0097ef6c63625a632d9dfafe91e467579a00e",
"code/156_pack_attempt5_raic_evidence_v1.sh":"020c1e796e0a12af7a6649be20dd84f7e2b397efdb3165f695a856c8a39a333e",
}

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=V.ROOT_DEFAULT);ap.add_argument("--execute",action="store_true");a=ap.parse_args();root=a.root.expanduser().resolve();lock=V.load_v2_lock(root)
 found={}
 for rel,want in EXPECTED.items():
  p=root/rel
  if p.is_file():
   h=V.sha256_file(p)
   if h!=want: raise V.V2Error(f"Refusing cleanup; unexpected bytes: {rel} {h}")
   found[rel]=h
 manifest=root/"audits/attempt5_raic_v2/RAIC_V1_SUPERSEDED_RUNNER_CLEANUP_MANIFEST.json"
 obj={"stage":V.STAGE,"status":"READY_TO_DELETE" if not a.execute else "DELETED","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),"v2_lock_payload_sha256":lock["lock_payload_sha256"],"protected_benchmark_accessed":False,"files":found,"preserved":[str(V.PARENT_LOCK_REL),str(V.PARENT_AMEND_REL),str(V.PARENT_CANARY_REL),"code/attempt5_raic_common_v1.py","code/149_attempt5_raic_common_v1.py","code/150_attempt5_lock_raic_protocol_v1.py","code/151_attempt5_raic_geometry_preflight_v1.py","code/152_attempt5_raic_runtime_canary_v1.py"]}
 if a.execute:
  manifest.parent.mkdir(parents=True,exist_ok=True)
  # Manifest is written first so the exact deleted hashes are retained.
  obj["manifest_payload_sha256"]=V.canonical_hash(obj);V.atomic_json(manifest,obj)
  for rel in found:(root/rel).unlink()
  print("Superseded v1 heavy runners deleted:",len(found));print(manifest)
 else:
  print("DRY RUN — nothing deleted")
  for rel in found:print(rel,found[rel])
  print("To delete these exact superseded runners: add --execute")
 return 0
if __name__=="__main__":raise SystemExit(main())
