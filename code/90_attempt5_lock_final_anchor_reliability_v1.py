#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime, json
from pathlib import Path
import attempt5_reliability_common_v1 as r

CODE_RELS = [
    Path("code/attempt5_reliability_common_v1.py"),
    Path("code/90_attempt5_lock_final_anchor_reliability_v1.py"),
    Path("code/91_attempt5_final_anchor_reliability_preflight_v1.py"),
    Path("code/92_attempt5_calibration_reliability_v1.py"),
    Path("code/93_attempt5_calibration_reliability_q1_v1.py"),
    Path("code/94_pack_attempt5_calibration_reliability_evidence_v1.sh"),
]
PARENT_RELS = [r.D1_LOCK_REL,r.D1_AUDIT_REL,r.D1_PAIRED_REL,r.T4_OOF_REL,r.NONLOCAL_LOCK_REL,r.NONLOCAL_AUDIT_REL,r.NONLOCAL_Q1_REL]

def build(root:Path)->dict:
    parents=r.load_parent_chain(root,verify_state_hashes=True)
    hashes={}
    for rel in CODE_RELS+PARENT_RELS:
        p=r.require(root/rel)
        hashes[str(rel)]=r.sha256_file(p)
    lock={
        "stage":r.STAGE,"version":r.VERSION,"status":"LOCKED_BEFORE_CALIBRATION_RELIABILITY",
        "created_local":datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "final_performance_freeze":{
            "anchor":"T4 + D1",
            "anchor_source":"five-seed Stage4B3D T4 probabilities + promoted nested D1 target-prior threshold policy",
            "official_five_seed_target_mcc":float(parents["d1_audit"]["fold_level_descriptive"]["D1_target_mcc"]["mean"]),
            "official_five_seed_target_mcc_sd":float(parents["d1_audit"]["fold_level_descriptive"]["D1_target_mcc"]["sd"]),
            "performance_search_closed_by":"DO_NOT_PROMOTE_NONLOCALPAIR",
            "performance_search_reopen_allowed":False,
        },
        "calibration_spec":r.CALIBRATION_SPEC,
        "forbidden":r.FORBIDDEN,
        "input_and_code_sha256":hashes,
        "protected_benchmark_accessed":False,
    }
    lock["lock_payload_sha256"]=r.canonical_hash(lock)
    return lock

def verify_existing(path:Path, expected:dict)->None:
    obj=r.read_json(path); stored=r.verify_self_hash(obj,"lock_payload_sha256")
    for k in ["stage","version","final_performance_freeze","calibration_spec","forbidden","input_and_code_sha256","protected_benchmark_accessed"]:
        if obj.get(k)!=expected.get(k): raise r.ReliabilityError(f"Existing reliability lock differs in {k}; version instead of overwrite")
    print("REUSE: existing immutable reliability lock is valid")
    print(f"lock_payload_sha256={stored}")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=r.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
    expected=build(root); out=root/r.LOCK_REL
    if out.exists(): verify_existing(out,expected); return
    r.atomic_json(out,expected)
    print("ATTEMPT5 FINAL PERFORMANCE FREEZE + RELIABILITY LOCK: CREATED")
    print(f"lock={out}")
    print(f"lock_payload_sha256={expected['lock_payload_sha256']}")
    print("Final performance anchor : T4 + D1")
    print("Performance search        : CLOSED")
    print("Calibration fitting       : outer-training inner-OOF only")
    print("D1 hard decisions         : FROZEN / invariant")
    print("Protected benchmark       : NOT ACCESSED")
if __name__=="__main__": main()
