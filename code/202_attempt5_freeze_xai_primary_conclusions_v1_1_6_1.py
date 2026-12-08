#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import attempt5_xai_common_v1_1_6_1 as C


def self_test():
    o={"a":1,"b":2}; assert C.canonical_hash(o)==C.canonical_hash({"b":2,"a":1})
    print("ATTEMPT5 XAI v1.1.6.1 PRIMARY FREEZE SELF-TEST: PASS")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve(); protocol=C.load_protocol(root); pre=C.load_verified_preflight(root); can=C.load_verified_canary(root)
    q1=C.read_json(C.require(root/C.PRIMARY_Q1_V116_REL,"v1.1.6.1 primary XAI Q1 closure")); C.verify_self_hash(q1,"closure_payload_sha256")
    if q1.get("status")!="PASS" or q1.get("scientific_decision")!="PRIMARY_CROSSFITTED_XAI_COMPLETE_NO_MODEL_CHANGE": raise C.XAIError("Primary XAI Q1 closure not complete")
    if q1.get("amendment_payload_sha256")!=protocol["technical_amendment_v1_1_6_1"]["amendment_payload_sha256"]: raise C.XAIError("Primary closure amendment binding drift")
    for rel,w in q1.get("q1_artifact_sha256",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w: raise C.XAIError(f"Primary Q1 artifact drift before freeze: {rel}")
    forbidden=[root/C.PROTECTED_ATTR_REL,root/C.PROTECTED_SUPER_REL,root/C.PROTECTED_FAITH_REL,root/C.PROTECTED_SEED_ATTR_REL,root/C.PROTECTED_AUDIT_V116_REL,root/C.FINAL_Q1_V116_REL]
    if any(p.exists() for p in forbidden): raise C.XAIError("Protected/final XAI output already exists before primary-conclusion freeze")
    freeze={
        "stage":C.P.STAGE,"version":C.VERSION,"status":"PRIMARY_XAI_CONCLUSIONS_FROZEN_BEFORE_PROTECTED_CONFIRMATION",
        "created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol_lock_payload_sha256":protocol["lock_payload_sha256"],
        "amendment_payload_sha256":protocol["technical_amendment_v1_1_6_1"]["amendment_payload_sha256"],
        "preflight_payload_sha256":pre["preflight_payload_sha256"],"canary_payload_sha256":can["canary_payload_sha256"],
        "primary_q1_closure_payload_sha256":q1["closure_payload_sha256"],
        "primary_q1_closure_file_sha256":C.sha256_file(root/C.PRIMARY_Q1_V116_REL),
        "bound_primary_q1_artifact_sha256":q1["q1_artifact_sha256"],
        "frozen_methodology":protocol["explanation_layers"],"frozen_claim_boundary":q1["claim_boundary"],
        "protected_confirmation_may_only_assess_transfer":True,"protected_confirmation_may_not_change_method":True,
        "protected_confirmation_may_not_change_predictor":True,"protected_confirmation_may_not_change_threshold_or_calibration":True,
        "lock_payload_sha256":None,
    }
    freeze["lock_payload_sha256"]=C.canonical_hash({k:v for k,v in freeze.items() if k!="lock_payload_sha256"})
    C.atomic_json(root/C.PRIMARY_FREEZE_V116_REL,freeze); C.verify_self_hash(C.read_json(root/C.PRIMARY_FREEZE_V116_REL),"lock_payload_sha256")
    print("="*120); print("ATTEMPT5 XAI v1.1.6.1 PRIMARY CONCLUSIONS FREEZE: PASS"); print(root/C.PRIMARY_FREEZE_V116_REL); print("payload_sha256:",freeze["lock_payload_sha256"])
    print("Protected XAI performed before freeze: FALSE"); print("Method/predictor changes after freeze: FORBIDDEN")
    print("Next: deactivate historical PYTHONPATH overlay, then run code/203_attempt5_xai_protected_confirmatory_v1_1_6_1.py")
    return 0

if __name__=="__main__": raise SystemExit(main())
