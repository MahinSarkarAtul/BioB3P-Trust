#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import attempt5_xai_common_v1_1 as C

def self_test():
    o={"a":1,"b":2};h=C.canonical_hash(o);assert h==C.canonical_hash({"b":2,"a":1});print("ATTEMPT5 XAI v1.1 PRIMARY FREEZE SELF-TEST: PASS")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test();return 0
    root=a.root.expanduser().resolve();protocol=C.load_protocol(root);q1=C.read_json(C.require(root/C.PRIMARY_Q1_REL,"primary XAI Q1 closure"))
    if q1.get("status")!="PASS" or q1.get("scientific_decision")!="PRIMARY_CROSSFITTED_XAI_COMPLETE_NO_MODEL_CHANGE":raise C.XAIError("Primary XAI Q1 closure not complete")
    stored=q1.get("closure_payload_sha256");cp=dict(q1);cp.pop("closure_payload_sha256",None)
    if C.canonical_hash(cp)!=stored:raise C.XAIError("Primary XAI Q1 closure self-hash invalid")
    for rel,w in q1.get("q1_artifact_sha256",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w:raise C.XAIError(f"Primary Q1 artifact drift before protected confirmation: {rel}")
    # Ensure no protected XAI output exists yet; this freeze must truly predate confirmatory XAI.
    offenders=[]
    for p in [root/C.PROTECTED_ATTR_REL,root/C.PROTECTED_SUPER_REL,root/C.PROTECTED_FAITH_REL,root/C.PROTECTED_SEED_ATTR_REL,root/C.PROTECTED_AUDIT_REL,root/C.FINAL_Q1_REL]:
        if p.exists():offenders.append(str(p))
    if offenders:raise C.XAIError("Protected/final XAI artifacts already exist before primary-conclusion freeze: "+", ".join(offenders))
    freeze={"stage":C.STAGE,"version":C.VERSION,"status":"PRIMARY_XAI_CONCLUSIONS_FROZEN_BEFORE_PROTECTED_CONFIRMATION","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),"protocol_lock_payload_sha256":protocol["lock_payload_sha256"],"primary_q1_closure_payload_sha256":stored,"primary_q1_closure_file_sha256":C.sha256_file(root/C.PRIMARY_Q1_REL),"bound_primary_q1_artifact_sha256":q1["q1_artifact_sha256"],"frozen_methodology":protocol["explanation_layers"],"frozen_claim_boundary":q1["claim_boundary"],"protected_confirmation_may_only_assess_transfer":True,"protected_confirmation_may_not_change_method":True,"protected_confirmation_may_not_change_predictor":True,"lock_payload_sha256":None}
    freeze["lock_payload_sha256"]=C.canonical_hash({k:v for k,v in freeze.items() if k!="lock_payload_sha256"});C.atomic_json(root/C.PRIMARY_FREEZE_REL,freeze);C.verify_self_hash(C.read_json(root/C.PRIMARY_FREEZE_REL),"lock_payload_sha256")
    print("="*108);print("ATTEMPT5 XAI v1.1 PRIMARY CONCLUSIONS FREEZE: PASS");print(root/C.PRIMARY_FREEZE_REL);print("payload_sha256:",freeze["lock_payload_sha256"]);print("Protected XAI performed before freeze: FALSE");print("Method/predictor changes after freeze: FORBIDDEN");print("Next: python code/171_attempt5_xai_protected_confirmatory_v1_1.py")
    return 0
if __name__=="__main__":raise SystemExit(main())
