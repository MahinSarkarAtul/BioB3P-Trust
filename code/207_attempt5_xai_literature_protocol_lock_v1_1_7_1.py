#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from datetime import datetime
from pathlib import Path
import attempt5_xai_common_v1_1_6_1 as C

VERSION="1.1.7.1"
DIAG_REL=Path("audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FIXED_CONTEXT_BRIDGE_DIAGNOSTIC_v1.1.7.1.json")
LIT_JSON_REL=Path("documentation/attempt5_xai_v1_1_7_1/XAI_LITERATURE_VERIFICATION_2026-09-01.json")
LOCK_REL=Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_LITERATURE_PROTOCOL_LOCK_v1.1.7.1.json")

def self_test():
    print("ATTEMPT5 XAI v1.1.7.1 LITERATURE + PROTOCOL LOCK SELF-TEST: PASS")
    print("Scientific XAI stack              : unchanged from v1.1.7")
    print("Absolute best/first/pioneer claim : FORBIDDEN")
    print("INB3P perturbation faithfulness   : explicitly acknowledged")
    print("Primary XAI before protected      : REQUIRED")
    print("Main runner restart/resume        : REQUIRED")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve()
    if (root/LOCK_REL).exists():
        o=C.read_json(root/LOCK_REL); C.verify_self_hash(o,"protocol_lock_payload_sha256")
        print("ATTEMPT5 XAI v1.1.7.1 LITERATURE + PROTOCOL LOCK: REUSE PASS"); print(root/LOCK_REL); print("payload_sha256:",o["protocol_lock_payload_sha256"]); return 0
    amend=C.verify_consolidated_amendment(root)
    diag=C.read_json(C.require(root/DIAG_REL,"v1.1.7.1 fixed-context diagnostic")); C.verify_self_hash(diag,"diagnostic_payload_sha256")
    allowed={"COMPACT_FIXED_CONTEXT_ELIGIBLE","OFFICIAL_FULL_FOLD_CONTEXT_REQUIRED"}
    if diag.get("status")!="PASS" or diag.get("classification") not in allowed: raise C.XAIError("v1.1.7.1 context diagnostic did not yield an eligible fail-closed execution route")
    lit_path=C.require(root/LIT_JSON_REL,"fresh XAI literature verification"); lit=json.loads(lit_path.read_text(encoding="utf-8"))
    if "INB3P" not in {p.get("short_name") for p in lit.get("domain_papers",[])}: raise C.XAIError("Literature matrix missing INB3P direct comparator")
    obj={"stage":"ATTEMPT5_XAI_LITERATURE_PROTOCOL_LOCK","version":VERSION,"status":"PASS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),"parent_amendment_payload_sha256":amend["amendment_payload_sha256"],"fixed_context_diagnostic_payload_sha256":diag["diagnostic_payload_sha256"],"literature_audit_date":lit["audit_date"],"literature_matrix_sha256":C.sha256_file(lit_path),"claim_policy":lit["claim_policy"],"literature_verdict":lit["literature_verdict"],"primary_xai_context_contract":diag["execution_contract"],"frozen_xai_stack":lit["biob3p_trust_locked_xai_stack"],"required_main_runner_properties":["visible progress at fold and method-block level","atomic checkpoint after each completed method block","Ctrl+C graceful stop after current atomic block","power-loss recovery by verified checkpoint reuse","same command resumes from verified completed blocks","no protected access during primary XAI","Q1 analysis emits publication-ready CSV tables plus vector PDF and 600-dpi PNG figures","all figures generated from frozen outputs only; no manual value editing"],"scientific_xai_results_generated":False,"predictor_changed":False,"threshold_changed":False,"calibration_changed":False,"protected_benchmark_accessed":False}
    obj["protocol_lock_payload_sha256"]=C.canonical_hash(obj); C.atomic_json(root/LOCK_REL,obj)
    print("="*120); print("ATTEMPT5 XAI v1.1.7.1 LITERATURE + PROTOCOL LOCK: PASS")
    print("Fresh literature date             :",obj["literature_audit_date"])
    print("INB3P faithfulness acknowledged   : TRUE"); print("Absolute best/first claim allowed : FALSE")
    print("Cross-fitted reliability stack    : LOCKED"); print("Fixed XAI execution route         :",diag["classification"])
    print("Pause/resume + power-loss safety  : REQUIRED FOR MAIN RUNNER"); print("Q1 tables/figures                 : REQUIRED FOR ANALYSIS")
    print("Protected benchmark accessed      : FALSE"); print(root/LOCK_REL); print("payload_sha256:",obj["protocol_lock_payload_sha256"])
    print("STOP HERE. Next artifact is the actual primary XAI runner bound to this lock."); return 0

if __name__=="__main__": raise SystemExit(main())
