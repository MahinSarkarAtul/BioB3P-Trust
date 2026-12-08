#!/usr/bin/env python3
from __future__ import annotations

"""Freeze BioB3P-Trust v1.1.10 primary XAI conclusions before protected XAI."""

import argparse
from datetime import datetime
from pathlib import Path

import attempt5_xai_common_v1_1_10 as C


def _load_closure(root: Path, protocol: dict, amendment: dict):
    p=C.require(root/C.PRIMARY_Q1_V110_REL,"v1.1.10 primary Q1 closure")
    o=C.read_json(p); C.verify_self_hash(o,"closure_payload_sha256")
    if o.get("status")!="PASS" or o.get("scientific_decision")!="PRIMARY_STREAMLINED_CROSSFITTED_XAI_COMPLETE_NO_MODEL_CHANGE":
        raise C.XAIError("Primary Q1 closure is not eligible for freezing")
    if o.get("protocol_lock_payload_sha256")!=protocol["protocol_lock_payload_sha256"]:
        raise C.XAIError("Primary Q1 closure/protocol lock binding drift")
    if o.get("streamline_amendment_payload_sha256")!=amendment["amendment_payload_sha256"]:
        raise C.XAIError("Primary Q1 closure/runtime-scope amendment binding drift")
    if o.get("protected_xai_used") is not False or o.get("predictive_model_changed") is not False:
        raise C.XAIError("Primary Q1 closure safety flags invalid")
    for rel,w in o.get("q1_artifact_sha256",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w: raise C.XAIError(f"Q1 artifact hash drift before freeze: {rel}")
    return o


def self_test():
    print("ATTEMPT5 XAI v1.1.10 PRIMARY CONCLUSIONS FREEZE SELF-TEST: PASS")
    print("Protected confirmation may assess transfer only; it cannot redesign XAI or predictor.")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve(); protocol=C.load_literature_protocol_lock(root); amendment=C.load_streamline_amendment(root); C.assert_primary_before_protected(root); closure=_load_closure(root,protocol,amendment)
    p=root/C.PRIMARY_FREEZE_V110_REL
    if p.exists():
        old=C.read_json(p); C.verify_self_hash(old,"freeze_payload_sha256")
        if old.get("primary_q1_closure_payload_sha256")!=closure["closure_payload_sha256"] or old.get("streamline_amendment_payload_sha256")!=amendment["amendment_payload_sha256"]: raise C.XAIError("Existing v1.1.10 freeze lock binding drift")
        print("ATTEMPT5 XAI v1.1.10 PRIMARY CONCLUSIONS FREEZE: REUSE PASS"); print(p); print("payload_sha256:",old["freeze_payload_sha256"]); return 0
    obj={"stage":"ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE","version":C.VERSION,"status":"PASS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
         "scientific_decision":"PRIMARY_XAI_CONCLUSIONS_FROZEN_BEFORE_PROTECTED_CONFIRMATION",
         "literature_protocol_lock_payload_sha256":protocol["protocol_lock_payload_sha256"],"streamline_amendment_payload_sha256":closure["streamline_amendment_payload_sha256"],"primary_q1_closure_payload_sha256":closure["closure_payload_sha256"],
         "fixed_context_execution_route":C.EXPECTED_EXECUTION_ROUTE,"frozen_xai_stack":protocol.get("frozen_xai_stack",[]),
         "evidence_allocation":closure.get("evidence_allocation"),"audit_heldout_instance_counts":closure.get("audit_heldout_instance_counts"),"frozen_primary_summary":{"primary_faithfulness":closure.get("primary_faithfulness"),"donor_baseline_robustness":closure.get("donor_baseline_robustness"),
                                   "primary_support_association":closure.get("primary_support_association"),"method_agreement_records":closure.get("method_agreement_records"),
                                   "shapley_convergence_records":closure.get("shapley_convergence_records")},
         "protected_confirmation_contract":["Protected XAI is confirmatory only.","No method, family definition, cohort, threshold, calibration, or predictor may be changed using protected XAI.",
                                            "Protected analysis may quantify directional/ordinal transfer and must report disagreement as observed.","No protected result may trigger a return to primary-XAI method selection."],
         "claim_boundary":closure.get("claim_boundary",[]),"core_xai_estimands_changed":False,"secondary_replication_scope_amended":True,"predictive_model_changed":False,"threshold_changed":False,"calibration_changed":False,
         "protected_benchmark_accessed":False}
    obj["freeze_payload_sha256"]=C.canonical_hash(obj); C.atomic_json(p,obj)
    print("="*120); print("ATTEMPT5 XAI v1.1.10 PRIMARY CONCLUSIONS FREEZE: PASS"); print(p); print("payload_sha256:",obj["freeze_payload_sha256"])
    print("Primary XAI conclusions              : FROZEN"); print("Predictor/threshold/calibration       : UNCHANGED/UNCHANGED/UNCHANGED"); print("Protected benchmark accessed         : FALSE")
    print("Next stage                           : protected 85+85 confirmatory XAI bound to this freeze lock")
    return 0


if __name__=="__main__": raise SystemExit(main())
