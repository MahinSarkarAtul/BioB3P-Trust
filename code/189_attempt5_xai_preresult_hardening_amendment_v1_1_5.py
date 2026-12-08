#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime
from pathlib import Path
import attempt5_xai_common_v1_1_5 as C

CODE_RELS = [
    "code/attempt5_xai_common_v1_1_5.py",
    "code/attempt5_xai_methods_v1_1_5.py",
    "code/189_attempt5_xai_preresult_hardening_amendment_v1_1_5.py",
    "code/190_attempt5_xai_nofit_preflight_v1_1_5.py",
    "code/191_attempt5_xai_historical_t4_canary_v1_1_5.py",
    "code/192_attempt5_xai_primary_crossfitted_v1_1_5.py",
    "code/193_attempt5_xai_primary_analyze_q1_v1_1_5.py",
    "code/194_attempt5_freeze_xai_primary_conclusions_v1_1_5.py",
    "code/195_attempt5_xai_protected_confirmatory_v1_1_5.py",
    "code/196_attempt5_xai_final_q1_v1_1_5.py",
    "code/197_pack_attempt5_xai_evidence_v1_1_5.sh",
]

def _read_v114(root: Path) -> dict:
    p=C.require(root/C.V114_CONSOLIDATED_AMEND_REL,"v1.1.4 consolidated amendment")
    o=C.read_json(p); C.verify_self_hash(o,"amendment_payload_sha256")
    if o.get("status")!="XAI_CONSOLIDATED_RUNTIME_PROVENANCE_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS":
        raise C.XAIError("v1.1.4 amendment status is not authoritative")
    return o

def build(root: Path) -> dict:
    old=_read_v114(root)
    if C.scientific_primary_outputs_present(root):
        raise C.XAIError("Scientific XAI outputs already exist; refusing pre-result v1.1.5 hardening amendment")
    code_hash={rel:C.sha256_file(C.require(root/rel,rel)) for rel in CODE_RELS}
    obj={
      "stage":C.P.STAGE,"version":C.VERSION,
      "status":"XAI_PRERESULT_RUNTIME_VALIDITY_HARDENING_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS",
      "created_local":datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
      "parent_v1_1_4_amendment_payload_sha256":old["amendment_payload_sha256"],
      "scientific_estimand_changed":False,
      "predictor_changed":False,"threshold_changed":False,"calibration_changed":False,
      "technical_execution_gate_changed":True,"gate_direction":"STRICTER",
      "introduced_before_xai_results":True,"protected_benchmark_accessed":False,
      "repairs":[
        "exact D1 lock CSV is read as strings; hexadecimal binary64 is authoritative and decimal text is independently round-trip checked",
        "query-context runtime audit expanded to all 12 feature families and exact supergroup/empty representation states",
        "permutation-Shapley state batching is sampled against singleton invocation",
        "Wilcoxon handling fails closed except for the exact all-zero paired-difference degeneracy",
        "support-stratum reporting explicitly states fold/seed-specific membership",
      ],
      "parent_locked_reproduction_ceiling":C.HIST_FIDELITY_LOCK_TOL,
      "pre_result_xai_fidelity_gate":C.HIST_PRIMARY_REQUIRED_TOL,
      "prediction_context_numerical_tolerance":C.QUERY_CONTEXT_TOL,
      "scientific_protocol_preserved":{
        "cohorts":"unchanged","groups":"unchanged","supergroups":"unchanged",
        "centered_attribution":"unchanged","faithfulness":"unchanged",
        "donor_replacement":"unchanged","permutation_shapley":"unchanged",
        "support_reliability":"unchanged","protected_role":"confirmatory only after primary freeze",
      },
      "code_sha256":dict(sorted(code_hash.items())),
    }
    obj["amendment_payload_sha256"]=C.canonical_hash(obj)
    return obj

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test:
        assert C.VERSION=="1.1.5"; assert C.HIST_PRIMARY_REQUIRED_TOL==1e-4; assert C.QUERY_CONTEXT_TOL==1e-6
        print("ATTEMPT5 XAI v1.1.5 PRE-RESULT HARDENING AMENDMENT SELF-TEST: PASS"); return 0
    root=a.root.expanduser().resolve(); out=root/C.CONSOLIDATED_AMEND_REL
    if out.exists():
        o=C.read_json(out); C.verify_self_hash(o,"amendment_payload_sha256")
        print("ATTEMPT5 XAI v1.1.5 PRE-RESULT HARDENING AMENDMENT: REUSE PASS"); print(out); print("payload_sha256:",o["amendment_payload_sha256"]); return 0
    o=build(root); C.atomic_json(out,o)
    print("="*120); print("ATTEMPT5 XAI v1.1.5 PRE-RESULT HARDENING AMENDMENT: PASS")
    print(out); print("payload_sha256:",o["amendment_payload_sha256"])
    print("Scientific estimand changed      : FALSE")
    print("Technical execution gate changed : TRUE (STRICTER)")
    print("D1 threshold/model/calibration   : UNCHANGED/UNCHANGED/UNCHANGED")
    print("Protected benchmark accessed     : FALSE")
    print("Next: run code/190_attempt5_xai_nofit_preflight_v1_1_5.py under the historical 7.1.1 overlay.")
    return 0
if __name__=="__main__": raise SystemExit(main())
