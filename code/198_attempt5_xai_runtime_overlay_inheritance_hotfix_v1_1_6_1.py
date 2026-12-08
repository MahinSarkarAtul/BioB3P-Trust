#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime
from pathlib import Path
import attempt5_xai_common_v1_1_6_1 as C

CODE_RELS = [
    "code/attempt5_xai_common_v1_1_6_1.py", "code/attempt5_xai_methods_v1_1_6_1.py",
    "code/198_attempt5_xai_runtime_overlay_inheritance_hotfix_v1_1_6_1.py",
    "code/199_attempt5_xai_historical_t4_canary_v1_1_6_1.py",
    "code/200_attempt5_xai_primary_crossfitted_v1_1_6_1.py",
    "code/201_attempt5_xai_primary_analyze_q1_v1_1_6_1.py",
    "code/202_attempt5_freeze_xai_primary_conclusions_v1_1_6_1.py",
    "code/203_attempt5_xai_protected_confirmatory_v1_1_6_1.py",
    "code/204_attempt5_xai_final_q1_v1_1_6_1.py",
    "code/205_pack_attempt5_xai_evidence_v1_1_6_1.sh",
]

def build(root: Path) -> dict:
    if C.scientific_primary_outputs_present(root):
        raise C.XAIError("Scientific XAI outputs already exist; refusing pre-result v1.1.6.1 hotfix")
    parent=C._verified_inherited_v116_parent(root)
    diags=C.verify_historical_reproduction_diagnostics(root)
    code_hash={rel:C.sha256_file(C.require(root/rel,rel)) for rel in CODE_RELS}
    obj={
      "stage":C.P.STAGE,"version":C.VERSION,
      "status":"XAI_PRERESULT_RUNTIME_OVERLAY_INHERITANCE_HOTFIX_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS",
      "created_local":datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
      "parent_v1_1_6_amendment_payload_sha256":C.EXPECTED_V116_AMEND_PAYLOAD,
      "historical_fidelity_diagnostic_payload_sha256":diags["191D"]["payload_sha256"],
      "original_runner_diagnostic_payload_sha256":diags["191E"]["payload_sha256"],
      "scientific_estimand_changed":False,"predictor_changed":False,"threshold_changed":False,"calibration_changed":False,
      "historical_reproduction_contract_changed":False,"runtime_overlay_inheritance_fixed":True,
      "technical_bug":"v1.1.6.0 read the raw v1.1.5 amendment instead of its v1.1.4-inherited merged view; historical_runtime_overlay was therefore absent and Path('') resolved to the project working directory",
      "corrected_behavior":"explicit immutable v1.1.4 -> v1.1.5 -> v1.1.6 -> v1.1.6.1 read-only amendment merge preserves historical_runtime_overlay before runtime validation",
      "active_historical_probability_tolerance":C.HIST_FIDELITY_LOCK_TOL,
      "exact_d1_hard_decisions_required":True,"prediction_context_numerical_tolerance":C.QUERY_CONTEXT_TOL,
      "protected_benchmark_accessed":False,"introduced_before_xai_results":True,
      "code_sha256":dict(sorted(code_hash.items())),
    }
    obj["amendment_payload_sha256"]=C.canonical_hash(obj)
    return obj

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test:
        assert C.VERSION=="1.1.6.1" and C.HIST_PRIMARY_REQUIRED_TOL==0.005 and C.QUERY_CONTEXT_TOL==1e-6
        print("ATTEMPT5 XAI v1.1.6.1 RUNTIME-OVERLAY INHERITANCE HOTFIX AMENDMENT SELF-TEST: PASS"); return 0
    root=a.root.expanduser().resolve(); out=root/C.CONSOLIDATED_AMEND_REL
    if out.exists():
        o=C.verify_consolidated_amendment(root); print("ATTEMPT5 XAI v1.1.6.1 RUNTIME-OVERLAY INHERITANCE HOTFIX AMENDMENT: REUSE PASS"); print(out); print("payload_sha256:",o["amendment_payload_sha256"]); return 0
    o=build(root); C.atomic_json(out,o); C.verify_consolidated_amendment(root)
    print("="*120); print("ATTEMPT5 XAI v1.1.6.1 RUNTIME-OVERLAY INHERITANCE HOTFIX AMENDMENT: PASS"); print(out); print("payload_sha256:",o["amendment_payload_sha256"])
    print("Scientific estimand changed       : FALSE"); print("Predictor/threshold/calibration   : UNCHANGED/UNCHANGED/UNCHANGED")
    print("Historical reproduction contract : UNCHANGED (<=0.005 + exact D1 decisions)"); print("Runtime overlay inheritance fixed: TRUE")
    print("Protected benchmark accessed     : FALSE"); print("Next: run code/199_attempt5_xai_historical_t4_canary_v1_1_6_1.py under historical overlay."); return 0
if __name__=="__main__": raise SystemExit(main())
