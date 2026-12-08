#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime
from pathlib import Path
import attempt5_xai_common_v1_1_6 as C

CODE_RELS = [
    "code/attempt5_xai_common_v1_1_6.py", "code/attempt5_xai_methods_v1_1_6.py",
    "code/198_attempt5_xai_historical_repro_contract_amendment_v1_1_6.py",
    "code/199_attempt5_xai_historical_t4_canary_v1_1_6.py", "code/200_attempt5_xai_primary_crossfitted_v1_1_6.py",
    "code/201_attempt5_xai_primary_analyze_q1_v1_1_6.py", "code/202_attempt5_freeze_xai_primary_conclusions_v1_1_6.py",
    "code/203_attempt5_xai_protected_confirmatory_v1_1_6.py", "code/204_attempt5_xai_final_q1_v1_1_6.py",
    "code/205_pack_attempt5_xai_evidence_v1_1_6.sh",
]

def _parent(root: Path):
    o=C.read_json(C.require(root/C.V115_CONSOLIDATED_AMEND_REL,"v1.1.5 amendment")); C.verify_self_hash(o,"amendment_payload_sha256")
    if o.get("amendment_payload_sha256")!=C.EXPECTED_V115_AMEND_PAYLOAD: raise C.XAIError("Unexpected v1.1.5 parent amendment")
    return o

def build(root: Path) -> dict:
    if C.scientific_primary_outputs_present(root): raise C.XAIError("Scientific XAI outputs already exist; refusing pre-result v1.1.6 correction")
    parent=_parent(root)
    pre=C.read_json(C.require(root/C.PREFLIGHT_REL,"v1.1.5 exhaustive no-fit preflight")); C.verify_self_hash(pre,"preflight_payload_sha256")
    if pre.get("preflight_payload_sha256")!=C.EXPECTED_V115_PREFLIGHT_PAYLOAD or pre.get("amendment_payload_sha256")!=C.EXPECTED_V115_AMEND_PAYLOAD or pre.get("status")!="PASS": raise C.XAIError("Unexpected v1.1.5 preflight evidence")
    diags=C.verify_historical_reproduction_diagnostics(root); code_hash={rel:C.sha256_file(C.require(root/rel,rel)) for rel in CODE_RELS}; rr=diags["191E"]["original_runner_vs_authoritative"]
    obj={"stage":C.P.STAGE,"version":C.VERSION,"status":"XAI_PRERESULT_HISTORICAL_REPRODUCTION_CONTRACT_CORRECTION_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS",
      "created_local":datetime.datetime.now().astimezone().isoformat(timespec="seconds"),"parent_v1_1_5_amendment_payload_sha256":parent["amendment_payload_sha256"],
      "reused_v1_1_5_nofit_preflight_payload_sha256":pre["preflight_payload_sha256"],"historical_fidelity_diagnostic_payload_sha256":diags["191D"]["payload_sha256"],
      "original_runner_diagnostic_payload_sha256":diags["191E"]["payload_sha256"],"scientific_estimand_changed":False,"predictor_changed":False,"threshold_changed":False,"calibration_changed":False,
      "technical_execution_gate_changed":True,"gate_direction":"RESTORED_TO_HISTORICALLY_LOCKED_CEILING_AFTER_PRE_RESULT_REPRO_DIAGNOSTIC","introduced_before_xai_results":True,"protected_benchmark_accessed":False,
      "retired_unsupported_probability_tolerance":C.RETIRED_UNSUPPORTED_XAI_TOL,"active_historical_probability_tolerance":C.HIST_FIDELITY_LOCK_TOL,"prediction_context_numerical_tolerance":C.QUERY_CONTEXT_TOL,
      "diagnostic_observed_original_runner_max_abs_delta":float(rr["max_abs_delta"]),"diagnostic_original_runner_d1_hard_mismatch_count":int(rr["d1_hard_mismatch_count"]),
      "evidence_basis":["three fresh same-seed historical refits were exactly identical to one another","the exact original hash-locked Stage4B3D runner reproduced the same probability offset as the XAI reconstruction under today's historical overlay","original and XAI MI700 train/validation matrices were byte-identical","original and XAI TabPFN constructor snapshots matched","the observed original-runner offset passed the frozen 0.005 historical ceiling but could not satisfy the unsupported 1e-4 gate","D1 hard decisions remained exact in the diagnostics"],
      "composite_xai_eligibility_contract":{"historical_split_and_MI700_lineage":"exact/no-fit preflight PASS","historical_probability_reproduction":"max_abs_delta <= 0.005","D1_hard_decisions":"exact equality required","query_context_runtime_equivalence":"max_abs_delta <= 1e-6","seed101_fold1_original_runner_equivalence":"hash-bound 191E diagnostic required"},
      "scientific_protocol_preserved":{"cohorts":"unchanged","groups":"unchanged","supergroups":"unchanged","centered_attribution":"unchanged","faithfulness":"unchanged","donor_replacement":"unchanged","permutation_shapley":"unchanged","support_reliability":"unchanged","protected_role":"confirmatory only after primary freeze"},"code_sha256":dict(sorted(code_hash.items()))}
    obj["amendment_payload_sha256"]=C.canonical_hash(obj); return obj

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test:
        assert C.VERSION=="1.1.6"; assert C.RETIRED_UNSUPPORTED_XAI_TOL==1e-4; assert C.HIST_PRIMARY_REQUIRED_TOL==C.HIST_FIDELITY_LOCK_TOL==0.005; assert C.QUERY_CONTEXT_TOL==1e-6
        print("ATTEMPT5 XAI v1.1.6 HISTORICAL REPRODUCTION CONTRACT AMENDMENT SELF-TEST: PASS"); return 0
    root=a.root.expanduser().resolve(); out=root/C.CONSOLIDATED_AMEND_REL
    if out.exists():
        o=C.verify_consolidated_amendment(root); print("ATTEMPT5 XAI v1.1.6 HISTORICAL REPRODUCTION CONTRACT AMENDMENT: REUSE PASS"); print(out); print("payload_sha256:",o["amendment_payload_sha256"]); return 0
    o=build(root); C.atomic_json(out,o); C.verify_consolidated_amendment(root)
    print("="*120); print("ATTEMPT5 XAI v1.1.6 HISTORICAL REPRODUCTION CONTRACT AMENDMENT: PASS"); print(out); print("payload_sha256:",o["amendment_payload_sha256"])
    print("Scientific estimand changed       : FALSE"); print("Predictor/threshold/calibration   : UNCHANGED/UNCHANGED/UNCHANGED"); print("Unsupported 1e-4 gate retired    : TRUE"); print("Historical probability ceiling   : 0.005 (frozen parent contract)"); print("Exact D1 hard decisions required : TRUE"); print("Query-context gate               : <= 1e-6"); print("v1.1.5 no-fit preflight reused   : TRUE"); print("Protected benchmark accessed     : FALSE"); print("Next: run code/199_attempt5_xai_historical_t4_canary_v1_1_6.py under the historical 7.1.1 overlay."); return 0
if __name__=="__main__": raise SystemExit(main())
