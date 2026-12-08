#!/usr/bin/env python3
from __future__ import annotations

"""Runtime-only scope amendment for BioB3P-Trust XAI v1.1.10.

This amendment is created after the user safely stopped the first v1.1.9 audit
fold at a committed atomic boundary.  The decision is based only on runtime /
checkpoint metadata (elapsed seconds, block names, acceleration fallback), not
on scientific XAI values.  It therefore changes replication depth/allocation,
not the frozen predictor, threshold, calibration, feature families, primary
cohort, or interpretation semantics.
"""

import argparse
from pathlib import Path
import json
import statistics

import attempt5_xai_common_v1_1_10 as C

V119_RESULT_REL = Path("results/attempt5_xai_faithfulness_v1_1/primary_crossfitted_v1_1_9")
V119_RUN_COMPLETE = V119_RESULT_REL / "ATTEMPT5_XAI_PRIMARY_RUN_COMPLETE_v1.1.9.json"
V119_Q1_CLOSURE = Path("reports/attempt5_xai_faithfulness_v1_1/primary_q1_v1_1_9/ATTEMPT5_XAI_PRIMARY_Q1_CLOSURE_v1.1.9.json")
V119_FREEZE = Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.9.json")
V119_EFF = Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PRE_RESULT_EFFICIENCY_SCOPE_AMENDMENT_v1.1.9.json")


def _runtime_manifest(root: Path) -> dict:
    if (root / V119_RUN_COMPLETE).exists() or (root / V119_Q1_CLOSURE).exists() or (root / V119_FREEZE).exists():
        raise C.XAIError("v1.1.10 runtime streamlining is valid only before v1.1.9 run-complete/Q1-analysis/freeze")
    fold = root / V119_RESULT_REL / "folds/seed_0101/fold_01"
    audits = sorted((fold / "subblock_audits").glob("*.json")) if fold.exists() else []
    rec=[]
    for p in audits:
        o=C.read_json(p); C.verify_self_hash(o,"subblock_audit_payload_sha256")
        if o.get("status")!="PASS": raise C.XAIError(f"Non-PASS v1.1.9 subblock audit: {p}")
        bridge=(o.get("acceleration_bridge") or {}) if o.get("block")=="baseline" else {}
        # v1.1.9 baseline audit intentionally stored the execution model inside
        # acceleration_bridge, while family/faithfulness audits stored it at
        # top level.  Normalize those two audit layouts without reading the
        # scientific CSV values.
        execution_model=o.get("execution_model") or bridge.get("execution_model")
        rec.append({
            "audit_relative_path":str(p.relative_to(root)),
            "audit_sha256":C.sha256_file(p),
            "block":str(o.get("block")),
            "block_key":str(o.get("block_key")),
            "elapsed_seconds":float(o.get("elapsed_seconds",0.0)),
            "data_sha256":str(o.get("data_sha256")),
            "rows":int(o.get("rows",-1)),
            "execution_model":execution_model,
            "acceleration_status":bridge.get("status") if o.get("block")=="baseline" else None,
            "acceleration_selected_fit_mode":bridge.get("selected_fit_mode") if o.get("block")=="baseline" else None,
        })
    if len(rec) < 20:
        raise C.XAIError(f"Expected at least 20 safely committed v1.1.9 subblocks from the observed stop; found {len(rec)}")
    needed={("baseline","fixed_context"),("supergroup","exact_two_player"),("faithfulness","MoDSF"),("faithfulness","Random_3")}
    have={(r["block"],r["block_key"]) for r in rec}
    if not needed.issubset(have):
        raise C.XAIError("Observed v1.1.9 runtime checkpoint pattern is incomplete; refusing to infer the documented runtime-only trigger")
    baseline=[r for r in rec if r["block"]=="baseline" and r["block_key"]=="fixed_context"]
    if (len(baseline)!=1
        or baseline[0].get("execution_model")!="historical_low_memory"
        or baseline[0].get("acceleration_status")!="FALLBACK_HISTORICAL_REQUIRED"
        or baseline[0].get("acceleration_selected_fit_mode")!="low_memory"):
        raise C.XAIError("Observed v1.1.9 run did not establish the documented historical-low-memory acceleration fallback")
    faith=[r["elapsed_seconds"] for r in rec if r["block"]=="faithfulness" and r["elapsed_seconds"]>0]
    fam=[r["elapsed_seconds"] for r in rec if r["block"]=="family" and r["elapsed_seconds"]>0]
    return {
        "committed_subblocks_observed":len(rec),
        "subblock_runtime_metadata":rec,
        "median_family_block_seconds":float(statistics.median(fam)) if fam else None,
        "median_faithfulness_block_seconds":float(statistics.median(faith)) if faith else None,
        "scientific_csv_values_read_by_amendment":False,
    }


def amendment_object(protocol:dict, runtime:dict) -> dict:
    return {
        "stage":"ATTEMPT5_XAI_RUNTIME_SCOPE_AMENDMENT",
        "version":C.VERSION,
        "status":"PASS",
        "technical_hotfix":"v1.1.10.1_RUNTIME_METADATA_NORMALIZATION",
        "scientific_decision":"FINAL_STREAMLINED_REPLICATION_ALLOCATION_LOCKED_FROM_RUNTIME_METADATA_ONLY",
        "parent_literature_protocol_lock_payload_sha256":protocol["protocol_lock_payload_sha256"],
        "parent_v1_1_9_efficiency_amendment_payload_sha256":C.PARENT_V119_EFFICIENCY_AMENDMENT_PAYLOAD,
        "fixed_context_diagnostic_payload_sha256":C.EXPECTED_FIXED_CONTEXT_DIAG_PAYLOAD,
        "trigger":"SAFE_STOP_AFTER_OBSERVED_HISTORICAL_LOW_MEMORY_RUNTIME_BECAME_DISPROPORTIONATE",
        "scope_decision_uses_scientific_values":False,
        "partial_scientific_outputs_exist_but_are_not_analyzed":True,
        "runtime_evidence":runtime,
        "predictor_changed":False,"threshold_changed":False,"calibration_changed":False,
        "feature_family_partition_changed":False,"primary_cohort_changed":False,
        "protected_benchmark_accessed":False,
        "execution_policy":"HISTORICAL_LOW_MEMORY_AUTHORITY_DIRECT; acceleration re-probing disabled after first real fold failed the strict bridge",
        "allocation":{
            "core_25_fold":"baseline + 12-family attribution + exact RichRep/ESM2 two-player Shapley on all 25 folds",
            "faithfulness_5_seed":"7 centered strategies on outer fold 1 of all 5 frozen seeds",
            "donor_targeted":"4 donor single-family reps + donor-faithfulness rep 1 (MoDSF/Random/LRF) on seed 101 fold 1 only",
            "family_shapley_targeted":"16 antithetic shared-coalition paths with 8-vs-16 convergence on seed 101 fold 1 only",
        },
        "method_status":{
            "centered_family_attribution":"unchanged",
            "exact_two_player_supergroup_shapley":"unchanged",
            "centered_faithfulness":"unchanged; five-seed audit retained",
            "empirical_donor_single_family":"unchanged; targeted baseline-sensitivity audit",
            "donor_faithfulness":"unchanged estimator; canonical deterministic donor rep 1 only",
            "permutation_shapley":"unchanged shared-coalition estimator; path budget reduced prospectively from 32 to 16",
            "permutation_shapley_convergence":"8-vs-16 targeted audit replaces 16-vs-32 five-seed repetition",
        },
        "claim_boundaries":[
            "All population-level attribution, class/error, seed-stability, MI-selection, and support-reliability claims use the full 25-fold core.",
            "Centered faithfulness uses five prospectively fixed seed-replicated audit folds.",
            "Donor robustness and family permutation-Shapley are targeted secondary audits on seed 101 fold 1 and must be labeled as such in every table/figure/caption.",
            "If 8-vs-16 family-Shapley convergence is weak, the result is reported as limited/exploratory; there is no automatic escalation back to 32 paths.",
            "No protected data may be used before primary conclusions are frozen.",
        ],
        "operational_contract":{
            "migrate_hash_verified_identical_v1_1_9_subblocks":True,
            "atomic_method_submethod_checkpoints":True,
            "ctrl_c_finish_current_block_then_commit_exit":True,
            "power_loss_exact_command_resume_with_hash_verified_reuse":True,
            "visible_progress":True,
            "no_additional_scope_redesign_after_this_amendment":True,
        },
    }


def self_test():
    fake={"protocol_lock_payload_sha256":C.EXPECTED_LITERATURE_PROTOCOL_LOCK_PAYLOAD}
    r={"committed_subblocks_observed":20,"subblock_runtime_metadata":[],"median_family_block_seconds":38.0,"median_faithfulness_block_seconds":460.0,"scientific_csv_values_read_by_amendment":False}
    o=amendment_object(fake,r)
    assert o["scope_decision_uses_scientific_values"] is False
    assert o["technical_hotfix"]=="v1.1.10.1_RUNTIME_METADATA_NORMALIZATION"
    assert "16 antithetic" in o["allocation"]["family_shapley_targeted"]
    # Regression guard for the real v1.1.9 baseline-audit layout:
    # execution_model is nested under acceleration_bridge, not top-level.
    sample={"execution_model":None,"acceleration_bridge":{"status":"FALLBACK_HISTORICAL_REQUIRED","selected_fit_mode":"low_memory","execution_model":"historical_low_memory"}}
    bridge=sample.get("acceleration_bridge") or {}
    normalized=sample.get("execution_model") or bridge.get("execution_model")
    assert normalized=="historical_low_memory"
    assert bridge.get("status")=="FALLBACK_HISTORICAL_REQUIRED"
    assert bridge.get("selected_fit_mode")=="low_memory"
    print("ATTEMPT5 XAI v1.1.10 RUNTIME SCOPE AMENDMENT SELF-TEST: PASS")
    print("Decision basis                 : runtime/checkpoint metadata only")
    print("Core 25-fold XAI               : retained")
    print("Five-seed centered faithfulness: retained")
    print("Donor/Shapley                   : targeted secondary audit")
    print("Protected benchmark accessed   : FALSE")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve(); protocol=C.load_literature_protocol_lock(root); C.assert_primary_before_protected(root)
    eff=C.read_json(C.require(root/V119_EFF,"v1.1.9 efficiency amendment")); C.verify_self_hash(eff,"amendment_payload_sha256")
    if eff.get("amendment_payload_sha256")!=C.PARENT_V119_EFFICIENCY_AMENDMENT_PAYLOAD: raise C.XAIError("v1.1.9 efficiency amendment drift")
    runtime=_runtime_manifest(root); obj=amendment_object(protocol,runtime); p=root/C.STREAMLINE_AMENDMENT_REL
    if p.exists():
        old=C.read_json(p); C.verify_self_hash(old,"amendment_payload_sha256")
        # Runtime manifest may contain the same committed state; exact reuse is required.
        if {k:v for k,v in old.items() if k!="amendment_payload_sha256"} != obj: raise C.XAIError("Existing v1.1.10 runtime-scope amendment differs from current reviewed state")
        print("ATTEMPT5 XAI v1.1.10 RUNTIME SCOPE AMENDMENT: REUSE PASS"); print(p); print("payload_sha256:",old["amendment_payload_sha256"]); return 0
    obj["amendment_payload_sha256"]=C.canonical_hash(obj); C.atomic_json(p,obj)
    print("="*120); print("ATTEMPT5 XAI v1.1.10 RUNTIME SCOPE AMENDMENT: PASS"); print(p); print("payload_sha256:",obj["amendment_payload_sha256"])
    print("Scope decision basis                 : runtime/checkpoint metadata ONLY")
    print("Committed v1.1.9 blocks observed     :",runtime["committed_subblocks_observed"])
    print("Scientific CSV values read           : FALSE")
    print("Core 25-fold attribution             : RETAINED")
    print("Five-seed centered faithfulness      : RETAINED")
    print("Donor robustness                     : seed101/fold1 targeted audit")
    print("Family permutation-Shapley           : 16 paths, 8-vs-16, seed101/fold1")
    print("Predictor/threshold/calibration      : UNCHANGED/UNCHANGED/UNCHANGED")
    print("Protected benchmark accessed         : FALSE")
    print("FINAL SCOPE RULE                     : no further computational-scope redesign after this lock")
    print("="*120); return 0

if __name__=="__main__": raise SystemExit(main())
