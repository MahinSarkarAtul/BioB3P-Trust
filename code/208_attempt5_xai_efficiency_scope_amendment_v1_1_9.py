#!/usr/bin/env python3
from __future__ import annotations

"""Pre-result computational-scope amendment for BioB3P-Trust XAI v1.1.9.

This amendment changes only WHERE the already-locked expensive XAI audits are
replicated. It does not change any XAI estimand, perturbation definition,
predictor, threshold, calibration, cohort definition, or protected-data role.

Rationale: the v1.1.8 exhaustive allocation repeated every expensive audit in
all 25 seed×fold executions. Before any primary scientific-XAI result existed,
this was recognized as computationally disproportionate. v1.1.9 therefore
keeps the core attribution stack on all 25 folds and runs the expensive
faithfulness/donor/permutation-Shapley audit on one prospectively fixed fold per
seed (outer fold 1), giving five seed-replicated audit folds.
"""

import argparse
from pathlib import Path

import attempt5_xai_common_v1_1_9 as C

AMEND_REL = Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PRE_RESULT_EFFICIENCY_SCOPE_AMENDMENT_v1.1.9.json")
OLD_V118_REL = Path("results/attempt5_xai_faithfulness_v1_1/primary_crossfitted_v1_1_8")


def _assert_no_primary_scientific_results(root: Path) -> None:
    # v1.1.9 is only valid as a PRE-result amendment. Installing v1.1.8 code is
    # fine; executing scientific v1.1.8 blocks before this lock is not.
    old = root / OLD_V118_REL
    if old.exists():
        scientific = [p for p in old.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".npz", ".parquet"}]
        audits = [p for p in old.rglob("FOLD_XAI_AUDIT_v1.1.8.json") if p.is_file()]
        run_lock = old / "ATTEMPT5_XAI_PRIMARY_RUN_COMPLETE_v1.1.8.json"
        if scientific or audits or run_lock.exists():
            raise C.XAIError(
                "v1.1.9 efficiency amendment must be locked before any v1.1.8 primary scientific-XAI output. "
                f"Found scientific={len(scientific)} fold_audits={len(audits)} run_lock={run_lock.exists()}"
            )


def amendment_object(protocol: dict) -> dict:
    return {
        "stage": "ATTEMPT5_XAI_PRE_RESULT_EFFICIENCY_SCOPE_AMENDMENT",
        "version": C.VERSION,
        "status": "PASS",
        "scientific_decision": "TIERED_REPLICATION_ALLOCATION_LOCKED_BEFORE_PRIMARY_XAI_RESULTS",
        "parent_literature_protocol_lock_payload_sha256": protocol["protocol_lock_payload_sha256"],
        "fixed_context_diagnostic_payload_sha256": C.EXPECTED_FIXED_CONTEXT_DIAG_PAYLOAD,
        "trigger": "COMPUTATIONAL_PROPORTIONALITY_REVIEW_BEFORE_PRIMARY_XAI_EXECUTION",
        "scientific_xai_results_seen_before_amendment": False,
        "scientific_xai_estimands_changed": False,
        "feature_family_partition_changed": False,
        "perturbation_semantics_changed": False,
        "predictor_changed": False,
        "threshold_changed": False,
        "calibration_changed": False,
        "primary_cohort_changed": False,
        "protected_benchmark_accessed": False,
        "allocation": {
            "tier_1_core": {
                "outer_folds": "ALL_25_FOLDS_5_SEEDS_X_5_FOLDS",
                "components": [
                    "fixed-context baseline and historical-fidelity metadata",
                    "12-family centered held-out attribution",
                    "exact RichRep-versus-ESM2 two-player Shapley",
                ],
                "purpose": "cross-fitted population-level attribution, class/error profiles, five-seed stability, MI-selection-versus-attribution, support-aware reliability",
            },
            "tier_2_five_seed_audit": {
                "outer_folds": "OUTER_FOLD_1_FOR_EACH_OF_SEEDS_101_202_303_404_505",
                "audit_fold_rule": "fold == 1; selected prospectively and never by result",
                "components": [
                    "MoDSF faithfulness",
                    "four deterministic random controls",
                    "LRF",
                    "MOF diagnostic",
                    "empirical outer-training donor single-family perturbation",
                    "donor faithfulness with MoDSF/Random/LRF",
                ],
                "purpose": "five-seed replicated quantitative faithfulness and baseline-sensitivity audit",
            },
            "tier_3_five_seed_shapley_audit": {
                "outer_folds": "SAME_OUTER_FOLD_1_FOR_EACH_OF_FIVE_SEEDS",
                "components": [
                    "32 antithetic shared-coalition permutation-Shapley paths",
                    "16-versus-32 path convergence",
                    "cross-method agreement with centered occlusion and empirical donors",
                ],
                "purpose": "five-seed replicated approximation/convergence and cross-method validation",
            },
        },
        "quality_preservation": [
            "all 682 frozen primary-XAI peptides remain explained once per seed by the core 25-fold cross-fitted tier",
            "all five frozen seeds contribute an independently held-out expensive-audit fold",
            "all methods frozen by the v1.1.7.1 literature/protocol lock remain present",
            "expensive audits are not selected by favorable results",
            "Q1 analysis must label the evidence tier and effective audit sample size for every statistic/figure/table",
            "protected XAI remains confirmatory only after primary conclusion freeze",
        ],
        "operational_contract": {
            "atomic_method_submethod_checkpoints": True,
            "ctrl_c_finish_current_block_then_commit_exit": True,
            "power_loss_exact_command_resume_with_hash_verified_reuse": True,
            "visible_progress": True,
            "no_post_result_scope_expansion_or_contraction": True,
        },
    }


def self_test() -> None:
    fake={"protocol_lock_payload_sha256":C.EXPECTED_LITERATURE_PROTOCOL_LOCK_PAYLOAD}
    o=amendment_object(fake)
    assert o["scientific_xai_estimands_changed"] is False
    assert o["allocation"]["tier_2_five_seed_audit"]["audit_fold_rule"].startswith("fold == 1")
    print("ATTEMPT5 XAI v1.1.9 PRE-RESULT EFFICIENCY SCOPE AMENDMENT SELF-TEST: PASS")
    print("Core attribution scope        : all 25 folds")
    print("Expensive audit scope         : fold 1 of each of 5 seeds")
    print("Scientific XAI methods changed: FALSE")
    print("Protected benchmark accessed  : FALSE")


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve()
    protocol=C.load_literature_protocol_lock(root)
    C.assert_primary_before_protected(root)
    _assert_no_primary_scientific_results(root)
    p=root/AMEND_REL
    obj=amendment_object(protocol)
    if p.exists():
        old=C.read_json(p); C.verify_self_hash(old,"amendment_payload_sha256")
        if {k:v for k,v in old.items() if k!="amendment_payload_sha256"} != obj:
            raise C.XAIError("Existing v1.1.9 efficiency amendment differs from the reviewed pre-result contract")
        print("ATTEMPT5 XAI v1.1.9 PRE-RESULT EFFICIENCY SCOPE AMENDMENT: REUSE PASS")
        print(p); print("payload_sha256:",old["amendment_payload_sha256"]); return 0
    obj["amendment_payload_sha256"]=C.canonical_hash(obj)
    C.atomic_json(p,obj)
    print("="*120)
    print("ATTEMPT5 XAI v1.1.9 PRE-RESULT EFFICIENCY SCOPE AMENDMENT: PASS")
    print(p)
    print("payload_sha256:",obj["amendment_payload_sha256"])
    print("Core 25-fold attribution            : RETAINED")
    print("Expensive faithfulness/donor/Shapley: 5 predeclared audit folds (fold 1 per seed)")
    print("Scientific XAI methods changed      : FALSE")
    print("Predictor/threshold/calibration     : UNCHANGED/UNCHANGED/UNCHANGED")
    print("Protected benchmark accessed        : FALSE")
    print("Next: run the v1.1.9 tiered primary XAI runner")
    print("="*120)
    return 0

if __name__=="__main__": raise SystemExit(main())
