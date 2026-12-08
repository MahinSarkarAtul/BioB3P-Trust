#!/usr/bin/env python3
"""Freeze the post-protected, analysis-only RAIC v2 Stage-B.5 complementarity audit.

This stage is deliberately compatible with the permanent predictive-tuning closure:
it analyzes already-saved development OOF predictions only.  It cannot fit a model,
retune a threshold, select a new official predictor, or reopen the protected 85+85.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import attempt5_raic_stageB5_common_v2_2 as C

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260901

GATE = {
    "scientific_question": "Does the already-computed natural k=32 retrieval score carry residual label information specifically among errors made by the frozen T4+D1 operating-policy anchor?",
    "primary_reference": "Frozen T4+D1 OOF hard decisions; natural k=32 probability remains an untouched saved OOF score.",
    "why_D1_is_primary": "T4+D1 is the frozen operational development anchor. Hard-error complementarity must therefore be judged against D1 rather than against the deliberately conservative raw T4@0.5 boundary. Raw T4@0.5 remains a secondary mechanistic description only.",
    "proceed_conditions_all_required": {
        "pooled_natural_AUROC_within_T4_D1_errors_gt": 0.50,
        "bootstrap_95pct_lower_bound_natural_AUROC_within_T4_D1_errors_gt": 0.50,
        "outer_folds_natural_AUROC_within_T4_D1_errors_gt_0p5_gte": 4,
        "bootstrap_95pct_lower_bound_D1_oracle_target_MCC_gain_gt": 0.0,
    },
    "supported_action": "RAG_COMPLEMENTARITY_SIGNAL_SUPPORTED_DESCRIPTIVE_ONLY",
    "not_supported_action": "RAG_COMPLEMENTARITY_SIGNAL_NOT_SUPPORTED_CLOSE_RAG_PERFORMANCE_BRANCH",
    "always_next_for_current_paper": "PROCEED_TO_XAI_FAITHFULNESS_WITH_OFFICIAL_T4_D1_UNCHANGED",
    "interpretation": "This is a statistical/descriptive complementarity test, not a resource gate for post-protected model fusion. The permanent tuning closure forbids post-protected probability-fusion optimization for the current paper. A positive result can motivate a separately preregistered future-study/new-endpoint fusion experiment only.",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=C.ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        C.pure_self_test()
        assert GATE["proceed_conditions_all_required"]["pooled_natural_AUROC_within_T4_D1_errors_gt"] == 0.50
        assert "DESCRIPTIVE_ONLY" in GATE["supported_action"]
        print("ATTEMPT5 RAIC V2 STAGEB5 LOCK SELF-TEST: PASS")
        return 0

    root = args.root.expanduser().resolve()
    lockp = root / C.LOCK_REL
    if lockp.exists():
        old = C.verify_self_hashed_json(lockp, "lock_payload_sha256")
        if old.get("status") != "RAIC_V2_STAGEB5_COMPLEMENTARITY_LOCKED_ANALYSIS_ONLY":
            raise C.B5Error("Existing Stage-B.5 lock status drift")
        for rel, want in old.get("parent_input_sha256", {}).items():
            if C.sha256_file(C.require(root / rel, rel)) != want:
                raise C.B5Error(f"Existing Stage-B.5 lock parent-input hash drift: {rel}")
        for rel, want in old.get("code_sha256", {}).items():
            if C.sha256_file(C.require(root / rel, rel)) != want:
                raise C.B5Error(f"Existing Stage-B.5 lock code hash drift: {rel}")
        print("=" * 100)
        print("ATTEMPT5 RAIC V2 STAGEB5 COMPLEMENTARITY LOCK: ALREADY LOCKED AND VERIFIED")
        print(lockp)
        print("payload_sha256:", old["lock_payload_sha256"])
        print("protected benchmark accessed: FALSE")
        return 0

    if (root / C.REPORT_REL).exists() or (root / C.RESULT_DIR / "RAIC_STAGEB5_ALIGNED_OOF.csv").exists():
        raise C.B5Error("Stage-B.5 scientific output exists before its protocol lock; refusing chronology violation")

    verified = C.load_verified_inputs(root)
    paths = C.parent_input_paths(root, verified)
    parent_hashes = {str(p.relative_to(root)): C.sha256_file(p) for p in paths}
    code_hashes = {str(rel): C.sha256_file(C.require(root / rel, str(rel))) for rel in C.CODE_RELS}

    sb_report = verified["stageb"]["report"]
    sup = verified["support"]
    closure = verified["closure"]["lock"]
    obj = {
        "stage": C.STAGE,
        "version": C.VERSION,
        "status": "RAIC_V2_STAGEB5_COMPLEMENTARITY_LOCKED_ANALYSIS_ONLY",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protected_benchmark_accessed": False,
        "new_training": False,
        "new_model_inference": False,
        "threshold_fitting": False,
        "hyperparameter_search": False,
        "predictive_candidate_selection": False,
        "current_paper_predictor_may_change": False,
        "activation": {
            "stageB_lock_payload_sha256": C.EXPECTED_STAGEB_LOCK_PAYLOAD,
            "stageB_report_payload_sha256": sb_report["report_payload_sha256"],
            "stageB_decision": sb_report["decision"]["decision"],
            "stageB_balanced_R1_AUPRC_wins_vs_natural": int(sb_report["decision"]["R1_AUPRC_wins_vs_NATURAL"]),
            "predictive_tuning_closure_payload_sha256": closure["lock_payload_sha256"],
            "predictive_tuning_closure_status": closure["status"],
            "reason": "Stage A established retrieval relevance; Stage B rejected forced class balancing and left natural k=32 as the strongest local TabPFN arm on AUPRC. Stage B.5 is allowed only as post-protected error/complementarity analysis of already-saved development OOF evidence.",
        },
        "dataset": {"seed": C.SEED, "outer_folds": C.N_FOLDS, "rows": C.EXPECTED_ROWS, "positive": C.EXPECTED_POS, "negative": C.EXPECTED_NEG},
        "inputs": {
            "T4_RAW": str(C.T4_OOF_REL),
            "T4_D1": str(C.D1_OOF_REL),
            "NATURAL_K32": str(C.STAGEB_OOF_REL),
            "SUPPORT_OOF": str(sup["path"].relative_to(root)),
            "support_stratum_column": sup["stratum_col"],
            "support_similarity_column": sup["similarity_col"],
        },
        "analysis": {
            "primary_residual_test": "Natural-score AUROC among rows misclassified by frozen T4+D1; AUROC tests whether the local score still separates true positives from true negatives inside the official anchor's error set.",
            "uncertainty": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "residual_AUROC_bootstrap": "nonparametric unique-row bootstrap within the frozen T4+D1 error subset", "hard_error_oracle_bootstrap": "multinomial unique-development-row bootstrap of exact (label,T4_RAW,T4_D1,NATURAL@0.5) categories", "interval": "percentile 95%"},
            "fold_consistency": "Natural residual AUROC >0.5 in at least 4 of 5 Seed-101 outer folds.",
            "score_dependence_descriptive": ["outer-fold Spearman", "outer-fold Pearson"],
            "hard_error_overlap_descriptive": ["both correct", "T4-only correct", "natural-only correct", "both wrong", "FN rescue", "FP rescue"],
            "oracle_headroom": "Label-using best-of-two hard-decision oracle; diagnostic upper-bound only, never a model.",
            "support_strata": ["S1_LOW", "S2_MIDLOW", "S3_MIDHIGH", "S4_HIGH"],
            "raw_T4_at_0p5": "secondary mechanistic description only; never the primary complementarity gate",
        },
        "gate": GATE,
        "current_paper_boundary": {
            "official_predictor": "T4+D1 remains unchanged regardless of Stage-B.5 outcome",
            "post_protected_fusion_training": "FORBIDDEN by predictive-tuning closure",
            "protected_85x85_reuse": "FORBIDDEN",
            "next_stage": "XAI/faithfulness",
            "future_work_note": "If complementarity is supported, a separately preregistered future study with a new untouched endpoint may test nested T4+natural fusion; this stage does not authorize that for the current paper.",
        },
        "parent_input_sha256": parent_hashes,
        "code_sha256": code_hashes,
    }
    obj["lock_payload_sha256"] = C.canonical_hash(obj)
    C.atomic_json(lockp, obj)
    print("=" * 100)
    print("ATTEMPT5 RAIC V2 STAGEB5 COMPLEMENTARITY PROTOCOL LOCK: PASS")
    print(lockp)
    print("payload_sha256:", obj["lock_payload_sha256"])
    print("new training/inference: FALSE/FALSE")
    print("predictive candidate selection: FALSE")
    print("protected benchmark accessed: FALSE")
    print("next: python code/166_attempt5_raic_stageB5_complementarity_audit_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
