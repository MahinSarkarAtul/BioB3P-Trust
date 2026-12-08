#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path

import attempt5_explanation_stability_common_v1 as c

CODE = [
    "code/attempt5_explanation_stability_common_v1.py",
    "code/117_attempt5_lock_explanation_stability_v1.py",
    "code/118_attempt5_explanation_stability_preflight_v1.py",
    "code/119_attempt5_mi700_stability_v1.py",
    "code/120_attempt5_group_permutation_reliance_v1.py",
    "code/121_attempt5_explanation_stability_q1_v1.py",
    "code/122_pack_attempt5_explanation_stability_evidence_v1.sh",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    bio, bflock, bfaud, bundle, challock, chalaud = c.load_parent(root)
    env = bio.check_env()
    ckpt = bio.find_v26_checkpoint()

    artifacts = {}
    for rel in CODE + [
        str(c.BIO_COMMON_REL),
        str(c.BIOFUSION_RUNNER_REL),
        str(c.BIOFUSION_LOCK_REL),
        str(c.BIOFUSION_AUDIT_REL),
        str(c.BIOFUSION_CANARY_REL),
        str(c.CHALLENGE_LOCK_REL),
        str(c.CHALLENGE_ANALYSIS_AUDIT_REL),
        "cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv",
        "cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json",
        "cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json",
        str(bundle.fusion_path.relative_to(root)),
    ]:
        p = c.require(root / rel, rel)
        artifacts[rel] = c.sha256_file(p)
    artifacts.update(c.collect_fold_hashes(root))
    artifacts[str(ckpt)] = c.sha256_file(ckpt)

    groups = [
        {"name": name, "start_inclusive": lo, "end_exclusive": hi, "dimension": hi - lo}
        for name, lo, hi in c.GROUPS
    ]

    lock = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "LOCKED_BEFORE_EXPLANATION_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scientific_scope": {
            "explained_model": "current-environment matched T4/M0 outer-fold refit lineage",
            "claim_boundary": "representation reliance/stability for the matched TabPFN-8.4.0 V2.6 M0 implementation; not an exact historical TabPFN-7.1.1 explanation and not causal biological importance",
            "official_development_anchor_unchanged": "historical T4 + D1",
            "performance_candidate_search": "CLOSED",
        },
        "feature_selection_stability": {
            "source": "hash-bound M0_selected_fusion_indices already stored in 25 BioFusion fold-final JSONs",
            "folds": "5 seeds x 5 outer folds",
            "selected_k": c.SELECTED_K,
            "outputs": ["feature selection frequency", "group selection share/enrichment", "pairwise Jaccard", "stable RichRep feature table"],
            "no_refitting_required_for_selection_stability": True,
        },
        "group_permutation_reliance": {
            "groups": groups,
            "group_count": len(groups),
            "repeats_per_group_per_fold": c.PERMUTATION_REPEATS,
            "procedure": "fit the exact matched outer-fold M0 once; verify baseline against frozen M0 OOF; jointly permute held-out rows for all selected columns belonging to one frozen representation group; no retraining after permutation",
            "permutation_seed_rule": "stable_seed(seed, fold, group_index_1based, repeat_1based, 12101)",
            "labels_used_to_construct_permutation": False,
            "training_rows_permuted": False,
            "heldout_rows_only": True,
            "within_group_joint_permutation": True,
            "baseline_max_abs_probability_tolerance": c.BASELINE_MAX_ABS_TOL,
            "baseline_auroc_tolerance": c.BASELINE_AUROC_TOL,
            "primary_metric": "delta_AUROC = baseline_AUROC - group_permuted_AUROC",
            "secondary_metric": "delta_AUPRC = baseline_AUPRC - group_permuted_AUPRC",
            "interpretation": "predictive reliance under a marginal group-permutation intervention; correlated representations can share/redundantly encode signal",
        },
        "aggregation": {
            "per_peptide_baseline": "arithmetic mean of the five genuinely held-out seed probabilities",
            "per_group_per_repeat": "arithmetic mean of five held-out seed probabilities",
            "group_monte_carlo_probability": "arithmetic mean across the 3 frozen permutation repeats after five-seed aggregation",
            "folds_not_treated_as_independent_datasets": True,
        },
        "uncertainty": {
            "bootstrap_unit": "development peptide row",
            "bootstrap_type": "paired class-stratified peptide bootstrap",
            "replicates": c.BOOTSTRAP_REPLICATES,
            "bootstrap_seed": c.stable_seed(117, c.BOOTSTRAP_REPLICATES, 15001),
            "confidence_interval": "2.5th and 97.5th percentiles",
        },
        "forbidden": [
            "protected 85+85 prediction or feature extraction",
            "challenge-prediction-driven group selection",
            "new feature selection or new model selection",
            "reopening performance candidate search",
            "retraining after observing a group-permutation result",
            "changing the 12 groups after results",
            "claiming permutation reliance is causal biological importance",
            "treating 25 folds as 25 independent datasets",
        ],
        "parent_state": {
            "biofusion_lock_payload_sha256": bflock["lock_payload_sha256"],
            "biofusion_decision": bfaud["decision"],
            "challenge_lock_payload_sha256": challock["lock_payload_sha256"],
            "challenge_scientific_decision": chalaud["scientific_decision"],
        },
        "environment": env,
        "tabpfn_v26_checkpoint_sha256": c.sha256_file(ckpt),
        "artifact_sha256": artifacts,
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
    }
    lock["lock_payload_sha256"] = c.canonical_hash(lock)
    c.atomic_json(root / c.LOCK_REL, lock)

    print("ATTEMPT5 EXPLANATION/STABILITY PROTOCOL LOCK: CREATED")
    print(f"lock={root / c.LOCK_REL}")
    print(f"lock_payload_sha256={lock['lock_payload_sha256']}")
    print("Representation groups      : 12 FROZEN")
    print(f"Permutation repeats        : {c.PERMUTATION_REPEATS} per group/fold")
    print(f"Bootstrap replicates       : {c.BOOTSTRAP_REPLICATES} peptide-level")
    print("Primary metric             : ΔAUROC")
    print("Model/anchor change        : FORBIDDEN")
    print("Challenge predictions used : NO")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
