#!/usr/bin/env python3
"""Lock the literature-informed, compute-triaged RAIC v2 Stage0/StageA protocol."""
from __future__ import annotations
import argparse, json
from datetime import datetime
from pathlib import Path
import attempt5_raic_next_v2 as V

CODE_RELS = [
    "code/attempt5_raic_next_v2.py",
    "code/157_attempt5_lock_raic_v2.py",
    "code/158_attempt5_raic_stage0_distpfn_v2.py",
    "code/159_attempt5_raic_stageA_gate_v2.py",
    "code/160_cleanup_superseded_raic_v1.py",
]
DEPENDENCY_RELS = [
    "code/attempt5_raic_common_v1.py",
    "code/attempt5_biofusion_common_v1_2.py",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=V.ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        V.pure_self_test(); print("ATTEMPT5 RAIC V2 COMMON/LOCK SELF-TEST: PASS"); return 0
    root = a.root.expanduser().resolve()
    parent = V.verify_parent_chain(root)
    bio, bundle, env, ckpt = V.load_project(root)

    p = root / V.V2_LOCK_REL
    code_sha = {rel: V.sha256_file(V.require(root / rel, rel)) for rel in CODE_RELS}
    dep_sha = {rel: V.sha256_file(V.require(root / rel, rel)) for rel in DEPENDENCY_RELS}
    if dep_sha["code/attempt5_raic_common_v1.py"] != V.EXPECTED_R1_COMMON_SHA:
        raise V.V2Error("Unexpected hotfixed RAIC common SHA")
    if dep_sha["code/attempt5_biofusion_common_v1_2.py"] != V.EXPECTED_BIO_COMMON_SHA:
        raise V.V2Error("Unexpected BioFusion common SHA")

    obj = {
        "stage": V.STAGE,
        "version": V.VERSION,
        "status": "RAIC_V2_PROTOCOL_LOCKED_DEVELOPMENT_ONLY",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protected_benchmark_accessed": False,
        "supersedes_execution_route": {
            "parent_stage": "attempt5_raic_balanced_retrieval_v1",
            "parent_protocol_lock_payload_sha256": V.EXPECTED_PARENT_LOCK_PAYLOAD,
            "parent_technical_amendment_payload_sha256": V.EXPECTED_PARENT_AMEND_PAYLOAD,
            "reason": "Pre-performance computational triage after runtime canary PASS. The v1 full nested Seed-101 runner was manually interrupted before any finalized outer-fold predictive metric was emitted; v2 first tests retrieval relevance using one outer-held-out prediction per development peptide before any nested R2 fusion.",
            "finalized_parent_predictive_folds_seen": 0,
            "parent_seed101_gate_seen": False,
        },
        "dataset": {
            "rows": int(len(bundle.y)), "positive": int(bundle.y.sum()),
            "negative": int((bundle.y == 0).sum()),
            "dataset_signature_sha256": V.R1.EXPECTED_DATASET_SIGNATURE,
        },
        "environment": env,
        "tabpfn": {
            "model_version": "V2.6", "checkpoint_sha256": V.sha256_file(ckpt),
            "n_estimators": 8, "softmax_temperature": 0.9,
            "balance_probabilities": False, "average_before_softmax": False,
            "inference_precision": "autocast", "scientific_batch_size": V.SCIENTIFIC_BATCH_SIZE,
        },
        "execution_thermal_guard": {
            "cpu_threads": V.CPU_THREADS,
            "linux_affinity": "first 8 currently allowed logical CPUs",
            "threadpool_limit": V.CPU_THREADS,
            "stageA_chunk_size": V.STAGEA_CHUNK_SIZE,
            "pause_resume": "atomic checkpoint after every completed chunk; interrupted current chunk is deterministically recomputed",
        },
        "stage0": {
            "name": "DistPFN prior-effect diagnostic",
            "source": "existing frozen T4 outer-OOF predictions only; no new TabPFN inference",
            "folds": "5 seeds x 5 outer folds",
            "distpfn_formula": "official repository recipe: normalize(y_prob * mean_test_y_prob / training_class_prior)",
            "distpfn_threshold": 0.5,
            "D1": "existing frozen fold-specific D1 threshold",
            "purpose": "quantify prior correction without retrieval; diagnostic, not a new search branch",
        },
        "stageA": {
            "name": "retrieval relevance mechanism gate",
            "primary_seed": V.SEED_PRIMARY,
            "borderline_confirmation_seed": V.SEED_BORDERLINE_CONFIRM,
            "outer": "StratifiedKFold(5, shuffle=True, random_state=seed)",
            "each_development_row": "held out exactly once per Stage-A seed",
            "retrieval_memory": "outer-training rows only",
            "views": {
                "ESM2": "1280D row-L2-normalized cosine similarity",
                "MI700": "outer-training-only Fusion2121 -> impute(0) -> variance -> StandardScaler -> mutual-information top700 -> Euclidean distance",
                "fusion": "fixed equal 50/50 percentile rank; no learned weights",
            },
            "local_context": {"positive": V.K_PER_CLASS, "negative": V.K_PER_CLASS, "total": 2*V.K_PER_CLASS},
            "arms": ["C_BALANCED_RANDOM_16x16", "R1_BALANCED_NEAREST_16x16"],
            "local_classifier": "frozen TabPFN V2.6 on the same fold-local MI700 rows",
            "primary_metrics": ["AUPRC via sklearn average_precision_score", "AUROC"],
            "secondary_fixed_threshold_metrics": {"threshold": V.FIXED_LOCAL_THRESHOLD, "metrics": ["MCC", "target-MCC", "sensitivity", "specificity", "balanced accuracy"]},
            "no_inner_threshold_search": True,
            "no_R2_in_stageA": True,
            "gate": {
                "clear_pass": "mean ΔAUPRC>0 AND mean ΔAUROC>0 AND R1 AUPRC wins >=4/5 folds",
                "clear_fail": "both mean ranking deltas <=0 OR Random wins AUPRC >=4/5 folds",
                "borderline": "run Seed 202 once under identical frozen protocol; do not retune",
            },
        },
        "deferred_until_stageA_pass": [
            "natural-nearest k=32", "similarity-weighted kNN", "nested R2 global/local fusion",
            "remaining seeds", "ESM-only/MI-only ablations", "32+32 sensitivity",
            "homology-exclusion sensitivity", "S1/S2 support-rescue closure",
        ],
        "code_sha256": code_sha,
        "dependency_sha256": dep_sha,
        "parent_artifact_sha256": {
            str(V.PARENT_LOCK_REL): parent["parent_lock_file_sha256"],
            str(V.PARENT_AMEND_REL): parent["parent_amendment_file_sha256"],
            str(V.PARENT_CANARY_REL): parent["passed_canary_file_sha256"],
        },
    }
    obj["lock_payload_sha256"] = V.canonical_hash(obj)
    if p.exists():
        old = V.load_v2_lock(root)
        if old["lock_payload_sha256"] != obj["lock_payload_sha256"]:
            # created_local makes recomputed object differ; an existing verified lock is authoritative.
            print("ATTEMPT5 RAIC V2 PROTOCOL LOCK: ALREADY LOCKED AND VERIFIED")
            print(p); print("payload_sha256:", old["lock_payload_sha256"]); return 0
    V.atomic_json(p, obj)
    print("="*100)
    print("ATTEMPT5 RAIC V2 PROTOCOL LOCK: PASS")
    print(p)
    print("payload_sha256:", obj["lock_payload_sha256"])
    print("protected benchmark accessed: FALSE")
    print("next: python code/158_attempt5_raic_stage0_distpfn_v2.py")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
