#!/usr/bin/env python3
"""Freeze RAIC v2 Stage-B controls after the predeclared Stage-A clear pass."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import attempt5_raic_next_v2 as V

STAGE = "attempt5_raic_v2_stageB"
VERSION = "2.1.0"
EXPECTED_PARENT_V2_PAYLOAD = "6a482cdce928d54716a9645499dad40258aaaa203167313bd0e3127700125704"
LOCK_REL = Path("locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_PROTOCOL_LOCK_v2.1.json")
STAGEA_GATE_REL = Path("reports/attempt5_raic_v2_stageA/ATTEMPT5_RAIC_STAGEA_SEED101_GATE.json")
STAGEA_FOLD_TABLE_REL = Path("reports/attempt5_raic_v2_stageA/TABLE_RAIC_STAGEA_SEED101_FOLD_METRICS.csv")
STAGEA_OOF_REL = Path("reports/attempt5_raic_v2_stageA/RAIC_STAGEA_SEED101_OOF_PREDICTIONS.csv")
STAGE0_REPORT_REL = Path("reports/attempt5_raic_v2_stage0/ATTEMPT5_RAIC_V2_STAGE0_REPORT.json")

CODE_RELS = [
    "code/161_attempt5_lock_raic_stageB_v2.py",
    "code/162_attempt5_raic_stageB_controls_v2.py",
    "code/163_pack_attempt5_raic_stageB_evidence_v2.sh",
]
DEPENDENCY_RELS = [
    "code/attempt5_raic_next_v2.py",
    "code/attempt5_raic_common_v1.py",
    "code/attempt5_biofusion_common_v1_2.py",
    "code/159_attempt5_raic_stageA_gate_v2.py",
]


def _self_hashed_report(p: Path, key: str) -> dict:
    o = V.read_json(V.require(p))
    got = o.get(key)
    body = dict(o); body.pop(key, None)
    if got != V.canonical_hash(body):
        raise V.V2Error(f"Self-hash failure: {p}")
    return o


def verify_stagea_earned(root: Path, parent_lock: dict) -> dict:
    if parent_lock.get("lock_payload_sha256") != EXPECTED_PARENT_V2_PAYLOAD:
        raise V.V2Error("Unexpected parent RAIC-v2 lock payload")
    s0 = _self_hashed_report(root / STAGE0_REPORT_REL, "report_payload_sha256")
    if s0.get("status") != "PASS" or s0.get("protected_benchmark_accessed") is not False:
        raise V.V2Error("Stage0 provenance is not PASS/development-only")
    g = _self_hashed_report(root / STAGEA_GATE_REL, "report_payload_sha256")
    if g.get("status") != "PASS" or int(g.get("seed", -1)) != V.SEED_PRIMARY:
        raise V.V2Error("Seed-101 Stage-A gate is not PASS")
    if g.get("v2_lock_payload_sha256") != EXPECTED_PARENT_V2_PAYLOAD:
        raise V.V2Error("Stage-A gate is not bound to expected v2 lock")
    if g.get("protected_benchmark_accessed") is not False:
        raise V.V2Error("Stage-A gate violates protected-data boundary")
    decision = g.get("gate", {}).get("decision")
    if decision != "CLEAR_PASS_PROCEED_TO_STAGE_B":
        raise V.V2Error(f"Stage B not earned; Stage-A decision={decision}")

    audits = []
    for fold in range(1, 6):
        a = V.verify_final_fold(root, parent_lock, V.SEED_PRIMARY, fold)
        if a is None:
            raise V.V2Error(f"Missing finalized Stage-A fold {fold}")
        audits.append(a)
    return {"stage0": s0, "stageA_gate": g, "stageA_audits": audits}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=V.ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        V.pure_self_test()
        assert EXPECTED_PARENT_V2_PAYLOAD.startswith("6a482c")
        print("ATTEMPT5 RAIC V2 STAGEB LOCK SELF-TEST: PASS")
        return 0

    root = a.root.expanduser().resolve()
    parent = V.load_v2_lock(root)
    evidence = verify_stagea_earned(root, parent)
    bio, bundle, env, ckpt = V.load_project(root)

    code_sha = {rel: V.sha256_file(V.require(root / rel, rel)) for rel in CODE_RELS}
    dep_sha = {rel: V.sha256_file(V.require(root / rel, rel)) for rel in DEPENDENCY_RELS}
    parent_inputs = {
        str(V.V2_LOCK_REL): V.sha256_file(root / V.V2_LOCK_REL),
        str(STAGE0_REPORT_REL): V.sha256_file(root / STAGE0_REPORT_REL),
        str(STAGEA_GATE_REL): V.sha256_file(root / STAGEA_GATE_REL),
        str(STAGEA_FOLD_TABLE_REL): V.sha256_file(V.require(root / STAGEA_FOLD_TABLE_REL)),
        str(STAGEA_OOF_REL): V.sha256_file(V.require(root / STAGEA_OOF_REL)),
    }
    for fold, audit in enumerate(evidence["stageA_audits"], 1):
        p = V.stagea_paths(root, V.SEED_PRIMARY, fold)
        parent_inputs[str(p["audit"].relative_to(root))] = V.sha256_file(p["audit"])
        parent_inputs[str(p["pred"].relative_to(root))] = V.sha256_file(p["pred"])
        parent_inputs[str(p["retrieval"].relative_to(root))] = V.sha256_file(p["retrieval"])

    obj = {
        "stage": STAGE,
        "version": VERSION,
        "status": "RAIC_V2_STAGEB_PROTOCOL_LOCKED_DEVELOPMENT_ONLY",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protected_benchmark_accessed": False,
        "activation": {
            "parent_v2_lock_payload_sha256": EXPECTED_PARENT_V2_PAYLOAD,
            "stageA_gate_decision": "CLEAR_PASS_PROCEED_TO_STAGE_B",
            "stageA_gate_report_payload_sha256": evidence["stageA_gate"]["report_payload_sha256"],
            "reason": "Stage B was explicitly deferred in the v2 lock and is activated only after the predeclared Seed-101 Stage-A clear-pass gate. No Stage-B predictive result existed at this lock.",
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
        "execution": {
            "seed": V.SEED_PRIMARY,
            "outer_folds": 5,
            "cpu_threads": V.CPU_THREADS,
            "chunk_size": V.STAGEA_CHUNK_SIZE,
            "pause_resume": "atomic checkpoint after every completed chunk; current interrupted chunk is deterministically recomputed",
            "reuse": "Stage-A random-balanced and nearest-balanced probabilities/neighbors are hash-verified and reused; no Stage-A TabPFN context is recomputed",
        },
        "stageB": {
            "purpose": "Separate the benefit of class-separated retrieval from ordinary local retrieval, and test whether frozen local TabPFN adds value beyond a cheap similarity-weighted neighbor vote.",
            "retrieval_geometry": "same fixed equal 50/50 percentile-rank fusion of ESM2 cosine and fold-local MI700 standardized Euclidean used in Stage A",
            "arms": {
                "C_BALANCED_RANDOM_16x16": "hash-verified Stage-A reuse",
                "R1_BALANCED_NEAREST_16x16_TABPFN": "hash-verified Stage-A reuse",
                "NATURAL_NEAREST_K32_TABPFN": "new: top 32 over the full outer-training memory without class separation",
                "BALANCED_NEAREST_16x16_WEIGHTED_KNN": "new cheap score on the exact Stage-A R1 32 neighbors",
            },
            "natural_k": 32,
            "natural_single_class_rule": "If a natural k=32 context contains only one label, do not invoke binary TabPFN; use the empirical single-class probability (0 or 1) and record the fallback. This is fixed before Stage-B inference and exposes majority-class flooding rather than silently injecting an opposite-class example.",
            "weighted_knn": {
                "neighbors": "exact Stage-A balanced 16+16 neighbors",
                "ranks": "within those 32 rows, deterministic one-based ranks separately for MI distance and ESM cosine",
                "weight": "0.5*(1/rank_MI + 1/rank_ESM)",
                "score": "sum(weight * label) / sum(weight)",
                "learned_parameters": False,
            },
            "primary_metrics": ["AUPRC via sklearn average_precision_score", "AUROC"],
            "secondary_fixed_threshold_metrics": {"threshold": 0.5, "metrics": ["MCC", "target-MCC", "sensitivity", "specificity", "balanced accuracy", "precision"]},
            "no_threshold_search": True,
            "gate": {
                "class_balance_earned": "mean(R1-NATURAL) ΔAUPRC>0 AND mean ΔAUROC>=0 AND R1 AUPRC wins >=4/5 folds",
                "tabpfn_earned_over_knn": "mean(R1-KNN) ΔAUPRC>0 AND mean ΔAUROC>=0 AND R1 AUPRC wins >=4/5 folds",
                "decision_both": "CLEAR_PASS_PROCEED_TO_STAGE_C_TABPFN",
                "decision_balance_only": "BALANCED_RETRIEVAL_EARNED_BUT_TABPFN_NOT_EARNED_REVIEW_SIMPLER_LOCAL",
                "decision_balance_fail": "CLASS_BALANCE_NOT_EARNED_STOP_BEFORE_STAGE_C",
            },
        },
        "deferred_until_stageB_pass": [
            "nested R2 global/local fusion", "remaining four seeds",
            "ESM-only/MI-only retrieval ablation", "32+32 sensitivity",
            "homology-exclusion sensitivity", "S1/S2 support-rescue closure", "XAI closure",
        ],
        "code_sha256": code_sha,
        "dependency_sha256": dep_sha,
        "parent_input_sha256": parent_inputs,
    }
    obj["lock_payload_sha256"] = V.canonical_hash(obj)
    p = root / LOCK_REL
    if p.exists():
        old = V.verify_self_hashed_json(p, "lock_payload_sha256")
        if old.get("status") != obj["status"]:
            raise V.V2Error("Existing Stage-B lock status drift")
        print("ATTEMPT5 RAIC V2 STAGEB PROTOCOL LOCK: ALREADY LOCKED AND VERIFIED")
        print(p); print("payload_sha256:", old["lock_payload_sha256"])
        return 0
    V.atomic_json(p, obj)
    print("=" * 100)
    print("ATTEMPT5 RAIC V2 STAGEB PROTOCOL LOCK: PASS")
    print(p)
    print("payload_sha256:", obj["lock_payload_sha256"])
    print("protected benchmark accessed: FALSE")
    print("next: python code/162_attempt5_raic_stageB_controls_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
