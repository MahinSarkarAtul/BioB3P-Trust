#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

STAGE = "attempt5_sequence_complementarity_v1"
VERSION = "1.0.0"
SEEDS = [101, 202, 303]
BACKBONES = ["E2_150", "E2_650"]
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780

CODE_RELS = [
    "code/68_attempt5_lock_seqcomp_v1.py",
    "code/69_attempt5_seqcomp_audit_v1.py",
    "code/70_attempt5_seqcomp_q1_v1.py",
    "code/71_pack_attempt5_seqcomp_evidence_v1.sh",
]

INPUT_RELS = {
    "manifest": "cache/stage5a_sequence_peft_v1/DEV_MANIFEST.csv",
    "stage5a1_summary": "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_SUMMARY.csv",
    "stage5a1_outer": "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OUTER_METRICS.csv",
    "stage5a1_oof": "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OOF_PREDICTIONS.csv",
    "stage5a1_lock": "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json",
    "t4_oof": "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv",
    "d1_paired": "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv",
    "d1_audit": "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json",
    "biofusion_audit": "audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json",
}


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(obj: dict) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    if not root.is_dir():
        raise SystemExit(f"Project root missing: {root}")

    code_hashes = {}
    for rel in CODE_RELS:
        p = root / rel
        if not p.is_file():
            raise SystemExit(f"Required code missing: {p}")
        code_hashes[rel] = sha256_file(p)

    inputs = {}
    for key, rel in INPUT_RELS.items():
        p = root / rel
        if not p.is_file():
            raise SystemExit(f"Required authoritative input missing: {p}")
        inputs[key] = {"path": rel, "sha256": sha256_file(p)}

    # Provenance gates: this phase is allowed only after D1 promotion and
    # BioFusion's clean non-promotion, so the official anchor remains T4+D1.
    d1 = json.loads((root / INPUT_RELS["d1_audit"]).read_text(encoding="utf-8"))
    if d1.get("status") != "PASS" or d1.get("decision") != "PROMOTE_D1_TARGET_PRIOR_POLICY":
        raise SystemExit("D1 target-prior policy is not cleanly promoted.")
    if d1.get("protected_test_loaded") is not False:
        raise SystemExit("D1 provenance guard failed: protected_test_loaded must be False.")
    if d1.get("model_training_performed") is not False:
        raise SystemExit("D1 provenance guard failed: model_training_performed must be False.")

    bf = json.loads((root / INPUT_RELS["biofusion_audit"]).read_text(encoding="utf-8"))
    if bf.get("status") != "PASS" or bf.get("decision") != "DO_NOT_PROMOTE_BIOFUSION700":
        raise SystemExit("BioFusion700 is not cleanly closed as DO_NOT_PROMOTE_BIOFUSION700.")
    if bf.get("protected_benchmark_accessed") is not False:
        raise SystemExit("BioFusion provenance guard failed.")

    payload = {
        "stage": STAGE,
        "version": VERSION,
        "status": "SCIENTIFIC_AUDIT_LOCK",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "purpose": (
            "Zero-new-training OOF complementarity audit of the frozen T4+D1 anchor versus "
            "the two validated Stage5A1 frozen residue-sequence experts."
        ),
        "dataset": {
            "name": "B-PRIMARY development",
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "protected_benchmark_allowed": False,
        },
        "matched_scope": {
            "seeds": SEEDS,
            "outer_folds_per_seed": 5,
            "mandatory_sequence_experts": BACKBONES,
            "expected_seed_row_records_per_expert": EXPECTED_ROWS * len(SEEDS),
            "t4_policy": "historical T4 probability with exact already-promoted Phase-1 D1 fold threshold",
            "sequence_policy": "immutable Stage5A1 frozen fold probability and its already-selected Stage5A1 threshold",
            "hard_error_interpretation": (
                "policy-specific descriptive complementarity; sequence thresholds are not retuned to target prior"
            ),
            "ranking_complementarity": "threshold-free Pearson/Spearman probability correlation",
            "fold_alignment": "T4 and Stage5A1 seed/fold assignments must match exactly for every row",
        },
        "analysis": {
            "new_model_training": False,
            "new_threshold_fitting": False,
            "new_feature_selection": False,
            "protected_benchmark_access": False,
            "metrics": [
                "Pearson probability correlation",
                "Spearman probability correlation",
                "binary error-indicator correlation",
                "both-correct / both-wrong / T4-only-correct / sequence-only-correct",
                "T4 false-negative rescue",
                "T4 false-positive rescue",
                "sequence false-negative rescue by T4",
                "sequence false-positive rescue by T4",
                "class-specific unique correctness",
                "per-seed and per-fold rescue",
            ],
            "bootstrap": {
                "replicates": 5000,
                "random_seed": 20260827,
                "unit": "unique development peptide row_index",
                "cluster_rule": "resample row_index; retain all seed-level records for sampled row",
                "interval": "percentile 95%",
                "targets": [
                    "T4 total-error rescue rate",
                    "T4 false-negative rescue rate",
                    "T4 false-positive rescue rate",
                    "sequence-only-correct rate",
                    "net unique-correctness rate",
                ],
            },
            "candidate_ranking": [
                "higher pooled T4 total-error rescue rate",
                "higher pooled sequence-only-correct rate",
                "lower median per-seed Spearman probability correlation",
                "lexical expert key",
            ],
            "candidate_ranking_role": (
                "descriptive prioritization for a future separately locked fusion experiment; "
                "this audit itself does not promote a fusion model"
            ),
        },
        "decision_policy": {
            "this_stage_decision": "NO_FUSION_PROMOTION",
            "post_audit_action": (
                "Review locked complementarity evidence. If scientifically meaningful, create a separate "
                "pre-result fusion lock; otherwise close sequence fusion and move to the bounded descriptor-gap stage."
            ),
            "no_adaptive_threshold_reopening": True,
            "no_model_zoo": True,
        },
        "authoritative_inputs": inputs,
        "code_sha256": code_hashes,
    }
    payload["lock_payload_sha256"] = canonical_hash(payload)

    lock_path = root / "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json"
    if lock_path.exists():
        old = json.loads(lock_path.read_text(encoding="utf-8"))
        oldh = old.get("lock_payload_sha256")
        oldb = dict(old)
        oldb.pop("lock_payload_sha256", None)
        if oldh != canonical_hash(oldb):
            raise SystemExit(f"Existing lock self-integrity failed: {lock_path}")
        # Existing lock is authoritative only if every code/input byte it bound still matches.
        for rel, expected in old.get("code_sha256", {}).items():
            cp = root / rel
            if not cp.is_file() or sha256_file(cp) != expected:
                raise SystemExit(f"Locked code drift detected: {cp}")
        for key, rec in old.get("authoritative_inputs", {}).items():
            ip = root / rec["path"]
            if not ip.is_file() or sha256_file(ip) != rec["sha256"]:
                raise SystemExit(f"Locked authoritative input drift detected: {key}: {ip}")
        print("ATTEMPT5 SEQUENCE COMPLEMENTARITY LOCK: REUSE")
        print("Lock:", lock_path)
        print("Payload SHA256:", oldh)
        print("Locked bytes verified : PASS")
        return 0

    atomic_json(lock_path, payload)
    print("ATTEMPT5 SEQUENCE COMPLEMENTARITY LOCK: CREATED")
    print("Lock:", lock_path)
    print("Payload SHA256:", payload["lock_payload_sha256"])
    print("New model training   : NONE")
    print("Threshold fitting    : NONE")
    print("Protected benchmark  : NOT ACCESSED")
    print("Mandatory experts    : E2_150, E2_650")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
