#!/usr/bin/env python3
"""
BioB3P-Trust — Attempt-5 Phase 2 scientific/execution lock v1.0.0.

Creates an immutable, fail-closed lock BEFORE any BioView model result exists.
It binds the exact development inputs, all 25 historical T4 inner-state files,
the promoted Phase-1 decision artifact, and the Phase-2 code bytes.

No model training and no protected-benchmark access occur here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

STAGE = "ATTEMPT5_BIOVIEW_EXPERT_REPRESENTATION"
VERSION = "1.0.0"
STATUS = "LOCKED_BEFORE_BIOVIEW_RESULTS"
ROOT = Path.home() / "BioB3P_Trust"
LOCK_REL = Path("locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json")

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
TARGET_PRIOR = 0.50
SEEDS = [101, 202, 303, 404, 505]
N_OUTER = 5
N_INNER = 3

EXPECTED_INPUT_HASHES = {
    "cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv": "8193da1c795e95bec80df34dc71a2b1da1db468b2f8291fbac394740964e5d19",
    "cache/stage4b1_richrep_v1_1/RICHREP_841_RAW_FLOAT64.npy": "1dcffd18ff96bd21f5c3ad86ca998c6d63e489490b1ada7f116f5a787b1090e9",
    "cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json": "ffa445ccd734478021547d4af1a1e8797ea70862bd7b5f4063334fb844805a50",
    "results/phase1/b_primary_train_features.csv": "1be9d8bfc9250daa4e399996e0d4762830cfe9d14ba7c76e2d8d977c4b8800b8",
    "code/05_stage0_1_physchem_baselines.py": "1c3ad1aeef1ccca27480a177273b6fae9b96279cb24c20620683c9cf15484f8e",
    "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json": "f386d51c43950e022a44ebea04a211a9a1e1b6053564c6f4b0df4d9c046c63c2",
    "locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json": "8b78022007a3978ab416c6d2c88a7805ae92539aabda520f46ec1ac8bf2f39c4",
}

CODE_RELS = [
    "code/50_attempt5_lock_bioview_expert_repr_v1.py",
    "code/51_attempt5_bioview_expert_repr_v1.py",
    "code/52_attempt5_bioview_q1_tables_figures_v1.py",
    "code/53_pack_attempt5_bioview_evidence.sh",
]

BIOCORE = [
    "length", "molecular_weight", "net_charge_pH7_4", "charge_density_pH7_4",
    "isoelectric_point", "gravy", "aromatic_fraction", "hydrophobic_fraction",
    "polar_fraction", "positive_residue_fraction", "negative_residue_fraction",
    "proline_fraction", "glycine_fraction",
]
RICH_VIEWS = [
    ["AAC", 20], ["DPC", 400], ["CTDC", 39], ["CTDT", 39], ["CTDD", 195],
    ["PAAC", 23], ["QSOrder", 46], ["APAAC", 26], ["GAAC", 5], ["Moran", 24], ["Geary", 24],
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(obj: dict) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def t4_state_path(root: Path, seed: int, fold: int) -> Path:
    stage = "stage4b3c_tabpfn26_v1" if seed in (101, 202, 303) else "stage4b3d_t4_5seed_v1"
    return root / f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}/T4_STATE.npz"


def t4_state_json_path(root: Path, seed: int, fold: int) -> Path:
    return t4_state_path(root, seed, fold).with_suffix(".json")


def build_lock(root: Path) -> dict:
    input_hashes = {}
    for rel, expected in EXPECTED_INPUT_HASHES.items():
        p = root / rel
        require(p, rel)
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Authoritative input hash mismatch: {rel}: {actual} != {expected}")
        input_hashes[rel] = actual

    # Bind the two large/derived prediction artifacts by their current bytes as well.
    for rel in [
        "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv",
        "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv",
    ]:
        p = root / rel
        require(p, rel)
        input_hashes[rel] = sha256_file(p)

    code_hashes = {}
    for rel in CODE_RELS:
        p = root / rel
        require(p, rel)
        code_hashes[rel] = sha256_file(p)

    t4_npz = {}
    t4_json = {}
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            key = f"seed_{seed:04d}_fold_{fold:02d}"
            p = t4_state_path(root, seed, fold)
            require(p, f"T4 state {key}")
            t4_npz[key] = sha256_file(p)
            jp = t4_state_json_path(root, seed, fold)
            if jp.is_file():
                t4_json[key] = sha256_file(jp)

    runner_sha = code_hashes["code/51_attempt5_bioview_expert_repr_v1.py"]
    lock = {
        "stage": STAGE,
        "version": VERSION,
        "status": STATUS,
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "name": "B-PRIMARY development",
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
            "protected_benchmark_allowed": False,
        },
        "parent_phase": {
            "name": "Attempt-5 Phase 1 target-prior decision alignment",
            "decision_required": "PROMOTE_D1_TARGET_PRIOR_POLICY",
            "target_positive_prior": TARGET_PRIOR,
            "audit_sha256": input_hashes["audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json"],
            "lock_sha256": input_hashes["locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json"],
        },
        "cross_fitting": {
            "seeds": SEEDS,
            "outer_folds": N_OUTER,
            "inner_folds": N_INNER,
            "base_training_feature_rule": "every training-row expert probability must be out-of-fold for that row",
            "meta_threshold_rule": "P1 and P2 thresholds selected from meta-cross-fitted outer-training probabilities only",
            "outer_validation_rule": "untouched until all base/meta fits and threshold selection for the fold are complete",
        },
        "views": {
            "BioCore13": BIOCORE,
            "RichRep_family_blocks": RICH_VIEWS,
            "total_views": 12,
            "total_probability_channels": 36,
            "missing_faculty_descriptors": "deferred; this phase tests the probability-representation concept using already-validated views",
        },
        "base_learners": {
            "LR": {"C": 1.0, "penalty": "l2", "solver": "liblinear", "class_weight": "balanced", "max_iter": 5000},
            "RBF_SVM": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "probability": True, "class_weight": "balanced", "cache_size_MiB": 2048},
            "ExtraTrees": {"n_estimators": 300, "criterion": "gini", "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "balanced", "n_jobs": 1},
            "preprocessing": ["constant-zero imputation", "zero-variance removal", "StandardScaler for LR/SVM only"],
            "training_row_order": "deterministically permuted within every fit",
            "hyperparameter_search": False,
        },
        "meta_learner": {
            "type": "elastic-net logistic regression",
            "C": 1.0, "l1_ratio": 0.5, "solver": "saga", "class_weight": "balanced",
            "max_iter": 20000, "tol": 1e-5,
            "P1_input": "36 cross-fitted biological-view probabilities",
            "P2_input": ["historical T4 probability", "P1 probability"],
            "hyperparameter_search": False,
        },
        "branches": {
            "P0": "immutable historical T4 probabilities + exact promoted Phase-1 D1 fold threshold",
            "P1": "cross-fitted biological-view probability representation + sparse meta-expert",
            "P2": "T4 + P1 sparse cross-fitted late stack",
        },
        "decision_policy": {
            "target_positive_prior": TARGET_PRIOR,
            "candidate_thresholds": "unique inner/meta-OOF score boundaries plus an all-negative boundary",
            "objective": "target-prior MCC reconstructed from sensitivity/specificity",
            "tie_break": ["higher target-prior MCC", "closer to 0.5", "lower threshold"],
        },
        "promotion_rule": {
            "primary": "mean paired P2-P0 target-prior MCC > 0",
            "consistency": "P2 target-prior MCC wins >=15/25 matched outer folds and >=4/5 seed-level pooled OOF evaluations",
            "ranking_guardrail": "at least one of mean AUROC or target-prior AUPRC improves; neither may decrease by >0.002",
            "no_adaptive_reopening": True,
        },
        "reporting": {
            "primary": ["target-prior MCC", "AUROC", "target-prior AUPRC"],
            "secondary": ["source MCC", "source AUPRC", "balanced accuracy", "sensitivity", "specificity", "precision", "F1"],
            "calibration_reference": ["overall Brier", "positive Brier", "negative Brier", "class-balanced Brier"],
            "uncertainty_note": "25 repeated outer folds reuse the same peptides; fold mean±SD are descriptive, not independent-sample inferential confidence intervals",
            "figure_standard": "600-dpi PNG plus vector PDF and SVG; bold legible labels/ticks/annotations",
        },
        "resume_policy": {
            "per_channel_atomic_state": True,
            "per_inner_fit_checkpoint": True,
            "per_outer_fit_checkpoint": True,
            "per_fold_final_checkpoint": True,
            "first_signal": "safe pause after current sklearn fit is durably checkpointed",
            "second_signal": "emergency hard interrupt; current fit may repeat",
        },
        "forbidden": [
            "protected 85+85 prediction or label access",
            "new descriptor-family search after seeing Phase-2 results",
            "base/meta hyperparameter tuning",
            "undersampling, SMOTE, ADASYN or augmentation in this phase",
            "new PLM, PEFT or GNN training",
            "threshold tuning on outer validation or protected benchmark",
            "partial-run promotion decisions",
        ],
        "input_artifact_sha256": input_hashes,
        "t4_state_sha256": t4_npz,
        "t4_state_json_sha256": t4_json,
        "code_sha256": code_hashes,
        "runner_sha256": runner_sha,
    }
    lock["lock_payload_sha256"] = canonical_hash(lock)
    return lock


def verify_existing(path: Path, fresh: dict) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    stored = obj.get("lock_payload_sha256")
    body = dict(obj)
    body.pop("lock_payload_sha256", None)
    if stored != canonical_hash(body):
        raise RuntimeError("Existing BioView lock self-hash is invalid")
    # Creation time is allowed to differ from a newly reconstructed candidate.
    compare_keys = [
        "stage", "version", "status", "dataset", "parent_phase", "cross_fitting", "views",
        "base_learners", "meta_learner", "branches", "decision_policy", "promotion_rule",
        "reporting", "resume_policy", "forbidden", "input_artifact_sha256", "t4_state_sha256",
        "t4_state_json_sha256", "code_sha256", "runner_sha256",
    ]
    for key in compare_keys:
        if obj.get(key) != fresh.get(key):
            raise RuntimeError(f"Existing immutable BioView lock differs in '{key}'. Version the phase; do not overwrite.")
    print("ATTEMPT5 BIOVIEW LOCK: REUSE VERIFIED")
    print(f"lock={path}")
    print(f"lock_payload_sha256={stored}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    fresh = build_lock(root)
    out = root / LOCK_REL
    if out.exists():
        verify_existing(out, fresh)
        return 0
    atomic_json(out, fresh)
    print("ATTEMPT5 BIOVIEW EXPERT REPRESENTATION LOCK: CREATED")
    print(f"lock={out}")
    print(f"lock_payload_sha256={fresh['lock_payload_sha256']}")
    print("Protected benchmark: NOT ACCESSED")
    print("Model training      : NONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
