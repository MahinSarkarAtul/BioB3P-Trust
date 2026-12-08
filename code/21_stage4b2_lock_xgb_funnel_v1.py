#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B2 XGBoost Funnel Execution Lock v1.0

Purpose
-------
Freeze the remaining Stage 4B2 choices BEFORE any RichRep/BioHybrid XGBoost
performance result is observed. This script writes a machine-readable execution lock.

It does not train a model and does not read the protected B-PRIMARY test.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path.home() / "BioB3P_Trust"
LOCK_DIR = ROOT / "locks" / "stage4b2_xgb_v1"
LOCK_PATH = LOCK_DIR / "STAGE4B2_XGB_EXECUTION_LOCK_v1.0.json"

BASELINE_CODE = ROOT / "code" / "05_stage0_1_physchem_baselines.py"
MODEL_PROTOCOL = ROOT / "protocols" / "MODEL_SELECTION_PROTOCOL_v1.0.yaml"
BIOCORE_SPEC = ROOT / "protocols" / "BIOCORE_FEATURE_SPEC_v1.0.yaml"
STAGE4B1_REPORT = ROOT / "audits" / "stage4b1_richrep_v1_1" / "STAGE4B1_INTEGRITY_REPORT.json"
STAGE4B1_SHA = ROOT / "audits" / "stage4b1_richrep_v1_1" / "SHA256SUMS.txt"
STAGE4B2_RUNNER = ROOT / "code" / "22_stage4b2_nested_xgb_funnel_v1.py"

EXPECTED_BASELINE_SHA256 = "1c3ad1aeef1ccca27480a177273b6fae9b96279cb24c20620683c9cf15484f8e"
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_RICHREP_DIM = 841
EXPECTED_RAW_NAN = 72
EXPECTED_RAW_INF = 0

BIOCORE_CODE_NAMES = [
    "length",
    "molecular_weight",
    "net_charge_pH7_4",
    "charge_density_pH7_4",
    "isoelectric_point",
    "gravy",
    "aromatic_fraction",
    "hydrophobic_fraction",
    "polar_fraction",
    "positive_residue_fraction",
    "negative_residue_fraction",
    "proline_fraction",
    "glycine_fraction",
]

BIOCORE_SPEC_TO_CODE = {
    "length": "length",
    "molecular_weight": "molecular_weight",
    "net_charge_pH_7_4": "net_charge_pH7_4",
    "charge_density": "charge_density_pH7_4",
    "isoelectric_point": "isoelectric_point",
    "GRAVY": "gravy",
    "aromatic_fraction": "aromatic_fraction",
    "hydrophobic_fraction": "hydrophobic_fraction",
    "polar_fraction": "polar_fraction",
    "positive_fraction": "positive_residue_fraction",
    "negative_fraction": "negative_residue_fraction",
    "proline_fraction": "proline_fraction",
    "glycine_fraction": "glycine_fraction",
}

XGB_PROFILES = {
    "XGB_A_BASELINE": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 1.0,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
    "XGB_B_REGULARIZED": {
        "n_estimators": 500,
        "max_depth": 3,
        "learning_rate": 0.02,
        "min_child_weight": 2.0,
        "subsample": 0.90,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.0,
        "reg_lambda": 5.0,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def require(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def main():
    print("=" * 110)
    print("BioB3P-Trust — Stage 4B2 XGBoost Funnel Execution Lock v1.0")
    print("=" * 110)
    print("No training | No protected-test loading | Freeze remaining choices before RichRep/BioHybrid results")
    print()

    for p, label in [
        (BASELINE_CODE, "authoritative BioCore implementation"),
        (MODEL_PROTOCOL, "model-selection protocol"),
        (BIOCORE_SPEC, "BioCore specification"),
        (STAGE4B1_REPORT, "Stage 4B1 integrity report"),
        (STAGE4B1_SHA, "Stage 4B1 SHA256SUMS"),
        (STAGE4B2_RUNNER, "Stage 4B2 runner script"),
    ]:
        require(p, label)

    baseline_sha = sha256_file(BASELINE_CODE)
    if baseline_sha != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(
            f"BioCore implementation hash mismatch: {baseline_sha} != {EXPECTED_BASELINE_SHA256}"
        )

    report = json.loads(STAGE4B1_REPORT.read_text())
    if report.get("status") != "PASS":
        raise RuntimeError("Stage 4B1 integrity report is not PASS")
    ds = report["dataset"]
    ft = report["features"]
    iso = report["isolation"]
    if ds["dataset_signature_sha256"] != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Stage 4B1 dataset signature mismatch")
    if (ds["total_rows"], ds["positive_rows"], ds["negative_rows"]) != (
        EXPECTED_ROWS, EXPECTED_POS, EXPECTED_NEG
    ):
        raise RuntimeError("Stage 4B1 dataset counts mismatch")
    if ft["final_dimension"] != EXPECTED_RICHREP_DIM:
        raise RuntimeError("Stage 4B1 RichRep dimension mismatch")
    if ft["raw_nan_values"] != EXPECTED_RAW_NAN or ft["raw_inf_values"] != EXPECTED_RAW_INF:
        raise RuntimeError("Stage 4B1 raw non-finite audit changed; inspect before locking Stage 4B2")
    if iso.get("protected_test_loaded_by_this_script") is not False:
        raise RuntimeError("Stage 4B1 protected-test isolation is not confirmed")

    lock = {
        "project": "BioB3P-Trust",
        "stage": "4B2",
        "version": "1.0",
        "status": "LOCKED_BEFORE_RICHREP_XGBOOST_RESULTS",
        "created_local": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scientific_scope": {
            "track": "B-PRIMARY",
            "development_only": True,
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "protected_test_development_access": False,
            "global_homology_filtering": False,
            "peptide_deletion_for_descriptor_nan": False,
        },
        "input_locks": {
            "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
            "stage4b1_report_sha256": sha256_file(STAGE4B1_REPORT),
            "stage4b1_sha256s_sha256": sha256_file(STAGE4B1_SHA),
            "biocore_implementation_sha256": baseline_sha,
            "model_selection_protocol_sha256": sha256_file(MODEL_PROTOCOL),
            "biocore_spec_sha256": sha256_file(BIOCORE_SPEC),
            "stage4b2_runner_script_sha256": sha256_file(STAGE4B2_RUNNER),
            "richrep_dimension": EXPECTED_RICHREP_DIM,
            "richrep_raw_nan_values": EXPECTED_RAW_NAN,
            "richrep_raw_inf_values": EXPECTED_RAW_INF,
        },
        "biocore": {
            "implementation_authority": "code/05_stage0_1_physchem_baselines.py",
            "feature_count": 13,
            "code_feature_names": BIOCORE_CODE_NAMES,
            "spec_to_code_name_mapping": BIOCORE_SPEC_TO_CODE,
            "xgboost_scaling": "none; preserve prior BioCore XGBoost representation",
            "always_retained_in_biohybrid": True,
        },
        "richrep_preprocessing": {
            "raw_dimension": 841,
            "nan_transform": "constant_zero",
            "nan_transform_note": "No rows are dropped. Stage 4B1 raw NaNs remain audited; Stage 4B2 transforms NaN to 0 explicitly within each train/validation pipeline.",
            "positive_or_negative_infinity": "hard_fail",
            "variance_filter": "VarianceThreshold(threshold=0) fit on training partition only",
            "scaling": "StandardScaler fit on training partition only, before MI ranking",
            "mi_selector": "mutual_info_classif on scaled RichRep training features only",
            "mi_tie_break": "descending MI, then original feature index ascending",
            "k_grid": [100, 300, 500, 700],
            "value_based_deduplication": False,
        },
        "representations": {
            "BioCore": "13 frozen BioCore features; no K",
            "RichRep_K": "top-K train-only MI-ranked RichRep features",
            "BioHybrid_K": "all 13 BioCore features + top-K train-only MI-ranked RichRep features",
            "biohybrid_redundancy_rule": "No post-hoc correlation pruning in Stage 4B2; no unregistered redundancy threshold is introduced. BioCore is always preserved.",
            "biohybrid_total_dimensions": {"100": 113, "300": 313, "500": 513, "700": 713},
        },
        "nested_cv": {
            "screening_seeds": [101, 202, 303],
            "outer_folds": 5,
            "inner_folds": 3,
            "outer_splitter": "StratifiedKFold(shuffle=True, random_state=seed)",
            "inner_splitter": "StratifiedKFold(shuffle=True, random_state=seed + outer_fold*10000 + 17)",
            "inner_selection": ["representation", "K", "imbalance strategy", "XGBoost profile", "threshold"],
            "outer_validation_role": "estimate the entire prespecified nested procedure only; outer validation never chooses K/profile/threshold for its own fold",
            "threshold_grid": {"start": 0.05, "stop": 0.95, "points": 181},
            "threshold_rule": "maximize MCC on inner OOF probabilities; exact tie -> threshold closest to 0.5, then lower threshold",
            "candidate_rank": ["higher inner MCC", "higher inner AUPRC", "lower model complexity", "lexical candidate id"],
        },
        "imbalance": {
            "weighted_full": {
                "training_rows": "all current training-partition rows",
                "scale_pos_weight": "N_negative/N_positive computed from current training partition only",
                "ensemble_draws": 1,
            },
            "undersample_1_to_5": {
                "training_rows": "all positives + exactly 5*N_positive negatives when available",
                "sampling_scope": "classifier fitting only; feature preprocessing/MI sees the full current training partition",
                "scale_pos_weight": 1.0,
                "screening_draws": 3,
                "draw_rule": "same deterministic negative draw is reused across representations/profiles for the same seed/fold/draw",
                "prediction_rule": "average probabilities across the three precommitted draws before thresholding",
            },
        },
        "xgboost": {
            "profiles": XGB_PROFILES,
            "fixed": {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "verbosity": 0,
                "missing": "NaN is not passed to XGBoost; Stage 4B2 explicit zero transform is applied first",
            },
            "execution_threads": "min(user --n-jobs, available CPU); not a selected hyperparameter",
            "gpu": False,
            "rationale": "small locked profile set; no giant hyperparameter search",
        },
        "candidate_space": {
            "BioCore": 4,
            "RichRep": 16,
            "BioHybrid": 16,
            "total_per_outer_fold": 36,
            "total_candidate_inner_evaluations": 36 * 5 * 3,
        },
        "metrics": {
            "primary": ["MCC", "AUPRC"],
            "secondary": ["AUROC", "balanced_accuracy", "sensitivity", "specificity", "precision", "F1"],
        },
        "procedures_reported_on_outer_validation": [
            "nested_BioCore",
            "nested_RichRep",
            "nested_BioHybrid",
            "nested_GLOBAL",
        ],
        "resume_contract": {
            "candidate_checkpoint": "atomic JSON after each completed candidate inner evaluation",
            "outer_procedure_checkpoint": "atomic JSON+NPZ after each completed outer procedure evaluation",
            "fold_completion_marker": "written only after all four outer procedures are complete",
            "rerun": "same command validates signatures and skips completed checkpoints",
        },
        "claims": {
            "no_sota_from_development_point_estimate": True,
            "protected_test_opened_once_after_final_lock": True,
            "note": "Stage 4B2 is development selection/evaluation only. Final superiority requires paired protected-test uncertainty according to the frozen protocol.",
        },
        "software_at_lock_creation": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
    }
    lock["execution_lock_sha256"] = canonical_json_hash(lock)

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LOCK_PATH.with_suffix(LOCK_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, LOCK_PATH)

    print(f"BioCore SHA256       : {baseline_sha}")
    print(f"Dataset signature    : {EXPECTED_DATASET_SIGNATURE}")
    print(f"RichRep dimension    : {EXPECTED_RICHREP_DIM}")
    print(f"Raw NaN / Inf        : {EXPECTED_RAW_NAN} / {EXPECTED_RAW_INF}")
    print(f"XGB profiles         : {', '.join(XGB_PROFILES)}")
    print(f"Runner SHA256        : {sha256_file(STAGE4B2_RUNNER)}")
    print("Candidate space/fold : 36")
    print("Screening            : 3 seeds x 5 outer x 3 inner")
    print("Protected test        : development access FALSE")
    print(f"Execution lock SHA256: {lock['execution_lock_sha256']}")
    print(f"WROTE                 : {LOCK_PATH}")
    print("STAGE 4B2 EXECUTION LOCK: PASS")


if __name__ == "__main__":
    main()
