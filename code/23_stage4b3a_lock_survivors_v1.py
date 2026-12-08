#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3A Survivor/Experiment Lock v1.0

Purpose
-------
Close Stage 4B2 and freeze the evidence-supported candidates that may proceed
into the TabPFN/ESM2-650M phase. This script does NOT train a model and does
NOT access the protected B-PRIMARY test.

Frozen decisions
----------------
* Stage 4B2 must be PASS and protected_test_loaded=False.
* Primary survivor: BioHybrid, K=500, weighted-full, XGB_A evidence gate.
* Secondary survivor: RichRep, K=500, weighted-full, XGB_A evidence gate.
* No further XGBoost search.
* TabPFN screen candidates are limited to six predeclared branches:
    T1 RichRep-500 weighted-full
    T2 BioHybrid-500 weighted-full
    T3 Fused-2121 top-700 1:5
    T4 Fused-2121 top-700 weighted-full (only if feasible)
    T5 Fused-2121 top-500 1:5
    T6 Fused-2121 top-500 weighted-full (only if feasible)
* Screening seeds: 101, 202, 303; 5 outer x 3 inner folds.
* Exact historical TabPFN version is intentionally NOT guessed here.
* GNN/structure/augmentation branches remain CLOSED until the TabPFN + BiGRU
  comparison and leakage-safe late-fusion gate are complete.

Run from anywhere:
    python code/23_stage4b3a_lock_survivors_v1.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_STAGE4B2_INNER = 540
EXPECTED_STAGE4B2_OUTER = 60
EXPECTED_STAGE4B2_OOF = 85452

EXPECTED_STAGE4B2_CODE_SHA = {
    "21_stage4b2_lock_xgb_funnel_v1.py": "33ae3e3029f2692711fe0e03475cc2ed75d330096c2beac1f718606809af281f",
    "22_stage4b2_nested_xgb_funnel_v1.py": "85846932f7d59a606b2493cb044786af99b0ec71a08adf58e6f4bd1829643091",
}

PRIMARY_ID = "BioHybrid__K500__XGB_A_BASELINE__weighted_full"
SECONDARY_ID = "RichRep__K500__XGB_A_BASELINE__weighted_full"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def approx(a: float, b: float, tol: float = 5e-6) -> bool:
    return bool(np.isfinite(a) and abs(float(a) - float(b)) <= tol)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    result_dir = root / "results" / "stage4b2_xgb_v1"
    audit_dir = root / "audits" / "stage4b2_xgb_v1"
    lock_dir = root / "locks" / "stage4b3a_survivors_v1"

    paths = {
        "integrity": audit_dir / "STAGE4B2_INTEGRITY_REPORT.json",
        "sha": audit_dir / "SHA256SUMS.txt",
        "summary": result_dir / "TABLE_STAGE4B2_NESTED_SUMMARY.csv",
        "selection": result_dir / "TABLE_STAGE4B2_SELECTION_FREQUENCY.csv",
        "stability": result_dir / "TABLE_STAGE4B2_CANDIDATE_INNER_STABILITY.csv",
        "pooled": result_dir / "STAGE4B2_POOLED_OOF_METRICS_BY_SEED.csv",
        "stage4b1": root / "audits" / "stage4b1_richrep_v1_1" / "STAGE4B1_INTEGRITY_REPORT.json",
    }
    for label, p in paths.items():
        require(p, label)

    integrity = json.loads(paths["integrity"].read_text())
    if integrity.get("status") != "PASS":
        raise AssertionError("Stage 4B2 integrity status is not PASS")
    if bool(integrity.get("protected_test_loaded")):
        raise AssertionError("Stage 4B2 reports protected-test access; refusing to lock survivors")
    if integrity.get("dataset_signature_sha256") != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError("Stage 4B2 dataset signature mismatch")
    if int(integrity.get("development_rows", -1)) != EXPECTED_ROWS:
        raise AssertionError("Stage 4B2 development-row count mismatch")
    if int(integrity.get("candidate_inner_records", -1)) != EXPECTED_STAGE4B2_INNER:
        raise AssertionError("Stage 4B2 inner-candidate record count mismatch")
    if int(integrity.get("outer_metric_records", -1)) != EXPECTED_STAGE4B2_OUTER:
        raise AssertionError("Stage 4B2 outer-metric record count mismatch")
    if int(integrity.get("oof_prediction_records", -1)) != EXPECTED_STAGE4B2_OOF:
        raise AssertionError("Stage 4B2 OOF record count mismatch")

    stage4b1 = json.loads(paths["stage4b1"].read_text())
    ds = stage4b1.get("dataset", {})
    if stage4b1.get("status") != "PASS":
        raise AssertionError("Stage 4B1 is not PASS")
    if ds.get("dataset_signature_sha256") != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError("Stage 4B1/4B2 dataset signatures differ")
    if (int(ds.get("positive_rows", -1)), int(ds.get("negative_rows", -1))) != (EXPECTED_POS, EXPECTED_NEG):
        raise AssertionError("Stage 4B1 class-count mismatch")
    if stage4b1.get("isolation", {}).get("protected_test_loaded_by_this_script"):
        raise AssertionError("Stage 4B1 reports protected-test access")

    # Re-verify exact Stage 4B2 source hashes if files are still present.
    source_hashes = {}
    for name, expected in EXPECTED_STAGE4B2_CODE_SHA.items():
        p = root / "code" / name
        require(p, name)
        actual = sha256_file(p)
        source_hashes[name] = actual
        if actual != expected:
            raise AssertionError(f"Stage 4B2 source changed: {name}: {actual} != {expected}")

    summary = pd.read_csv(paths["summary"])
    selection = pd.read_csv(paths["selection"])
    stability = pd.read_csv(paths["stability"])
    pooled = pd.read_csv(paths["pooled"])

    expected_procs = {"nested_BioCore", "nested_RichRep", "nested_BioHybrid", "nested_GLOBAL"}
    if set(summary["procedure"]) != expected_procs:
        raise AssertionError("Unexpected Stage 4B2 procedure set")
    if not (summary["outer_fold_evaluations"].astype(int) == 15).all():
        raise AssertionError("Each Stage 4B2 procedure must contain 15 outer-fold evaluations")

    sidx = summary.set_index("procedure")
    rich_mcc = float(sidx.loc["nested_RichRep", "mcc_mean"])
    hybrid_mcc = float(sidx.loc["nested_BioHybrid", "mcc_mean"])
    hybrid_auprc = float(sidx.loc["nested_BioHybrid", "auprc_mean"])
    hybrid_auroc = float(sidx.loc["nested_BioHybrid", "auroc_mean"])

    # These assertions deliberately bind this lock to the audited run, not to a future rerun.
    if not approx(rich_mcc, 0.517058, 1e-5):
        raise AssertionError(f"Unexpected RichRep MCC for audited run: {rich_mcc}")
    if not approx(hybrid_mcc, 0.507405, 1e-5):
        raise AssertionError(f"Unexpected BioHybrid MCC for audited run: {hybrid_mcc}")
    if not approx(hybrid_auprc, 0.567994, 1e-5):
        raise AssertionError(f"Unexpected BioHybrid AUPRC for audited run: {hybrid_auprc}")
    if not approx(hybrid_auroc, 0.911164, 1e-5):
        raise AssertionError(f"Unexpected BioHybrid AUROC for audited run: {hybrid_auroc}")

    stability = stability.sort_values(["inner_mcc_mean", "inner_auprc_mean"], ascending=[False, False]).reset_index(drop=True)
    if len(stability) != 36:
        raise AssertionError(f"Expected 36 fixed Stage 4B2 candidates, found {len(stability)}")
    if str(stability.loc[0, "candidate_id"]) != PRIMARY_ID:
        raise AssertionError(f"Top aggregate candidate changed: {stability.loc[0, 'candidate_id']}")
    if str(stability.loc[1, "candidate_id"]) != SECONDARY_ID:
        raise AssertionError(f"Second aggregate candidate changed: {stability.loc[1, 'candidate_id']}")

    def selected_count(proc: str, needle: str) -> int:
        x = selection[(selection["procedure"] == proc) & selection["selected_candidate_id"].str.contains(needle, regex=False)]
        return int(x["outer_folds_selected"].sum())

    rich_k500 = selected_count("nested_RichRep", "RichRep__K500")
    hybrid_k500 = selected_count("nested_BioHybrid", "BioHybrid__K500")
    rich_weighted = selected_count("nested_RichRep", "weighted_full")
    hybrid_weighted = selected_count("nested_BioHybrid", "weighted_full")

    # Evidence hashes: lock every input used to make the decision.
    evidence_hashes = {str(p.relative_to(root)): sha256_file(p) for p in paths.values()}
    evidence_hashes.update({f"code/{k}": v for k, v in source_hashes.items()})

    branches = [
        {"id": "T1", "representation": "RichRep", "k": 500, "sampling": "full_pool_no_undersampling", "status": "locked_pending_tabpfn_weighting_api_audit"},
        {"id": "T2", "representation": "BioHybrid", "k": 500, "sampling": "full_pool_no_undersampling", "status": "locked_pending_tabpfn_weighting_api_audit"},
        {"id": "T3", "representation": "Fused_RichRep841_ESM650_1280", "k": 700, "sampling": "undersample_1_to_5", "status": "locked"},
        {"id": "T4", "representation": "Fused_RichRep841_ESM650_1280", "k": 700, "sampling": "full_pool_no_undersampling", "status": "locked_if_tabpfn_feasible"},
        {"id": "T5", "representation": "Fused_RichRep841_ESM650_1280", "k": 500, "sampling": "undersample_1_to_5", "status": "locked"},
        {"id": "T6", "representation": "Fused_RichRep841_ESM650_1280", "k": 500, "sampling": "full_pool_no_undersampling", "status": "locked_if_tabpfn_feasible"},
    ]

    lock = {
        "stage": "4B3A",
        "version": "1.0",
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "track": "B-PRIMARY",
            "role": "development only",
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
            "protected_test_status": "SEALED_AND_FORBIDDEN",
        },
        "stage4b2_evidence": {
            "richrep_outer_mcc_mean": rich_mcc,
            "biohybrid_outer_mcc_mean": hybrid_mcc,
            "biohybrid_outer_auprc_mean": hybrid_auprc,
            "biohybrid_outer_auroc_mean": hybrid_auroc,
            "richrep_k500_outer_selections": rich_k500,
            "biohybrid_k500_outer_selections": hybrid_k500,
            "richrep_weighted_full_outer_selections": rich_weighted,
            "biohybrid_weighted_full_outer_selections": hybrid_weighted,
            "top_aggregate_candidate": PRIMARY_ID,
            "second_aggregate_candidate": SECONDARY_ID,
        },
        "survivors": [
            {
                "rank": 1,
                "name": "BioHybrid-500",
                "definition": "13 frozen BioCore features always retained + 500 RichRep dimensions selected using training-only MI",
                "xgb_gate_configuration": PRIMARY_ID,
                "role": "primary survivor",
            },
            {
                "rank": 2,
                "name": "RichRep-500",
                "definition": "500 RichRep dimensions selected using training-only MI",
                "xgb_gate_configuration": SECONDARY_ID,
                "role": "secondary survivor",
            },
        ],
        "closed_after_stage4b2": [
            "further_XGBoost_hyperparameter_search",
            "K100",
            "nested_GLOBAL",
            "XGB_B_REGULARIZED",
            "GNN_structure_primary_track",
            "Mamba",
            "GAN_diffusion_augmentation_before_TabPFN_gate",
        ],
        "tabpfn_screen_contract": {
            "historical_version_policy": "DO_NOT_GUESS; run static provenance audit before environment creation",
            "screening_seeds": [101, 202, 303],
            "outer_folds": 5,
            "inner_folds": 3,
            "candidate_branches": branches,
            "preprocessing": "NaN->0 explicit; variance/scaling/MI fit only on current training partition; threshold from inner OOF only",
            "full_pool_branches": "run only if the chosen TabPFN implementation supports the sample/feature regime without silent truncation/subsampling that changes the intended experiment",
            "class_weighting_policy": "DO NOT assume XGBoost scale_pos_weight transfers to TabPFN; audit the selected TabPFN API before defining any weighting. Full-pool and 1:5 are sampling regimes, not silently interchangeable with class weights.",
            "finalist_expansion": "only genuine survivors expand to 5 seeds",
        },
        "esm650_contract": {
            "model": "facebook/esm2_t33_650M_UR50D",
            "framework": "transformers AutoTokenizer + AutoModel",
            "tokenizer": {"padding": True, "truncation": True, "max_length": 512},
            "pooling": "attention-mask-weighted SUM over outputs.last_hidden_state; matches released B3BPFN train_peptide_final.py, including attended special tokens",
            "dimension": 1280,
            "fine_tuning": False,
            "primary_cache_dtype": "float32",
        },
        "graph_gate": {
            "status": "CLOSED",
            "opens_only_after": [
                "Fused-2121 TabPFN completed",
                "TabPFN vs residue-BiGRU comparison completed",
                "leakage-safe late fusion evaluated",
                "protected test still sealed",
            ],
        },
        "evidence_sha256": evidence_hashes,
    }

    out = lock_dir / "STAGE4B3A_SURVIVOR_EXPERIMENT_LOCK_v1.0.json"
    atomic_json(out, lock)
    lock_sha = sha256_file(out)
    sha_path = lock_dir / "SHA256SUMS.txt"
    sha_path.write_text(f"{lock_sha}  {out.name}\n")

    print("=" * 96)
    print("STAGE 4B3A SURVIVOR / EXPERIMENT LOCK: PASS")
    print("=" * 96)
    print(f"Root              : {root}")
    print(f"Primary survivor  : BioHybrid-500")
    print(f"Secondary survivor: RichRep-500")
    print(f"TabPFN branches   : T1-T6 locked (T4/T6 feasibility-gated)")
    print(f"Protected test    : SEALED / NOT ACCESSED")
    print(f"Lock              : {out}")
    print(f"Lock SHA256       : {lock_sha}")
    print("NEXT: run Stage 4B3A static TabPFN provenance audit, then Stage 4B3B ESM2-650M cache.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nSTAGE 4B3A SURVIVOR / EXPERIMENT LOCK: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
