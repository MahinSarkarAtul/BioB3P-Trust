#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3D T4 Five-Seed Confirmation Lock v1.0

Purpose
-------
Freeze the post-Stage-4B3C survivor decision BEFORE evaluating the two
confirmation seeds (404, 505).

Locked survivor
---------------
T4 = Fusion2121 -> train-only MI top-700 -> full training distribution
     -> TabPFN distribution 7.1.1 / explicit model v2.6.

This script:
* verifies the audited Stage 4B3C result artifacts by exact SHA256;
* independently confirms that T4 is the overall Stage 4B3C winner on
  MCC, AUPRC, and AUROC;
* verifies the parent TabPFN execution lock and checkpoint hash;
* binds the new runner and packer by SHA256;
* locks confirmation seeds 404 and 505 before any new result is generated;
* never loads or parses the protected 85+85 test.

Run once after placing scripts 31/32/33 in ~/BioB3P_Trust/code:
    python code/31_stage4b3d_lock_t4_5seed_v1.py --lock
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_TABPFN_DIST = "7.1.1"
EXPECTED_MODEL_VERSION = "v2.6"
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_FUSED = 2121
EXPECTED_RAW_NAN = 72

# Exact Stage 4B3C artifacts audited in the user-provided evidence pack.
EXPECTED_PARENT_HASHES = {
    "locks/stage4b3c_tabpfn_v1/STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json":
        "9c496d5047e61563c3ce7f613443549643bb6f08274a17328cf53d9644e70495",
    "results/stage4b3c_tabpfn26_v1/STAGE4B3C_OUTER_METRICS.csv":
        "95081bd94c98b74efb5b5dfbc5701ac32b15d6d94b68e00c5c648d2f78f9a351",
    "results/stage4b3c_tabpfn26_v1/STAGE4B3C_OOF_PREDICTIONS.csv":
        "1bb1430d8acfe17ba9c430f95b31682a2c6bb0434294da15f7eff5f821f0a2c0",
    "results/stage4b3c_tabpfn26_v1/TABLE_STAGE4B3C_NESTED_SUMMARY.csv":
        "263abd16914afe7c60c21b4e464845010324b7d0fa81bb30fc14010368363406",
    "results/stage4b3c_tabpfn26_v1/STAGE4B3C_POOLED_OOF_METRICS_BY_SEED.csv":
        "0600f58a325c286abfd565428d6ac452ed406e77a6d6bcf18573713982201671",
    "results/stage4b3c_tabpfn26_v1/TABLE_STAGE4B3C_OUTER_FEATURE_FREQUENCY.csv":
        "c1cf3d35c995cd00b4a6ae087da87295e9d476e7ac32cac25bb8be51b0cc7fcb",
    "audits/stage4b3c_tabpfn26_v1/STAGE4B3C_INTEGRITY_REPORT.json":
        "35ef8e50b77854856765dfbc05a08f877014bd47386343e884cde20fe7599baf",
    "code/29_stage4b3c_nested_tabpfn26_v1.py":
        "81127e6d0d70c9612b1e5e131087aa39c88544069d1ea4ca0cad63e7e445d6ff",
}

T4 = {"id": "T4", "representation": "Fusion2121", "k": 700, "sampling": "full"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(obj) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def dataset_signature(df: pd.DataFrame) -> str:
    lines = [
        f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}"
        for r in df.itertuples(index=False)
    ]
    return sha256_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--lock", action="store_true")
    args = ap.parse_args()
    if not args.lock:
        raise SystemExit("Use --lock. This script only creates the pre-confirmation execution lock.")

    root = args.root.expanduser().resolve()
    code_self = Path(__file__).resolve()
    runner = root / "code" / "32_stage4b3d_t4_5seed_confirm_v1.py"
    packer = root / "code" / "33_pack_stage4b3d_evidence.sh"

    # Verify all exact Stage 4B3C audited artifacts.
    for rel, expected in EXPECTED_PARENT_HASHES.items():
        p = root / rel
        require(p, rel)
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Parent Stage 4B3C artifact changed: {rel}\nexpected={expected}\nactual  ={actual}")

    require(runner, "Stage 4B3D runner")
    require(packer, "Stage 4B3D evidence packer")

    parent_lock_path = root / "locks/stage4b3c_tabpfn_v1/STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json"
    parent_lock = json.loads(parent_lock_path.read_text())
    recorded_parent_self = parent_lock.get("execution_lock_sha256")
    tmp_parent = dict(parent_lock)
    tmp_parent.pop("execution_lock_sha256", None)
    if recorded_parent_self != canonical_hash(tmp_parent):
        raise RuntimeError("Parent Stage 4B3C execution-lock self hash is invalid")
    if parent_lock.get("status") != "LOCKED_BEFORE_B_PRIMARY_TABPFN_RESULTS":
        raise RuntimeError("Parent Stage 4B3C lock status is invalid")
    if parent_lock["dataset"]["dataset_signature_sha256"] != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Parent dataset signature mismatch")
    if parent_lock["tabpfn"]["package_version"] != EXPECTED_TABPFN_DIST:
        raise RuntimeError("Parent TabPFN distribution mismatch")
    if parent_lock["tabpfn"]["model_version"] != EXPECTED_MODEL_VERSION:
        raise RuntimeError("Parent TabPFN model version mismatch")

    checkpoint = Path(parent_lock["tabpfn"]["checkpoint_path"]).expanduser()
    require(checkpoint, "locked TabPFN v2.6 checkpoint")
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != parent_lock["tabpfn"]["checkpoint_sha256"]:
        raise RuntimeError("TabPFN checkpoint bytes changed after Stage 4B3C")

    integrity_path = root / "audits/stage4b3c_tabpfn26_v1/STAGE4B3C_INTEGRITY_REPORT.json"
    integrity = json.loads(integrity_path.read_text())
    if integrity.get("status") != "PASS":
        raise RuntimeError("Stage 4B3C integrity report is not PASS")
    if integrity.get("observed_outer_branch_records") != 90:
        raise RuntimeError("Stage 4B3C does not contain exactly 90 outer branch records")
    if integrity.get("oof_prediction_records") != 128178:
        raise RuntimeError("Stage 4B3C OOF record count mismatch")
    if bool(integrity.get("protected_test_loaded")):
        raise RuntimeError("Parent integrity report indicates protected-test access")

    # Re-derive the survivor from the audited summary rather than trusting prose.
    summary_path = root / "results/stage4b3c_tabpfn26_v1/TABLE_STAGE4B3C_NESTED_SUMMARY.csv"
    summary = pd.read_csv(summary_path)
    required_cols = {"branch", "outer_fold_evaluations", "mcc_mean", "auprc_mean", "auroc_mean"}
    if not required_cols.issubset(summary.columns):
        raise RuntimeError("Stage 4B3C summary schema changed")
    if set(summary.branch.astype(str)) != {"T1", "T2", "T3", "T4", "T5", "T6"}:
        raise RuntimeError("Stage 4B3C branch universe changed")
    if not np.all(summary.outer_fold_evaluations.to_numpy(int) == 15):
        raise RuntimeError("Each Stage 4B3C branch must have exactly 15 outer evaluations")
    winners = {
        "mcc": str(summary.loc[summary.mcc_mean.idxmax(), "branch"]),
        "auprc": str(summary.loc[summary.auprc_mean.idxmax(), "branch"]),
        "auroc": str(summary.loc[summary.auroc_mean.idxmax(), "branch"]),
    }
    if set(winners.values()) != {"T4"}:
        raise RuntimeError(f"T4 is not the unique overall winner on all three primary metrics: {winners}")
    t4row = summary.loc[summary.branch == "T4"].iloc[0]

    # Validate B-PRIMARY development universe without any protected-test path.
    manifest_path = root / "cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    fused_path = root / "cache/stage4b3b_fusion2121_v1/FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy"
    fused_names_path = root / "cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json"
    for p, label in [(manifest_path, "development manifest"), (fused_path, "Fusion2121 matrix"), (fused_names_path, "Fusion feature names")]:
        require(p, label)

    # Bind these data artifacts to the parent lock.
    for p in [manifest_path, fused_path, fused_names_path]:
        rel = str(p.relative_to(root))
        expected = parent_lock["artifact_sha256"].get(rel)
        if expected is None or sha256_file(p) != expected:
            raise RuntimeError(f"Data artifact no longer matches parent execution lock: {rel}")

    manifest = pd.read_csv(manifest_path)
    if len(manifest) != EXPECTED_ROWS or manifest.row_index.tolist() != list(range(EXPECTED_ROWS)):
        raise RuntimeError("Development manifest row contract changed")
    y = manifest.label.to_numpy(np.int8)
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise RuntimeError("Development class counts changed")
    if set(manifest.source_split.astype(str)) != {"B-PRIMARY-development"}:
        raise RuntimeError("Non-development rows detected")
    sig = dataset_signature(manifest)
    if sig != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Development dataset signature changed")

    fused = np.load(fused_path, mmap_mode="r")
    if fused.shape != (EXPECTED_ROWS, EXPECTED_FUSED):
        raise RuntimeError(f"Fusion matrix shape changed: {fused.shape}")
    if int(np.isnan(fused).sum()) != EXPECTED_RAW_NAN or int(np.isinf(fused).sum()) != 0:
        raise RuntimeError("Fusion raw missingness/infinity contract changed")

    if md.version("tabpfn") != EXPECTED_TABPFN_DIST:
        raise RuntimeError(f"Installed tabpfn must remain {EXPECTED_TABPFN_DIST}; found {md.version('tabpfn')}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stage 4B3D")
    gpu = torch.cuda.get_device_properties(0)

    software = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "tabpfn_distribution": md.version("tabpfn"),
        "scikit_learn": md.version("scikit-learn"),
    }

    artifact_hashes = dict(EXPECTED_PARENT_HASHES)
    for p in [manifest_path, fused_path, fused_names_path, code_self, runner, packer]:
        artifact_hashes[str(p.relative_to(root))] = sha256_file(p)

    lock = {
        "stage": "4B3D",
        "version": "1.0",
        "status": "LOCKED_BEFORE_T4_SEEDS_404_505_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "parent_stage": {
            "stage": "4B3C",
            "execution_lock_sha256": recorded_parent_self,
            "integrity_status": integrity["status"],
            "outer_branch_records": 90,
            "oof_prediction_records": 128178,
            "winner_rederived": winners,
            "t4_stage4b3c": {
                "outer_fold_evaluations": 15,
                "mcc_mean": float(t4row.mcc_mean),
                "mcc_sd": float(t4row.mcc_sd),
                "auprc_mean": float(t4row.auprc_mean),
                "auroc_mean": float(t4row.auroc_mean),
            },
        },
        "dataset": {
            "track": "B-PRIMARY",
            "role": "development only",
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "dataset_signature_sha256": sig,
            "protected_test_status": "SEALED_AND_FORBIDDEN",
        },
        "survivor": T4,
        "decision": {
            "primary_survivor": "T4",
            "secondary_locked_ablation": "T6",
            "reason": "T4 was the unique aggregate Stage 4B3C winner on MCC, AUPRC, and AUROC across 15 outer evaluations; only T4 is expanded.",
            "no_further_screening_branches": ["T1", "T2", "T3", "T5", "T6"],
        },
        "cv": {
            "historical_screening_seeds": [101, 202, 303],
            "confirmation_seeds": [404, 505],
            "combined_final_seeds": [101, 202, 303, 404, 505],
            "outer_folds": 5,
            "inner_folds": 3,
            "outer_split": "StratifiedKFold(shuffle=True, random_state=seed)",
            "inner_split": "StratifiedKFold(shuffle=True, random_state=seed + outer_fold*10000 + 17)",
            "threshold_grid": "0.05..0.95 inclusive step 0.005; maximize inner-OOF MCC; tie closest to 0.5 then lower threshold",
        },
        "preprocessing": {
            "representation": "raw Fusion2121 = RichRep841 + ESM2-650M masked-sum1280",
            "missing": "constant zero; no missingness indicators; no row deletion",
            "variance_filter": "fit on current training partition only",
            "scaling": "StandardScaler fit on current training partition only",
            "mutual_information": "mutual_info_classif fit on current training partition only",
            "feature_count": 700,
            "sampling": "full applicable training partition; no class weights; no undersampling",
        },
        "tabpfn": {
            "package_version": EXPECTED_TABPFN_DIST,
            "model_version": EXPECTED_MODEL_VERSION,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "scientific_n_estimators": int(parent_lock["tabpfn"]["scientific_n_estimators"]),
            "scientific_device": "cuda",
            "scientific_fit_mode": parent_lock["tabpfn"]["scientific_fit_mode"],
            "scientific_memory_saving_mode": bool(parent_lock["tabpfn"]["scientific_memory_saving_mode"]),
            "scientific_inference_precision": parent_lock["tabpfn"]["scientific_inference_precision"],
            "balance_probabilities": bool(parent_lock["tabpfn"]["balance_probabilities"]),
            "average_before_softmax": bool(parent_lock["tabpfn"]["average_before_softmax"]),
            "ignore_pretraining_limits": bool(parent_lock["tabpfn"]["ignore_pretraining_limits"]),
            "validation_prediction_batching": "FORBIDDEN",
        },
        "q1_reporting": {
            "primary_metrics": ["MCC", "AUPRC", "AUROC"],
            "secondary_metrics": ["balanced_accuracy", "sensitivity", "specificity", "precision", "NPV", "F1", "accuracy"],
            "probability_metrics": ["Brier"],
            "development_reporting": "outer-fold mean, SD, descriptive t-based 95% CI, plus pooled OOF by seed",
            "final_protected_test_reporting": "paired bootstrap CIs/differences to be performed only after final lock",
        },
        "gpu": {
            "name": gpu.name,
            "total_vram_bytes": int(gpu.total_memory),
            "memory_policy": "Do not automatically alter scientific settings after OOM; preserve checkpoints and fail loudly.",
        },
        "software": software,
        "closed": [
            "protected test",
            "new K search",
            "new TabPFN-2.6 hyperparameter search",
            "re-expansion of T1/T2/T3/T5/T6",
            "test-driven calibration or thresholding",
        ],
        "artifact_sha256": artifact_hashes,
    }
    lock["execution_lock_sha256"] = canonical_hash(lock)

    lock_dir = root / "locks/stage4b3d_t4_5seed_v1"
    audit_dir = root / "audits/stage4b3d_t4_5seed_v1"
    lock_path = lock_dir / "STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json"
    preflight_path = audit_dir / "STAGE4B3D_LOCK_PREFLIGHT.json"

    if lock_path.exists():
        existing = json.loads(lock_path.read_text())
        existing_recorded = existing.get("execution_lock_sha256")
        existing_tmp = dict(existing)
        existing_tmp.pop("execution_lock_sha256", None)
        if existing_recorded != canonical_hash(existing_tmp):
            raise RuntimeError("Existing Stage 4B3D lock has an invalid self-hash")
        if existing.get("status") != "LOCKED_BEFORE_T4_SEEDS_404_505_RESULTS":
            raise RuntimeError("Existing Stage 4B3D lock has an unexpected status")
        # An execution lock is immutable. Re-running this script is allowed only
        # when the currently installed code/data still match that original lock.
        for q in [code_self, runner, packer, manifest_path, fused_path, fused_names_path]:
            rel = str(q.relative_to(root))
            expected = existing.get("artifact_sha256", {}).get(rel)
            actual = sha256_file(q)
            if expected != actual:
                raise RuntimeError(f"Current artifact no longer matches existing Stage 4B3D lock: {rel}")
        for rel, expected in EXPECTED_PARENT_HASHES.items():
            if existing.get("artifact_sha256", {}).get(rel) != expected:
                raise RuntimeError(f"Existing Stage 4B3D lock is not bound to the audited parent artifact: {rel}")
        lock = existing
        print(f"Existing immutable lock verified and retained: {lock_path}")
    else:
        atomic_json(lock_path, lock)

    atomic_json(preflight_path, {
        "status": "PASS",
        "stage": "4B3D-lock",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "parent_artifacts_verified": len(EXPECTED_PARENT_HASHES),
        "t4_winner_rederived": winners,
        "confirmation_seeds": [404, 505],
        "protected_test_loaded": False,
    })

    print("=" * 108)
    print("STAGE 4B3D T4 FIVE-SEED CONFIRMATION LOCK: PASS")
    print("=" * 108)
    print(f"Root                  : {root}")
    print(f"Primary survivor      : T4 = Fusion2121 -> MI700 -> FULL -> TabPFN-2.6")
    print(f"Historical seeds      : [101, 202, 303]")
    print(f"Confirmation seeds    : [404, 505]")
    print(f"Parent 4B3C winner    : {winners}")
    print(f"TabPFN checkpoint SHA : {checkpoint_sha}")
    print(f"Execution lock SHA    : {lock['execution_lock_sha256']}")
    print(f"Protected test        : NOT LOADED / SEALED")
    print(f"Lock                  : {lock_path}")
    print("NEXT: run the Stage 4B3D runner. No Stage 4B3D performance result existed before this lock.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nSTAGE 4B3D LOCK: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
