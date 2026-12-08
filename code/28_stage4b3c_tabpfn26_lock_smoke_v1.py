#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3C TabPFN-2.6 Preflight / Smoke / Execution Lock v1.0

Purpose
-------
* Bind Stage 4B3C to the already-audited B-PRIMARY development universe.
* Verify Stage 4B3A/B artifacts and exact source hashes.
* Verify the installed TabPFN distribution/API.
* Explicitly select ModelVersion.V2_6; never use package default.
* Run a SYNTHETIC GPU smoke only (no scientific result).
* Hash the downloaded TabPFN checkpoint after the smoke.
* Create an execution lock BEFORE any B-PRIMARY TabPFN performance result.

This script never loads/parses the protected 85+85 test.

Run:
    python code/28_stage4b3c_tabpfn26_lock_smoke_v1.py --smoke-and-lock
"""
from __future__ import annotations

import argparse
import gc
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

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_TABPFN_DIST = "7.1.1"
EXPECTED_MODEL_VERSION = "v2.6"
EXPECTED_FUSION_DIM = 2121
EXPECTED_RICH_DIM = 841
EXPECTED_ESM_DIM = 1280
EXPECTED_RAW_NAN = 72
EXPECTED_BASELINE_SHA256 = "1c3ad1aeef1ccca27480a177273b6fae9b96279cb24c20620683c9cf15484f8e"

BRANCHES = [
    {"id": "T1", "representation": "RichRep", "k": 500, "sampling": "full"},
    {"id": "T2", "representation": "BioHybrid", "k": 500, "sampling": "full"},
    {"id": "T3", "representation": "Fusion2121", "k": 700, "sampling": "undersample_1_to_5"},
    {"id": "T4", "representation": "Fusion2121", "k": 700, "sampling": "full"},
    {"id": "T5", "representation": "Fusion2121", "k": 500, "sampling": "undersample_1_to_5"},
    {"id": "T6", "representation": "Fusion2121", "k": 500, "sampling": "full"},
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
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
    ap.add_argument("--smoke-and-lock", action="store_true")
    args = ap.parse_args()
    if not args.smoke_and_lock:
        raise SystemExit("Use --smoke-and-lock. This stage intentionally has no performance mode.")

    root = args.root.expanduser().resolve()
    code_self = Path(__file__).resolve()
    runner = root / "code" / "29_stage4b3c_nested_tabpfn26_v1.py"
    packer = root / "code" / "30_pack_stage4b3c_evidence.sh"

    survivor_lock = root / "locks" / "stage4b3a_survivors_v1" / "STAGE4B3A_SURVIVOR_EXPERIMENT_LOCK_v1.0.json"
    fusion_report = root / "audits" / "stage4b3b_fusion2121_v1" / "STAGE4B3B_FUSION2121_INTEGRITY_REPORT.json"
    esm_report = root / "audits" / "stage4b3b_esm650_v1" / "STAGE4B3B_INTEGRITY_REPORT.json"
    rich_report = root / "audits" / "stage4b1_richrep_v1_1" / "STAGE4B1_INTEGRITY_REPORT.json"

    manifest_path = root / "cache" / "stage4b1_richrep_v1_1" / "B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    rich_path = root / "cache" / "stage4b1_richrep_v1_1" / "RICHREP_841_RAW_FLOAT64.npy"
    rich_names_path = root / "cache" / "stage4b1_richrep_v1_1" / "RICHREP_841_FEATURE_NAMES.json"
    fusion_path = root / "cache" / "stage4b3b_fusion2121_v1" / "FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy"
    fusion_names_path = root / "cache" / "stage4b3b_fusion2121_v1" / "FUSED_2121_FEATURE_NAMES.json"
    baseline_code = root / "code" / "05_stage0_1_physchem_baselines.py"

    for p, label in [
        (runner, "Stage 4B3C runner"),
        (packer, "Stage 4B3C evidence packer"),
        (survivor_lock, "Stage 4B3A survivor lock"),
        (fusion_report, "Stage 4B3B fusion report"),
        (esm_report, "Stage 4B3B ESM650 report"),
        (rich_report, "Stage 4B1 RichRep report"),
        (manifest_path, "development manifest"),
        (rich_path, "RichRep matrix"),
        (rich_names_path, "RichRep feature names"),
        (fusion_path, "Fused-2121 matrix"),
        (fusion_names_path, "Fused feature names"),
        (baseline_code, "locked BioCore implementation"),
    ]:
        require(p, label)

    s4a = json.loads(survivor_lock.read_text())
    f_report = json.loads(fusion_report.read_text())
    e_report = json.loads(esm_report.read_text())
    r_report = json.loads(rich_report.read_text())

    if s4a.get("status") != "PASS":
        raise AssertionError("Stage 4B3A survivor lock is not PASS")
    if f_report.get("status") != "PASS" or e_report.get("status") != "PASS" or r_report.get("status") != "PASS":
        raise AssertionError("One or more prerequisite reports are not PASS")
    if s4a["dataset"]["dataset_signature_sha256"] != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError("Stage 4B3A dataset signature mismatch")
    if bool(f_report.get("isolation", {}).get("protected_test_loaded")):
        raise AssertionError("Stage 4B3B fusion report indicates protected-test access")
    if bool(e_report.get("isolation", {}).get("protected_test_loaded")):
        raise AssertionError("Stage 4B3B ESM report indicates protected-test access")

    manifest = pd.read_csv(manifest_path)
    if len(manifest) != EXPECTED_ROWS:
        raise AssertionError(f"Manifest rows {len(manifest)} != {EXPECTED_ROWS}")
    if manifest.row_index.tolist() != list(range(EXPECTED_ROWS)):
        raise AssertionError("Manifest order is not contiguous 0..7120")
    y = manifest.label.to_numpy(dtype=np.int8)
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise AssertionError("Manifest class counts mismatch")
    if set(manifest.source_split.astype(str)) != {"B-PRIMARY-development"}:
        raise AssertionError("Manifest includes a non-development source split")
    sig = dataset_signature(manifest)
    if sig != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError(f"Dataset signature mismatch: {sig}")

    rich = np.load(rich_path, mmap_mode="r")
    fused = np.load(fusion_path, mmap_mode="r")
    if rich.shape != (EXPECTED_ROWS, EXPECTED_RICH_DIM):
        raise AssertionError(f"RichRep shape mismatch: {rich.shape}")
    if fused.shape != (EXPECTED_ROWS, EXPECTED_FUSION_DIM):
        raise AssertionError(f"Fusion shape mismatch: {fused.shape}")
    if int(np.isnan(rich).sum()) != EXPECTED_RAW_NAN or int(np.isinf(rich).sum()) != 0:
        raise AssertionError("RichRep raw missingness/infinity contract changed")
    if int(np.isnan(fused).sum()) != EXPECTED_RAW_NAN or int(np.isinf(fused).sum()) != 0:
        raise AssertionError("Fusion raw missingness/infinity contract changed")
    if sha256_file(baseline_code) != EXPECTED_BASELINE_SHA256:
        raise AssertionError("BioCore authority SHA256 mismatch")

    if md.version("tabpfn") != EXPECTED_TABPFN_DIST:
        raise AssertionError(f"tabpfn distribution must be {EXPECTED_TABPFN_DIST}, found {md.version('tabpfn')}")

    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    if not hasattr(TabPFNClassifier, "create_default_for_version"):
        raise AssertionError("TabPFNClassifier.create_default_for_version missing")
    if not hasattr(ModelVersion, "V2_6") or ModelVersion.V2_6.value != EXPECTED_MODEL_VERSION:
        raise AssertionError("ModelVersion.V2_6 unavailable or unexpected")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stage 4B3C")
    gpu = torch.cuda.get_device_properties(0)

    # Synthetic-only smoke. This may trigger one-time Prior Labs license acceptance
    # and checkpoint download. It does NOT touch the protected test or produce a
    # B-PRIMARY scientific result.
    rng = np.random.default_rng(440301)
    Xs = rng.normal(size=(192, 32)).astype(np.float32)
    ys = np.array([0] * 128 + [1] * 64, dtype=np.int8)
    perm = rng.permutation(len(ys))
    Xs, ys = Xs[perm], ys[perm]
    Xtr, Xva = Xs[:160], Xs[160:]
    ytr = ys[:160]

    print("=" * 100)
    print("STAGE 4B3C TABPFN-2.6 SYNTHETIC GPU SMOKE")
    print("=" * 100)
    print(f"tabpfn package : {EXPECTED_TABPFN_DIST}")
    print(f"model version  : {EXPECTED_MODEL_VERSION} (explicit)")
    print(f"GPU            : {gpu.name}")
    print("NOTE: first local use may open a browser / request one-time Prior Labs license acceptance.")
    print("No B-PRIMARY performance result is generated by this smoke.", flush=True)

    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_6,
        device="cuda",
        n_estimators=2,
        random_state=440301,
        fit_mode="low_memory",
        memory_saving_mode=True,
        inference_precision="auto",
        ignore_pretraining_limits=False,
        balance_probabilities=False,
        average_before_softmax=False,
        n_preprocessing_jobs=1,
    )
    clf.fit(Xtr, ytr)
    p1 = np.asarray(clf.predict_proba(Xva)[:, 1], dtype=float)
    if p1.shape != (32,) or not np.isfinite(p1).all() or np.any((p1 < 0) | (p1 > 1)):
        raise AssertionError("Synthetic TabPFN smoke produced invalid probabilities")

    model_path = Path(str(clf.model_path)).expanduser()
    # Some versions expose a cache path before/after fit. Resolve relative paths conservatively.
    if not model_path.is_absolute():
        model_path = (Path.cwd() / model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"TabPFN v2.6 checkpoint was not found after smoke: {model_path}")
    model_sha = sha256_file(model_path)

    del clf
    gc.collect()
    torch.cuda.empty_cache()

    software = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "tabpfn_distribution": md.version("tabpfn"),
        "scikit_learn": md.version("scikit-learn"),
        "transformers": md.version("transformers"),
    }

    artifact_hashes = {
        str(manifest_path.relative_to(root)): sha256_file(manifest_path),
        str(rich_path.relative_to(root)): sha256_file(rich_path),
        str(rich_names_path.relative_to(root)): sha256_file(rich_names_path),
        str(fusion_path.relative_to(root)): sha256_file(fusion_path),
        str(fusion_names_path.relative_to(root)): sha256_file(fusion_names_path),
        str(survivor_lock.relative_to(root)): sha256_file(survivor_lock),
        str(fusion_report.relative_to(root)): sha256_file(fusion_report),
        str(esm_report.relative_to(root)): sha256_file(esm_report),
        str(rich_report.relative_to(root)): sha256_file(rich_report),
        str(baseline_code.relative_to(root)): sha256_file(baseline_code),
        str(code_self.relative_to(root)): sha256_file(code_self),
        str(runner.relative_to(root)): sha256_file(runner),
        str(packer.relative_to(root)): sha256_file(packer),
    }

    lock = {
        "stage": "4B3C",
        "version": "1.0",
        "status": "LOCKED_BEFORE_B_PRIMARY_TABPFN_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "track": "B-PRIMARY",
            "role": "development only",
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "dataset_signature_sha256": sig,
            "protected_test_status": "SEALED_AND_FORBIDDEN",
        },
        "software": software,
        "tabpfn": {
            "package_version": EXPECTED_TABPFN_DIST,
            "model_version": EXPECTED_MODEL_VERSION,
            "selection": "TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)",
            "historical_b3bpfn_version_status": "UNRESOLVED",
            "interpretation": "chronology-aligned controlled reconstruction; NOT exact historical software reproduction",
            "checkpoint_path": str(model_path),
            "checkpoint_sha256": model_sha,
            "scientific_n_estimators": 8,
            "scientific_device": "cuda",
            "scientific_fit_mode": "low_memory",
            "scientific_memory_saving_mode": True,
            "scientific_inference_precision": "auto",
            "balance_probabilities": False,
            "average_before_softmax": False,
            "ignore_pretraining_limits": False,
            "test_prediction_batching": "FORBIDDEN: do not chunk validation rows because that can change the TabPFN context",
        },
        "cv": {
            "screening_seeds": [101, 202, 303],
            "outer_folds": 5,
            "inner_folds": 3,
            "outer_split": "StratifiedKFold(shuffle=True, random_state=seed)",
            "inner_split": "StratifiedKFold(shuffle=True, random_state=seed + outer_fold*10000 + 17)",
            "threshold_grid": "0.05..0.95 inclusive step 0.005; maximize inner-OOF MCC; tie closest to 0.5 then lower threshold",
        },
        "preprocessing": {
            "missing": "constant zero; no missingness indicators; no row deletion",
            "variance_filter": "fit on current training partition only",
            "scaling": "StandardScaler fit on current training partition only",
            "mutual_information": "mutual_info_classif fit on current training partition only",
            "richrep": "MI top-500 after train-only impute/variance/scale",
            "biohybrid": "13 BioCore always retained; BioCore StandardScaler train-only + RichRep MI top-500 train-only",
            "fusion": "raw 2121 -> train-only impute/variance/scale/MI -> top-500 or top-700",
            "sampling": "classifier-only; feature selection is fit before optional 1:5 undersampling",
        },
        "branches": BRANCHES,
        "sampling": {
            "full": "all rows in applicable training partition; no class weights",
            "undersample_1_to_5": "all positives + exactly min(5*N_pos, N_neg) negatives, one deterministic draw per split",
        },
        "promotion": "3-seed screen first; only genuine survivor(s) may expand to 5 seeds after result audit",
        "closed": [
            "protected test",
            "new XGBoost search",
            "GNN/structure",
            "Mamba",
            "GAN/diffusion augmentation",
            "TabPFN hyperparameter search beyond the locked model/default ensemble",
        ],
        "synthetic_smoke": {
            "status": "PASS",
            "rows_train": 160,
            "rows_validation": 32,
            "features": 32,
            "n_estimators": 2,
            "prob_min": float(p1.min()),
            "prob_max": float(p1.max()),
            "protected_test_loaded": False,
            "b_primary_performance_generated": False,
        },
        "gpu": {
            "name": gpu.name,
            "total_vram_bytes": int(gpu.total_memory),
        },
        "artifact_sha256": artifact_hashes,
    }
    lock["execution_lock_sha256"] = canonical_hash(lock)

    lock_dir = root / "locks" / "stage4b3c_tabpfn_v1"
    audit_dir = root / "audits" / "stage4b3c_tabpfn_v1"
    lock_path = lock_dir / "STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json"
    smoke_path = audit_dir / "STAGE4B3C_TABPFN26_SYNTHETIC_SMOKE.json"
    atomic_json(lock_path, lock)
    atomic_json(smoke_path, {
        "status": "PASS",
        "stage": "4B3C-smoke",
        "time_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tabpfn_distribution": EXPECTED_TABPFN_DIST,
        "model_version": EXPECTED_MODEL_VERSION,
        "checkpoint_path": str(model_path),
        "checkpoint_sha256": model_sha,
        "probabilities": p1.tolist(),
        "protected_test_loaded": False,
        "b_primary_performance_generated": False,
    })
    (audit_dir / "SHA256SUMS_PREEXEC.txt").write_text(
        f"{sha256_file(lock_path)}  {lock_path.relative_to(root)}\n"
        f"{sha256_file(smoke_path)}  {smoke_path.relative_to(root)}\n"
        f"{model_sha}  {model_path}\n"
    )

    print("\n" + "=" * 100)
    print("STAGE 4B3C TABPFN-2.6 PRE-EXECUTION LOCK: PASS")
    print("=" * 100)
    print(f"Lock             : {lock_path}")
    print(f"Lock self-hash   : {lock['execution_lock_sha256']}")
    print(f"Checkpoint       : {model_path}")
    print(f"Checkpoint SHA   : {model_sha}")
    print(f"Scientific model : TabPFN v2.6 / n_estimators=8 / low_memory / memory_saving=True")
    print("Protected test   : SEALED / NOT LOADED")
    print("NEXT: run the Stage 4B3C pilot with code/29_stage4b3c_nested_tabpfn26_v1.py")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nSTAGE 4B3C TABPFN-2.6 PRE-EXECUTION LOCK: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
