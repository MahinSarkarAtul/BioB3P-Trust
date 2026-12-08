#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3C Nested TabPFN-2.6 Screen v1.0

Locked six-branch, leakage-safe development-only TabPFN screen.

Branches
--------
T1 RichRep top-500, full
T2 BioHybrid (13 BioCore + RichRep top-500), full
T3 Fusion-2121 top-700, 1:5
T4 Fusion-2121 top-700, full
T5 Fusion-2121 top-500, 1:5
T6 Fusion-2121 top-500, full

Core rules
----------
* B-PRIMARY DEVELOPMENT ONLY: 7,121 rows (341 positive + 6,780 negative).
* Protected 85+85 test is never loaded or parsed.
* TabPFN distribution 7.1.1; explicit ModelVersion.V2_6.
* Scientific TabPFN defaults are frozen in the Stage 4B3C execution lock.
* 3 screening seeds x 5 outer x 3 inner folds.
* Constant zero replacement, VarianceThreshold, StandardScaler and MI are
  fitted strictly on the applicable training partition.
* Optional 1:5 undersampling happens AFTER feature selection, classifier-only.
* One deterministic 1:5 draw per split.
* Threshold is selected from inner OOF predictions only.
* Outer-validation labels never drive preprocessing, feature selection,
  sampling, model configuration, or threshold.
* No validation-row batching: TabPFN context must remain intact.
* Atomic branch/fold checkpoints allow safe resume.

Recommended:
  # Pilot: one real outer fold across all six branches.
  python code/29_stage4b3c_nested_tabpfn26_v1.py --seeds 101 --outer-folds 1

  # Full screen; completed pilot checkpoints are reused.
  python code/29_stage4b3c_nested_tabpfn26_v1.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as md
import importlib.util
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_RICH = 841
EXPECTED_FUSED = 2121
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_TABPFN_DIST = "7.1.1"
EXPECTED_BASELINE_SHA256 = "1c3ad1aeef1ccca27480a177273b6fae9b96279cb24c20620683c9cf15484f8e"

SEEDS_DEFAULT = [101, 202, 303]
N_OUTER = 5
N_INNER = 3
THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)

BIOCORE_NAMES = [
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

BRANCHES = {
    "T1": {"id": "T1", "representation": "RichRep", "k": 500, "sampling": "full"},
    "T2": {"id": "T2", "representation": "BioHybrid", "k": 500, "sampling": "full"},
    "T3": {"id": "T3", "representation": "Fusion2121", "k": 700, "sampling": "undersample_1_to_5"},
    "T4": {"id": "T4", "representation": "Fusion2121", "k": 700, "sampling": "full"},
    "T5": {"id": "T5", "representation": "Fusion2121", "k": 500, "sampling": "undersample_1_to_5"},
    "T6": {"id": "T6", "representation": "Fusion2121", "k": 500, "sampling": "full"},
}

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

def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)

def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")

def hms(sec: float) -> str:
    if not np.isfinite(sec) or sec < 0:
        return "--:--:--"
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def stable_seed(*parts: int) -> int:
    text = "|".join(str(int(x)) for x in parts)
    v = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    return int(v % 2_000_000_000 + 1)

def index_hash(idx: np.ndarray) -> str:
    a = np.asarray(idx, dtype=np.int64)
    return hashlib.sha256(a.tobytes()).hexdigest()

def dataset_signature(df: pd.DataFrame) -> str:
    lines = [
        f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}"
        for r in df.itertuples(index=False)
    ]
    return sha256_text("\n".join(lines) + "\n")

def choose_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best = None
    for t in THRESHOLD_GRID:
        pred = (prob >= t).astype(np.int8)
        mcc = float(matthews_corrcoef(y_true, pred))
        key = (mcc, -abs(float(t) - 0.5), -float(t))
        if best is None or key > best[0]:
            best = (key, float(t))
    return float(best[1])

def metric_dict(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(np.int8)
    return metric_dict_from_labels(y_true, prob, pred) | {"threshold": float(threshold)}

def metric_dict_from_labels(y_true: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }

def import_biocore_module(path: Path):
    spec = importlib.util.spec_from_file_location("biob3p_locked_biocore_s4b3c", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import locked BioCore implementation")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def load_execution_lock(root: Path, runner_path: Path) -> dict:
    p = root / "locks" / "stage4b3c_tabpfn_v1" / "STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json"
    require(p, "Stage 4B3C execution lock")
    lock = json.loads(p.read_text())
    recorded = lock.get("execution_lock_sha256")
    tmp = dict(lock)
    tmp.pop("execution_lock_sha256", None)
    observed = canonical_hash(tmp)
    if recorded != observed:
        raise RuntimeError(f"Stage 4B3C execution-lock self-hash mismatch: {recorded} != {observed}")
    if lock.get("status") != "LOCKED_BEFORE_B_PRIMARY_TABPFN_RESULTS":
        raise RuntimeError("Stage 4B3C execution lock has wrong status")
    if lock["dataset"]["dataset_signature_sha256"] != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Stage 4B3C lock dataset signature mismatch")
    expected_runner = lock["artifact_sha256"].get(str(runner_path.relative_to(root)))
    if expected_runner != sha256_file(runner_path):
        raise RuntimeError("Stage 4B3C runner changed after execution lock")
    if lock["tabpfn"]["package_version"] != EXPECTED_TABPFN_DIST or lock["tabpfn"]["model_version"] != "v2.6":
        raise RuntimeError("Locked TabPFN software/model is not 7.1.1 / v2.6")
    return lock

def load_data(root: Path, lock: dict):
    manifest_path = root / "cache" / "stage4b1_richrep_v1_1" / "B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    rich_path = root / "cache" / "stage4b1_richrep_v1_1" / "RICHREP_841_RAW_FLOAT64.npy"
    rich_names_path = root / "cache" / "stage4b1_richrep_v1_1" / "RICHREP_841_FEATURE_NAMES.json"
    fused_path = root / "cache" / "stage4b3b_fusion2121_v1" / "FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy"
    fused_names_path = root / "cache" / "stage4b3b_fusion2121_v1" / "FUSED_2121_FEATURE_NAMES.json"
    baseline_code = root / "code" / "05_stage0_1_physchem_baselines.py"

    for p, label in [
        (manifest_path, "manifest"), (rich_path, "RichRep"), (rich_names_path, "RichRep names"),
        (fused_path, "Fused-2121"), (fused_names_path, "Fused names"), (baseline_code, "BioCore code"),
    ]:
        require(p, label)

    # Re-bind large matrices and critical source to the pre-execution lock.
    for p in [manifest_path, rich_path, rich_names_path, fused_path, fused_names_path, baseline_code]:
        rel = str(p.relative_to(root))
        expected = lock["artifact_sha256"].get(rel)
        if expected is None:
            raise RuntimeError(f"No Stage 4B3C lock hash for {rel}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Artifact changed after Stage 4B3C lock: {rel}")

    manifest = pd.read_csv(manifest_path)
    if len(manifest) != EXPECTED_ROWS or dataset_signature(manifest) != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Development manifest/dataset signature mismatch")
    if set(manifest.source_split.astype(str)) != {"B-PRIMARY-development"}:
        raise RuntimeError("Non-development rows detected")
    y = manifest.label.to_numpy(dtype=np.int8)
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise RuntimeError("Class counts mismatch")

    rich = np.load(rich_path, mmap_mode="r")
    fused = np.load(fused_path, mmap_mode="r")
    if rich.shape != (EXPECTED_ROWS, EXPECTED_RICH) or fused.shape != (EXPECTED_ROWS, EXPECTED_FUSED):
        raise RuntimeError("Raw matrix shape mismatch")
    if int(np.isinf(rich).sum()) or int(np.isinf(fused).sum()):
        raise RuntimeError("Raw matrix contains infinity")
    if int(np.isnan(rich).sum()) != 72 or int(np.isnan(fused).sum()) != 72:
        raise RuntimeError("Raw NaN audit count changed")

    rich_names_obj = json.loads(rich_names_path.read_text())
    rich_names = rich_names_obj["feature_names"] if isinstance(rich_names_obj, dict) else rich_names_obj
    fused_names_obj = json.loads(fused_names_path.read_text())
    fused_names = fused_names_obj["feature_names"] if isinstance(fused_names_obj, dict) else fused_names_obj
    if len(rich_names) != EXPECTED_RICH or len(fused_names) != EXPECTED_FUSED:
        raise RuntimeError("Feature-name dimension mismatch")

    if sha256_file(baseline_code) != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("BioCore source SHA mismatch")
    bio_mod = import_biocore_module(baseline_code)
    if list(bio_mod.FEATURE_GROUPS["physchem_full"]) != BIOCORE_NAMES:
        raise RuntimeError("BioCore feature-list authority mismatch")
    X_bio = np.asarray(
        [[bio_mod.compute_features(seq)[name] for name in BIOCORE_NAMES] for seq in manifest.canonical_sequence],
        dtype=np.float64,
    )
    if X_bio.shape != (EXPECTED_ROWS, 13) or not np.isfinite(X_bio).all():
        raise RuntimeError("BioCore matrix is invalid")

    return manifest, y, rich, fused, np.asarray(X_bio), list(map(str, rich_names)), list(map(str, fused_names))

def fit_ranked_view(Xtr_raw, ytr, Xva_raw, names: Sequence[str], max_k: int, mi_seed: int):
    imp = SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)
    Xtr = imp.fit_transform(Xtr_raw)
    Xva = imp.transform(Xva_raw)
    if not np.isfinite(Xtr).all() or not np.isfinite(Xva).all():
        raise RuntimeError("Non-finite values remain after NaN->0")

    var = VarianceThreshold(threshold=0.0)
    Xtr = var.fit_transform(Xtr)
    Xva = var.transform(Xva)
    kept = np.flatnonzero(var.get_support())
    if Xtr.shape[1] < max_k:
        raise RuntimeError(f"Variance filter left {Xtr.shape[1]} features < required K={max_k}")

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xva = scaler.transform(Xva)

    mi = mutual_info_classif(Xtr, ytr, random_state=int(mi_seed))
    if not np.isfinite(mi).all():
        raise RuntimeError("mutual_info_classif produced non-finite scores")
    order_local = np.lexsort((kept, -mi))
    top_local = order_local[:max_k]
    top_original = kept[top_local]
    return {
        "train": np.asarray(Xtr[:, top_local], dtype=np.float32),
        "val": np.asarray(Xva[:, top_local], dtype=np.float32),
        "top_original": top_original.astype(int),
        "top_names": [str(names[i]) for i in top_original],
        "variance_kept": int(len(kept)),
    }

def fit_bio_view(Xtr_raw: np.ndarray, Xva_raw: np.ndarray):
    scaler = StandardScaler()
    return (
        np.asarray(scaler.fit_transform(Xtr_raw), dtype=np.float32),
        np.asarray(scaler.transform(Xva_raw), dtype=np.float32),
    )

def undersample_indices(ytr: np.ndarray, seed: int) -> np.ndarray:
    pos = np.flatnonzero(ytr == 1)
    neg = np.flatnonzero(ytr == 0)
    nneg = min(len(neg), 5 * len(pos))
    rng = np.random.default_rng(int(seed))
    chosen_neg = np.sort(rng.choice(neg, size=nneg, replace=False))
    idx = np.concatenate([pos, chosen_neg])
    rng.shuffle(idx)
    return idx.astype(int)

def make_tabpfn(lock: dict, seed: int):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    checkpoint = Path(lock["tabpfn"]["checkpoint_path"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Locked TabPFN checkpoint missing: {checkpoint}")
    if sha256_file(checkpoint) != lock["tabpfn"]["checkpoint_sha256"]:
        raise RuntimeError("TabPFN checkpoint SHA changed")
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_6,
        model_path=checkpoint,
        device="cuda",
        n_estimators=int(lock["tabpfn"]["scientific_n_estimators"]),
        random_state=int(seed),
        fit_mode=lock["tabpfn"]["scientific_fit_mode"],
        memory_saving_mode=bool(lock["tabpfn"]["scientific_memory_saving_mode"]),
        inference_precision=lock["tabpfn"]["scientific_inference_precision"],
        ignore_pretraining_limits=bool(lock["tabpfn"]["ignore_pretraining_limits"]),
        balance_probabilities=bool(lock["tabpfn"]["balance_probabilities"]),
        average_before_softmax=bool(lock["tabpfn"]["average_before_softmax"]),
        n_preprocessing_jobs=1,
    )

def fit_predict(lock: dict, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, model_seed: int) -> np.ndarray:
    model = make_tabpfn(lock, model_seed)
    try:
        model.fit(Xtr, ytr)
        # IMPORTANT: one intact validation matrix. Do not split/chunk Xva.
        prob = np.asarray(model.predict_proba(Xva)[:, 1], dtype=float)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if prob.shape != (len(Xva),) or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise RuntimeError("TabPFN produced invalid probabilities")
    return prob

def branch_matrices(branch: dict, view: dict, ytr: np.ndarray, sampling_seed: int):
    k = int(branch["k"])
    if branch["representation"] == "RichRep":
        Xtr, Xva = view["rich"]["train"][:, :k], view["rich"]["val"][:, :k]
    elif branch["representation"] == "BioHybrid":
        Xtr = np.hstack([view["bio_train"], view["rich"]["train"][:, :k]])
        Xva = np.hstack([view["bio_val"], view["rich"]["val"][:, :k]])
    elif branch["representation"] == "Fusion2121":
        Xtr, Xva = view["fused"]["train"][:, :k], view["fused"]["val"][:, :k]
    else:
        raise ValueError(branch["representation"])

    if branch["sampling"] == "undersample_1_to_5":
        idx = undersample_indices(ytr, sampling_seed)
        return Xtr[idx], ytr[idx], Xva, idx
    return Xtr, ytr, Xva, np.arange(len(ytr), dtype=int)

def build_inner_views(outer_tr, seed, fold, rich, fused, bio, y, rich_names, fused_names):
    y_outer = y[outer_tr]
    inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed + fold * 10000 + 17)
    views = []
    print("  PREPROCESS: fitting training-only RichRep/Fusion MI views for 3 inner folds...", flush=True)
    for inner_fold, (tr_local, va_local) in enumerate(inner.split(np.zeros(len(y_outer)), y_outer), start=1):
        tr_global = outer_tr[tr_local]
        va_global = outer_tr[va_local]
        rich_view = fit_ranked_view(
            rich[tr_global], y[tr_global], rich[va_global], rich_names, 500,
            stable_seed(seed, fold, inner_fold, 4101),
        )
        fused_view = fit_ranked_view(
            fused[tr_global], y[tr_global], fused[va_global], fused_names, 700,
            stable_seed(seed, fold, inner_fold, 4201),
        )
        bio_tr, bio_va = fit_bio_view(bio[tr_global], bio[va_global])
        views.append({
            "inner_fold": inner_fold,
            "tr_local": tr_local.astype(int),
            "va_local": va_local.astype(int),
            "y_train": y[tr_global],
            "y_val": y[va_global],
            "rich": rich_view,
            "fused": fused_view,
            "bio_train": bio_tr,
            "bio_val": bio_va,
        })
        print(
            f"    inner {inner_fold}/{N_INNER}: train={len(tr_global)} val={len(va_global)} "
            f"| Rich kept={rich_view['variance_kept']} | Fusion kept={fused_view['variance_kept']}",
            flush=True,
        )
    return views

def build_outer_view(outer_tr, outer_va, seed, fold, rich, fused, bio, y, rich_names, fused_names):
    rich_view = fit_ranked_view(
        rich[outer_tr], y[outer_tr], rich[outer_va], rich_names, 500,
        stable_seed(seed, fold, 5101),
    )
    fused_view = fit_ranked_view(
        fused[outer_tr], y[outer_tr], fused[outer_va], fused_names, 700,
        stable_seed(seed, fold, 5201),
    )
    bio_tr, bio_va = fit_bio_view(bio[outer_tr], bio[outer_va])
    return {
        "rich": rich_view,
        "fused": fused_view,
        "bio_train": bio_tr,
        "bio_val": bio_va,
    }

def branch_dir(result_root: Path, seed: int, fold: int) -> Path:
    return result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}"

def final_paths(result_root: Path, seed: int, fold: int, branch: str):
    d = branch_dir(result_root, seed, fold)
    return d / f"{branch}.json", d / f"{branch}.npz"

def state_paths(result_root: Path, seed: int, fold: int, branch: str):
    d = branch_dir(result_root, seed, fold)
    return d / f"{branch}_STATE.json", d / f"{branch}_STATE.npz"

def valid_final(path_json: Path, lock_sha: str, outer_tr_hash: str, outer_va_hash: str, branch: dict):
    if not path_json.is_file():
        return None
    try:
        obj = json.loads(path_json.read_text())
        if obj.get("status") != "PASS":
            return None
        if obj.get("execution_lock_sha256") != lock_sha:
            return None
        if obj.get("outer_train_hash") != outer_tr_hash or obj.get("outer_val_hash") != outer_va_hash:
            return None
        if obj.get("branch") != branch:
            return None
        return obj
    except Exception:
        return None

def load_or_init_state(result_root, seed, fold, branch, lock_sha, outer_tr_hash, y_outer):
    js, npz = state_paths(result_root, seed, fold, branch["id"])
    oof = np.full(len(y_outer), np.nan, dtype=float)
    done = np.zeros(N_INNER, dtype=np.int8)
    meta = []
    if js.is_file() and npz.is_file():
        try:
            obj = json.loads(js.read_text())
            if (
                obj.get("execution_lock_sha256") == lock_sha
                and obj.get("outer_train_hash") == outer_tr_hash
                and obj.get("branch") == branch
            ):
                arr = np.load(npz)
                oof2 = np.asarray(arr["inner_oof"], dtype=float)
                done2 = np.asarray(arr["inner_done"], dtype=np.int8)
                if oof2.shape == oof.shape and done2.shape == done.shape:
                    oof, done = oof2, done2
                    meta = list(obj.get("inner_meta", []))
        except Exception:
            pass
    return js, npz, oof, done, meta

def save_state(js, npz, lock_sha, outer_tr_hash, branch, oof, done, meta):
    atomic_npz(npz, inner_oof=oof, inner_done=done)
    atomic_json(js, {
        "status": "IN_PROGRESS",
        "execution_lock_sha256": lock_sha,
        "outer_train_hash": outer_tr_hash,
        "branch": branch,
        "inner_meta": meta,
    })

def evaluate_branch(
    branch, views, outer_view, outer_tr, outer_va, y, seed, fold, lock,
    result_root, task_index, task_total, started_all
):
    lock_sha = lock["execution_lock_sha256"]
    tr_hash, va_hash = index_hash(outer_tr), index_hash(outer_va)
    final_json, final_npz = final_paths(result_root, seed, fold, branch["id"])
    if valid_final(final_json, lock_sha, tr_hash, va_hash, branch):
        print(f"[{task_index:03d}/{task_total:03d}] REUSE seed={seed} fold={fold} branch={branch['id']}", flush=True)
        return

    y_outer = y[outer_tr]
    state_json, state_npz, oof, done, inner_meta = load_or_init_state(
        result_root, seed, fold, branch, lock_sha, tr_hash, y_outer
    )

    t_branch = time.time()
    print(
        f"[{task_index:03d}/{task_total:03d}] START seed={seed} fold={fold} branch={branch['id']} "
        f"{branch['representation']} K={branch['k']} sampling={branch['sampling']}",
        flush=True,
    )

    for i, view in enumerate(views, start=1):
        if done[i-1] == 1:
            print(f"    inner {i}/{N_INNER}: REUSE", flush=True)
            continue
        sampling_seed = stable_seed(seed, fold, i, 6101)
        Xtr, ytr, Xva, sample_idx = branch_matrices(branch, view, view["y_train"], sampling_seed)
        model_seed = stable_seed(seed, fold, i, 7101)  # same model randomness across branches in same split
        print(
            f"    inner {i}/{N_INNER}: fit train={len(ytr)} val={len(Xva)} features={Xtr.shape[1]} "
            f"| elapsed-all={hms(time.time()-started_all)}",
            flush=True,
        )
        p = fit_predict(lock, Xtr, ytr, Xva, model_seed)
        oof[view["va_local"]] = p
        done[i-1] = 1
        inner_meta = [m for m in inner_meta if int(m.get("inner_fold", -1)) != i]
        inner_meta.append({
            "inner_fold": i,
            "train_rows_before_sampling": int(len(view["y_train"])),
            "train_rows_model": int(len(ytr)),
            "validation_rows": int(len(Xva)),
            "features_model": int(Xtr.shape[1]),
            "sampling_seed": int(sampling_seed),
            "sample_indices_sha256": index_hash(sample_idx),
            "model_seed": int(model_seed),
        })
        inner_meta.sort(key=lambda x: x["inner_fold"])
        save_state(state_json, state_npz, lock_sha, tr_hash, branch, oof, done, inner_meta)

    if np.isnan(oof).any() or np.isinf(oof).any():
        raise RuntimeError(f"{branch['id']} inner OOF incomplete/non-finite")
    threshold = choose_threshold(y_outer, oof)
    inner_metrics = metric_dict(y_outer, oof, threshold)

    # Outer-training-only preprocessing was fit once for the outer fold and is reused.
    sampling_seed = stable_seed(seed, fold, 8101)
    Xtr, ytr, Xva, sample_idx = branch_matrices(branch, outer_view, y[outer_tr], sampling_seed)
    model_seed = stable_seed(seed, fold, 9101)
    print(
        f"    OUTER: train={len(ytr)} val={len(Xva)} features={Xtr.shape[1]} "
        f"threshold={threshold:.3f}",
        flush=True,
    )
    p_outer = fit_predict(lock, Xtr, ytr, Xva, model_seed)
    outer_metrics = metric_dict(y[outer_va], p_outer, threshold)
    pred_outer = (p_outer >= threshold).astype(np.int8)

    if branch["representation"] == "RichRep":
        selected = outer_view["rich"]["top_original"][:branch["k"]]
        selected_names = outer_view["rich"]["top_names"][:branch["k"]]
    elif branch["representation"] == "BioHybrid":
        selected = outer_view["rich"]["top_original"][:branch["k"]]
        selected_names = ["BioCore::" + x for x in BIOCORE_NAMES] + [
            "RichRep::" + x for x in outer_view["rich"]["top_names"][:branch["k"]]
        ]
    else:
        selected = outer_view["fused"]["top_original"][:branch["k"]]
        selected_names = outer_view["fused"]["top_names"][:branch["k"]]

    atomic_npz(
        final_npz,
        outer_val_indices=np.asarray(outer_va, dtype=np.int64),
        outer_probabilities=p_outer.astype(np.float64),
        outer_pred_labels=pred_outer.astype(np.int8),
        selected_source_indices=np.asarray(selected, dtype=np.int64),
        classifier_sample_local_indices=np.asarray(sample_idx, dtype=np.int64),
    )
    obj = {
        "status": "PASS",
        "stage": "4B3C",
        "version": "1.0",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "execution_lock_sha256": lock_sha,
        "seed": int(seed),
        "outer_fold": int(fold),
        "outer_train_hash": tr_hash,
        "outer_val_hash": va_hash,
        "branch": branch,
        "inner_threshold": float(threshold),
        "inner_metrics": inner_metrics,
        "outer_metrics": outer_metrics,
        "outer_train_rows_before_sampling": int(len(outer_tr)),
        "outer_train_rows_model": int(len(ytr)),
        "outer_validation_rows": int(len(outer_va)),
        "feature_count_model": int(Xtr.shape[1]),
        "classifier_sampling_seed": int(sampling_seed),
        "classifier_sample_indices_sha256": index_hash(sample_idx),
        "model_seed": int(model_seed),
        "selected_source_indices": np.asarray(selected, dtype=int).tolist(),
        "selected_feature_names": selected_names,
        "inner_meta": inner_meta,
        "elapsed_seconds": round(time.time() - t_branch, 3),
        "protected_test_loaded": False,
    }
    atomic_json(final_json, obj)
    print(
        f"[{task_index:03d}/{task_total:03d}] PASS seed={seed} fold={fold} branch={branch['id']} "
        f"MCC={outer_metrics['mcc']:.4f} AUPRC={outer_metrics['auprc']:.4f} AUROC={outer_metrics['auroc']:.4f} "
        f"| branch-time={hms(obj['elapsed_seconds'])}",
        flush=True,
    )

def aggregate(root: Path, result_root: Path, audit_root: Path, lock: dict, manifest: pd.DataFrame, y: np.ndarray, seeds_requested):
    rows = []
    oof_rows = []
    feature_counter = Counter()
    feature_meta = {}

    for seed in seeds_requested:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        split_list = list(outer.split(np.zeros(len(y)), y))
        for fold, (tr, va) in enumerate(split_list, start=1):
            tr_hash, va_hash = index_hash(tr), index_hash(va)
            for bid, branch in BRANCHES.items():
                js, npz = final_paths(result_root, seed, fold, bid)
                obj = valid_final(js, lock["execution_lock_sha256"], tr_hash, va_hash, branch)
                if obj is None or not npz.is_file():
                    continue
                arr = np.load(npz)
                prob = np.asarray(arr["outer_probabilities"], dtype=float)
                pred = np.asarray(arr["outer_pred_labels"], dtype=np.int8)
                idx = np.asarray(arr["outer_val_indices"], dtype=int)
                if not np.array_equal(idx, va):
                    raise RuntimeError(f"OOF index mismatch for seed={seed} fold={fold} branch={bid}")
                m = obj["outer_metrics"]
                rows.append({
                    "branch": bid,
                    "representation": branch["representation"],
                    "k": branch["k"],
                    "sampling": branch["sampling"],
                    "seed": seed,
                    "outer_fold": fold,
                    **{k: m[k] for k in [
                        "mcc","auprc","auroc","balanced_accuracy","sensitivity","specificity","precision","f1",
                        "threshold","tp","tn","fp","fn"
                    ]},
                    "outer_train_rows_model": obj["outer_train_rows_model"],
                    "feature_count_model": obj["feature_count_model"],
                    "elapsed_seconds": obj["elapsed_seconds"],
                })
                for j, gidx in enumerate(idx):
                    oof_rows.append({
                        "branch": bid,
                        "seed": seed,
                        "outer_fold": fold,
                        "row_index": int(gidx),
                        "row_id": str(manifest.iloc[gidx].row_id),
                        "label": int(y[gidx]),
                        "probability": float(prob[j]),
                        "pred_label": int(pred[j]),
                        "threshold": float(obj["inner_threshold"]),
                    })
                # Count outer selected features (BioCore retained separately).
                if branch["representation"] == "BioHybrid":
                    for name in BIOCORE_NAMES:
                        key = (bid, f"BioCore::{name}")
                        feature_counter[key] += 1
                        feature_meta[key] = (-1, f"BioCore::{name}")
                    for src_idx, name in zip(obj["selected_source_indices"], obj["selected_feature_names"][13:]):
                        key = (bid, name)
                        feature_counter[key] += 1
                        feature_meta[key] = (int(src_idx), name)
                else:
                    for src_idx, name in zip(obj["selected_source_indices"], obj["selected_feature_names"]):
                        key = (bid, name)
                        feature_counter[key] += 1
                        feature_meta[key] = (int(src_idx), name)

    metrics = pd.DataFrame(rows)
    oof = pd.DataFrame(oof_rows)
    result_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)

    metrics_path = result_root / "STAGE4B3C_OUTER_METRICS.csv"
    oof_path = result_root / "STAGE4B3C_OOF_PREDICTIONS.csv"
    metrics.to_csv(metrics_path, index=False)
    oof.to_csv(oof_path, index=False)

    # Summary across available outer fold evaluations.
    summary_rows = []
    for bid, g in metrics.groupby("branch", sort=True):
        row = {
            "branch": bid,
            "representation": g.representation.iloc[0],
            "k": int(g.k.iloc[0]),
            "sampling": g.sampling.iloc[0],
            "outer_fold_evaluations": len(g),
        }
        for col in ["mcc","auprc","auroc","balanced_accuracy","sensitivity","specificity","precision","f1"]:
            row[f"{col}_mean"] = float(g[col].mean())
            row[f"{col}_sd"] = float(g[col].std(ddof=1)) if len(g) > 1 else float("nan")
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("branch")
    summary_path = result_root / "TABLE_STAGE4B3C_NESTED_SUMMARY.csv"
    summary.to_csv(summary_path, index=False)

    pooled_rows = []
    for (bid, seed), g in oof.groupby(["branch","seed"], sort=True):
        if g.row_index.duplicated().any():
            raise RuntimeError(f"Duplicate pooled OOF row for {bid}/seed{seed}")
        # Threshold-dependent pooled metrics use the fold-specific predicted labels already frozen.
        mdict = metric_dict_from_labels(
            g.label.to_numpy(np.int8),
            g.probability.to_numpy(float),
            g.pred_label.to_numpy(np.int8),
        )
        pooled_rows.append({
            "branch": bid,
            "seed": int(seed),
            "oof_rows": len(g),
            **mdict,
        })
    pooled = pd.DataFrame(pooled_rows).sort_values(["branch","seed"])
    pooled_path = result_root / "STAGE4B3C_POOLED_OOF_METRICS_BY_SEED.csv"
    pooled.to_csv(pooled_path, index=False)

    freq_rows = []
    denom = metrics.groupby("branch").size().to_dict()
    for (bid, name), count in feature_counter.items():
        src_idx, _ = feature_meta[(bid, name)]
        freq_rows.append({
            "branch": bid,
            "source_feature_index": int(src_idx),
            "feature_name": name,
            "outer_folds_selected": int(count),
            "outer_fold_evaluations_available": int(denom.get(bid, 0)),
            "selection_fraction": float(count / denom[bid]) if denom.get(bid, 0) else float("nan"),
        })
    freq = pd.DataFrame(freq_rows)
    if not freq.empty:
        freq = freq.sort_values(["branch","outer_folds_selected","feature_name"], ascending=[True,False,True])
    freq_path = result_root / "TABLE_STAGE4B3C_OUTER_FEATURE_FREQUENCY.csv"
    freq.to_csv(freq_path, index=False)

    complete_expected = len(seeds_requested) * N_OUTER * len(BRANCHES)
    integrity = {
        "stage": "4B3C",
        "version": "1.0",
        "status": "PASS" if len(metrics) == complete_expected else "PARTIAL_PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
        "requested_seeds": seeds_requested,
        "expected_outer_branch_records": complete_expected,
        "observed_outer_branch_records": int(len(metrics)),
        "oof_prediction_records": int(len(oof)),
        "tabpfn_distribution": md.version("tabpfn"),
        "tabpfn_model_version": "v2.6",
        "protected_test_loaded": False,
        "artifacts": {
            "outer_metrics": str(metrics_path.relative_to(root)),
            "oof_predictions": str(oof_path.relative_to(root)),
            "nested_summary": str(summary_path.relative_to(root)),
            "pooled_oof_by_seed": str(pooled_path.relative_to(root)),
            "feature_frequency": str(freq_path.relative_to(root)),
        },
    }
    integrity_path = audit_root / "STAGE4B3C_INTEGRITY_REPORT.json"
    atomic_json(integrity_path, integrity)

    sha_path = audit_root / "SHA256SUMS.txt"
    with sha_path.open("w") as f:
        for p in [metrics_path, oof_path, summary_path, pooled_path, freq_path, integrity_path]:
            f.write(f"{sha256_file(p)}  {p.relative_to(root)}\n")

    summary_json = {
        "status": integrity["status"],
        "stage": "4B3C",
        "requested_seeds": seeds_requested,
        "protected_test_loaded": False,
        "branch_summary": summary.to_dict(orient="records"),
    }
    atomic_json(result_root / "STAGE4B3C_SUMMARY.json", summary_json)
    return integrity, summary, pooled

def parse_int_list(text: str) -> List[int]:
    vals = []
    for x in text.split(","):
        x = x.strip()
        if x:
            vals.append(int(x))
    return vals

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--seeds", type=str, default="101,202,303")
    ap.add_argument("--outer-folds", type=str, default="1,2,3,4,5")
    ap.add_argument("--branches", type=str, default="T1,T2,T3,T4,T5,T6")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    runner = Path(__file__).resolve()
    result_root = root / "results" / "stage4b3c_tabpfn26_v1"
    audit_root = root / "audits" / "stage4b3c_tabpfn26_v1"

    seeds = parse_int_list(args.seeds)
    folds_requested = parse_int_list(args.outer_folds)
    branch_ids = [x.strip() for x in args.branches.split(",") if x.strip()]
    if not seeds or not set(seeds).issubset({101,202,303}):
        raise ValueError("Screening seeds must be a non-empty subset of {101,202,303}")
    if not folds_requested or not set(folds_requested).issubset({1,2,3,4,5}):
        raise ValueError("outer-folds must be a non-empty subset of {1,2,3,4,5}")
    if not branch_ids or not set(branch_ids).issubset(BRANCHES):
        raise ValueError("branches must be a non-empty subset of T1..T6")

    lock = load_execution_lock(root, runner)
    if md.version("tabpfn") != EXPECTED_TABPFN_DIST:
        raise RuntimeError("Installed tabpfn distribution changed after lock")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("=" * 112)
    print("STAGE 4B3C NESTED TABPFN-2.6 SCREEN")
    print("=" * 112)
    print(f"Root              : {root}")
    print(f"Seeds             : {seeds}")
    print(f"Outer folds       : {folds_requested}")
    print(f"Branches          : {branch_ids}")
    print(f"TabPFN            : distribution {EXPECTED_TABPFN_DIST}, explicit model v2.6")
    print(f"Scientific config : n_estimators=8, fit_mode=low_memory, memory_saving=True")
    print(f"Protected test    : NOT LOADED / no protected-test path is used by this script")

    manifest, y, rich, fused, bio, rich_names, fused_names = load_data(root, lock)
    print(f"Rows              : {len(y)} ({int((y==1).sum())} positive + {int((y==0).sum())} negative)")
    print(f"RichRep           : {rich.shape}, raw NaN={int(np.isnan(rich).sum())}")
    print(f"Fusion            : {fused.shape}, raw NaN={int(np.isnan(fused).sum())}")
    print(f"BioCore           : {bio.shape}")
    print("PREFLIGHT         : PASS")
    if args.preflight_only:
        return 0

    # Pre-calculate all requested outer splits.
    all_tasks = []
    split_cache = {}
    for seed in seeds:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        splits = list(outer.split(np.zeros(len(y)), y))
        split_cache[seed] = splits
        for fold in folds_requested:
            tr, va = splits[fold-1]
            for bid in branch_ids:
                all_tasks.append((seed, fold, bid, tr, va))

    # Pending task count for progress/ETA.
    pending = []
    for seed, fold, bid, tr, va in all_tasks:
        js, _ = final_paths(result_root, seed, fold, bid)
        if valid_final(js, lock["execution_lock_sha256"], index_hash(tr), index_hash(va), BRANCHES[bid]) is None:
            pending.append((seed, fold, bid))
    print(f"Tasks             : {len(all_tasks)} requested, {len(pending)} pending, {len(all_tasks)-len(pending)} reusable")
    if not pending:
        print("All requested tasks already complete; rebuilding aggregate tables.")
        integrity, summary, pooled = aggregate(root, result_root, audit_root, lock, manifest, y, seeds)
        print(summary.to_string(index=False))
        return 0

    started_all = time.time()
    completed_durations = []
    task_counter = 0

    # Process per outer fold so expensive preprocessing is shared across branches.
    for seed in seeds:
        splits = split_cache[seed]
        for fold in folds_requested:
            outer_tr, outer_va = splits[fold-1]
            fold_branch_pending = []
            for bid in branch_ids:
                js, _ = final_paths(result_root, seed, fold, bid)
                if valid_final(
                    js, lock["execution_lock_sha256"], index_hash(outer_tr), index_hash(outer_va), BRANCHES[bid]
                ) is None:
                    fold_branch_pending.append(bid)
            if not fold_branch_pending:
                for _ in branch_ids:
                    task_counter += 1
                continue

            print("\n" + "-" * 112)
            print(
                f"SEED {seed} | OUTER FOLD {fold}/{N_OUTER} | train={len(outer_tr)} val={len(outer_va)} "
                f"| pending branches={fold_branch_pending}"
            )
            print("-" * 112)
            t_pre = time.time()
            inner_views = build_inner_views(
                outer_tr, seed, fold, rich, fused, bio, y, rich_names, fused_names
            )
            outer_view = build_outer_view(
                outer_tr, outer_va, seed, fold, rich, fused, bio, y, rich_names, fused_names
            )
            print(f"  PREPROCESS complete in {hms(time.time()-t_pre)}", flush=True)

            for bid in branch_ids:
                task_counter += 1
                t0 = time.time()
                evaluate_branch(
                    BRANCHES[bid], inner_views, outer_view, outer_tr, outer_va, y, seed, fold, lock,
                    result_root, task_counter, len(all_tasks), started_all
                )
                dt = time.time() - t0
                # only use non-trivial newly completed tasks for ETA
                if dt > 1:
                    completed_durations.append(dt)
                remaining = max(0, len(pending) - len(completed_durations))
                eta = np.mean(completed_durations) * remaining if completed_durations else float("nan")
                print(
                    f"    GLOBAL elapsed={hms(time.time()-started_all)} "
                    f"| mean-task={hms(float(np.mean(completed_durations)) if completed_durations else float('nan'))} "
                    f"| rough ETA={hms(eta)}",
                    flush=True,
                )

            del inner_views, outer_view
            gc.collect()
            torch.cuda.empty_cache()

    integrity, summary, pooled = aggregate(root, result_root, audit_root, lock, manifest, y, seeds)
    print("\n" + "=" * 112)
    print(f"STAGE 4B3C NESTED TABPFN-2.6: {integrity['status']}")
    print("=" * 112)
    if not summary.empty:
        cols = [
            "branch","representation","k","sampling","outer_fold_evaluations",
            "mcc_mean","mcc_sd","auprc_mean","auprc_sd","auroc_mean","auroc_sd"
        ]
        print(summary[cols].to_string(index=False))
    print(f"\nResults   : {result_root}")
    print(f"Audits    : {audit_root}")
    print("Protected test: False")
    if integrity["status"] == "PASS":
        print("NEXT: package Stage 4B3C evidence and send it for result audit before any 5-seed expansion.")
    else:
        print("PARTIAL run: rerun the same/full command to resume remaining branch/fold tasks.")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user. Completed inner/outer checkpoints are durable; rerun the same command to resume.", file=sys.stderr)
        raise
    except Exception as exc:
        print("\nSTAGE 4B3C NESTED TABPFN-2.6: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
