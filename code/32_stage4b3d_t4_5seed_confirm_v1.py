#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3D T4 Five-Seed Confirmation v1.0

Scientific purpose
------------------
Confirm the frozen Stage 4B3C survivor T4 on two pre-locked additional seeds,
404 and 505, without reopening model/feature/sampling search.

Frozen T4
---------
Fusion2121 -> train-only NaN=0 -> VarianceThreshold -> StandardScaler
-> train-only mutual-information top-700 -> FULL training distribution
-> TabPFN distribution 7.1.1, explicit model v2.6, n_estimators=8.

CV
--
* confirmation seeds: 404, 505
* 5 outer folds per seed
* 3 inner folds per outer fold
* threshold chosen from inner OOF predictions only
* protected 85+85 test is never loaded or parsed
* atomic inner/outer checkpoints; safe Ctrl+C resume

Recommended execution
---------------------
# Preflight only
python code/32_stage4b3d_t4_5seed_confirm_v1.py --preflight-only

# Optional one-fold pilot after lock
python code/32_stage4b3d_t4_5seed_confirm_v1.py --seeds 404 --outer-folds 1

# Full confirmation; any pilot checkpoint is reused
python code/32_stage4b3d_t4_5seed_confirm_v1.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as md
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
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
EXPECTED_FUSED = 2121
EXPECTED_RAW_NAN = 72
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_TABPFN_DIST = "7.1.1"

HISTORICAL_SEEDS = [101, 202, 303]
CONFIRMATION_SEEDS = [404, 505]
ALL_FIVE_SEEDS = [101, 202, 303, 404, 505]
N_OUTER = 5
N_INNER = 3
K = 700
THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)
BRANCH = {"id": "T4", "representation": "Fusion2121", "k": 700, "sampling": "full"}

CORE_METRICS = [
    "mcc", "auprc", "auroc", "balanced_accuracy", "sensitivity", "specificity",
    "precision", "npv", "f1", "accuracy", "brier",
]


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
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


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
    if best is None:
        raise RuntimeError("Threshold selection failed")
    return float(best[1])


def metric_dict_from_labels(y_true: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int8)
    prob = np.asarray(prob, dtype=float)
    pred = np.asarray(pred, dtype=np.int8)
    if len(y_true) == 0 or prob.shape != y_true.shape or pred.shape != y_true.shape:
        raise ValueError("Metric arrays have incompatible shapes")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Invalid probabilities supplied to metrics")
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "npv": float(tn / (tn + fn)) if (tn + fn) else float("nan"),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, prob)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def metric_dict(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (np.asarray(prob) >= threshold).astype(np.int8)
    out = metric_dict_from_labels(y_true, prob, pred)
    out["threshold"] = float(threshold)
    return out


def t_ci95(values: Sequence[float]) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = float(student_t.ppf(0.975, df=len(x)-1) * sd / math.sqrt(len(x)))
    return mean - half, mean + half


def load_execution_lock(root: Path, runner_path: Path) -> dict:
    p = root / "locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json"
    require(p, "Stage 4B3D execution lock")
    lock = json.loads(p.read_text())
    recorded = lock.get("execution_lock_sha256")
    tmp = dict(lock)
    tmp.pop("execution_lock_sha256", None)
    if recorded != canonical_hash(tmp):
        raise RuntimeError("Stage 4B3D execution-lock self hash mismatch")
    if lock.get("status") != "LOCKED_BEFORE_T4_SEEDS_404_505_RESULTS":
        raise RuntimeError("Stage 4B3D lock has wrong status")
    if lock.get("survivor") != BRANCH:
        raise RuntimeError("Stage 4B3D survivor is not exact T4")
    if lock["dataset"]["dataset_signature_sha256"] != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Stage 4B3D dataset signature mismatch")
    if lock["cv"]["confirmation_seeds"] != CONFIRMATION_SEEDS:
        raise RuntimeError("Stage 4B3D confirmation seed lock changed")
    expected_runner = lock["artifact_sha256"].get(str(runner_path.relative_to(root)))
    actual_runner = sha256_file(runner_path)
    if expected_runner != actual_runner:
        raise RuntimeError(
            "Stage 4B3D runner changed after execution lock. "
            "Do not edit the locked runner in place; version a new protocol if a fix is required."
        )
    if lock["tabpfn"]["package_version"] != EXPECTED_TABPFN_DIST or lock["tabpfn"]["model_version"] != "v2.6":
        raise RuntimeError("Locked TabPFN software/model is not 7.1.1 / v2.6")
    return lock


def load_data(root: Path, lock: dict):
    manifest_path = root / "cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    fused_path = root / "cache/stage4b3b_fusion2121_v1/FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy"
    names_path = root / "cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json"
    for p, label in [(manifest_path, "development manifest"), (fused_path, "Fusion2121 matrix"), (names_path, "Fusion names")]:
        require(p, label)
        rel = str(p.relative_to(root))
        expected = lock["artifact_sha256"].get(rel)
        if expected is None:
            raise RuntimeError(f"No Stage 4B3D lock hash for {rel}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Artifact changed after Stage 4B3D lock: {rel}")

    manifest = pd.read_csv(manifest_path)
    if len(manifest) != EXPECTED_ROWS or manifest.row_index.tolist() != list(range(EXPECTED_ROWS)):
        raise RuntimeError("Development manifest row/order contract changed")
    if dataset_signature(manifest) != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Development dataset signature mismatch")
    if set(manifest.source_split.astype(str)) != {"B-PRIMARY-development"}:
        raise RuntimeError("Non-development rows detected")
    y = manifest.label.to_numpy(np.int8)
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise RuntimeError("Development class counts mismatch")

    fused = np.load(fused_path, mmap_mode="r")
    if fused.shape != (EXPECTED_ROWS, EXPECTED_FUSED):
        raise RuntimeError(f"Fusion shape mismatch: {fused.shape}")
    if int(np.isnan(fused).sum()) != EXPECTED_RAW_NAN or int(np.isinf(fused).sum()) != 0:
        raise RuntimeError("Fusion NaN/Inf contract changed")

    names_obj = json.loads(names_path.read_text())
    names = names_obj["feature_names"] if isinstance(names_obj, dict) else names_obj
    names = list(map(str, names))
    if len(names) != EXPECTED_FUSED or len(set(names)) != EXPECTED_FUSED:
        raise RuntimeError("Fusion feature-name dimension/uniqueness mismatch")

    return manifest, y, fused, names


def fit_ranked_view(Xtr_raw, ytr, Xva_raw, names: Sequence[str], mi_seed: int):
    # This exactly preserves the Stage 4B3C T4 preprocessing contract.
    imp = SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)
    Xtr = imp.fit_transform(Xtr_raw)
    Xva = imp.transform(Xva_raw)
    if not np.isfinite(Xtr).all() or not np.isfinite(Xva).all():
        raise RuntimeError("Non-finite values remain after locked NaN->0 handling")

    var = VarianceThreshold(threshold=0.0)
    Xtr = var.fit_transform(Xtr)
    Xva = var.transform(Xva)
    kept = np.flatnonzero(var.get_support())
    if Xtr.shape[1] < K:
        raise RuntimeError(f"Variance filter left {Xtr.shape[1]} features < locked K={K}")

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xva = scaler.transform(Xva)

    mi = mutual_info_classif(Xtr, ytr, random_state=int(mi_seed))
    if not np.isfinite(mi).all():
        raise RuntimeError("mutual_info_classif produced non-finite scores")
    # Stable tie break: MI descending, original source index ascending.
    order_local = np.lexsort((kept, -mi))
    top_local = order_local[:K]
    top_original = kept[top_local]
    return {
        "train": np.asarray(Xtr[:, top_local], dtype=np.float32),
        "val": np.asarray(Xva[:, top_local], dtype=np.float32),
        "top_original": top_original.astype(int),
        "top_names": [str(names[i]) for i in top_original],
        "variance_kept": int(len(kept)),
    }


def build_inner_views(outer_tr, seed, fold, fused, y, names):
    y_outer = y[outer_tr]
    inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed + fold * 10000 + 17)
    views = []
    print("  PREPROCESS: fitting locked train-only Fusion2121 -> MI700 views for 3 inner folds...", flush=True)
    for inner_fold, (tr_local, va_local) in enumerate(inner.split(np.zeros(len(y_outer)), y_outer), start=1):
        tr_global = outer_tr[tr_local]
        va_global = outer_tr[va_local]
        view = fit_ranked_view(
            fused[tr_global], y[tr_global], fused[va_global], names,
            stable_seed(seed, fold, inner_fold, 4201),
        )
        views.append({
            "inner_fold": inner_fold,
            "tr_local": tr_local.astype(int),
            "va_local": va_local.astype(int),
            "y_train": y[tr_global],
            "y_val": y[va_global],
            "view": view,
        })
        print(
            f"    inner {inner_fold}/{N_INNER}: train={len(tr_global)} val={len(va_global)} "
            f"| Fusion kept={view['variance_kept']} | selected={K}",
            flush=True,
        )
    return views


def build_outer_view(outer_tr, outer_va, seed, fold, fused, y, names):
    return fit_ranked_view(
        fused[outer_tr], y[outer_tr], fused[outer_va], names,
        stable_seed(seed, fold, 5201),
    )


def make_tabpfn(lock: dict, seed: int):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    checkpoint = Path(lock["tabpfn"]["checkpoint_path"]).expanduser()
    require(checkpoint, "locked TabPFN checkpoint")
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


def fit_predict(lock: dict, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, model_seed: int):
    if Xtr.dtype != np.float32 or Xva.dtype != np.float32:
        raise RuntimeError("Locked TabPFN inputs must be float32")
    if Xtr.shape[1] != K or Xva.shape[1] != K:
        raise RuntimeError(f"Locked T4 must use exactly {K} features")
    if len(np.unique(ytr)) != 2:
        raise RuntimeError("Training partition lost one class")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = None
    peak_mb = float("nan")
    try:
        model = make_tabpfn(lock, model_seed)
        model.fit(Xtr, ytr)
        # NEVER chunk validation rows; TabPFN context must remain intact.
        prob = np.asarray(model.predict_proba(Xva)[:, 1], dtype=float)
        peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    except torch.OutOfMemoryError as exc:
        peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        raise RuntimeError(
            f"CUDA OOM under the LOCKED T4 scientific configuration (peak allocated ~{peak_mb:.0f} MiB). "
            "No automatic scientific-setting change was applied. Completed checkpoints are safe; "
            "capture this exact error before versioning any memory-only mitigation."
        ) from exc
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()

    if prob.shape != (len(Xva),) or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise RuntimeError("TabPFN produced invalid probabilities")
    return prob, peak_mb


def branch_dir(result_root: Path, seed: int, fold: int) -> Path:
    return result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}"


def final_paths(result_root: Path, seed: int, fold: int):
    d = branch_dir(result_root, seed, fold)
    return d / "T4.json", d / "T4.npz"


def state_paths(result_root: Path, seed: int, fold: int):
    d = branch_dir(result_root, seed, fold)
    return d / "T4_STATE.json", d / "T4_STATE.npz"


def valid_final(path_json: Path, lock_sha: str, tr_hash: str, va_hash: str):
    if not path_json.is_file():
        return None
    try:
        obj = json.loads(path_json.read_text())
        if obj.get("status") != "PASS" or obj.get("stage") != "4B3D":
            return None
        if obj.get("execution_lock_sha256") != lock_sha:
            return None
        if obj.get("outer_train_hash") != tr_hash or obj.get("outer_val_hash") != va_hash:
            return None
        if obj.get("branch") != BRANCH:
            return None
        return obj
    except Exception:
        return None


def load_or_init_state(result_root, seed, fold, lock_sha, tr_hash, n_outer_train):
    js, npz = state_paths(result_root, seed, fold)
    oof = np.full(n_outer_train, np.nan, dtype=float)
    done = np.zeros(N_INNER, dtype=np.int8)
    meta = []
    if js.is_file() and npz.is_file():
        try:
            obj = json.loads(js.read_text())
            if (
                obj.get("execution_lock_sha256") == lock_sha
                and obj.get("outer_train_hash") == tr_hash
                and obj.get("branch") == BRANCH
            ):
                with np.load(npz) as arr:
                    oof2 = np.asarray(arr["inner_oof"], dtype=float)
                    done2 = np.asarray(arr["inner_done"], dtype=np.int8)
                if oof2.shape == oof.shape and done2.shape == done.shape:
                    oof, done = oof2, done2
                    meta = list(obj.get("inner_meta", []))
        except Exception:
            # Corrupt/incompatible partial state is ignored; complete finals are never ignored.
            pass
    return js, npz, oof, done, meta


def save_state(js, npz, lock_sha, tr_hash, oof, done, meta):
    atomic_npz(npz, inner_oof=oof, inner_done=done)
    atomic_json(js, {
        "status": "IN_PROGRESS",
        "execution_lock_sha256": lock_sha,
        "outer_train_hash": tr_hash,
        "branch": BRANCH,
        "inner_meta": meta,
    })


def evaluate_fold(view_inner, view_outer, outer_tr, outer_va, y, seed, fold, lock, result_root):
    lock_sha = lock["execution_lock_sha256"]
    tr_hash, va_hash = index_hash(outer_tr), index_hash(outer_va)
    final_json, final_npz = final_paths(result_root, seed, fold)
    existing = valid_final(final_json, lock_sha, tr_hash, va_hash)
    if existing is not None and final_npz.is_file():
        print(f"REUSE seed={seed} fold={fold} T4", flush=True)
        return existing

    state_json, state_npz, oof, done, inner_meta = load_or_init_state(
        result_root, seed, fold, lock_sha, tr_hash, len(outer_tr)
    )
    t0 = time.time()

    for i, item in enumerate(view_inner, start=1):
        if done[i-1] == 1:
            print(f"    inner {i}/{N_INNER}: REUSE", flush=True)
            continue
        Xtr = item["view"]["train"]
        Xva = item["view"]["val"]
        ytr = item["y_train"]
        model_seed = stable_seed(seed, fold, i, 7101)
        print(f"    inner {i}/{N_INNER}: fit train={len(ytr)} val={len(Xva)} features={K}", flush=True)
        p, peak_mb = fit_predict(lock, Xtr, ytr, Xva, model_seed)
        oof[item["va_local"]] = p
        done[i-1] = 1
        inner_meta = [m for m in inner_meta if int(m.get("inner_fold", -1)) != i]
        inner_meta.append({
            "inner_fold": i,
            "train_rows_model": int(len(ytr)),
            "validation_rows": int(len(Xva)),
            "features_model": K,
            "model_seed": int(model_seed),
            "peak_cuda_allocated_mib": peak_mb,
        })
        inner_meta.sort(key=lambda z: z["inner_fold"])
        save_state(state_json, state_npz, lock_sha, tr_hash, oof, done, inner_meta)

    if np.isnan(oof).any() or np.isinf(oof).any():
        raise RuntimeError("Inner OOF predictions are incomplete/non-finite")
    threshold = choose_threshold(y[outer_tr], oof)
    inner_metrics = metric_dict(y[outer_tr], oof, threshold)

    model_seed = stable_seed(seed, fold, 9101)
    print(f"    OUTER: train={len(outer_tr)} val={len(outer_va)} features={K} threshold={threshold:.3f}", flush=True)
    p_outer, peak_outer_mb = fit_predict(lock, view_outer["train"], y[outer_tr], view_outer["val"], model_seed)
    pred_outer = (p_outer >= threshold).astype(np.int8)
    outer_metrics = metric_dict_from_labels(y[outer_va], p_outer, pred_outer)
    outer_metrics["threshold"] = float(threshold)

    atomic_npz(
        final_npz,
        outer_val_indices=np.asarray(outer_va, dtype=np.int64),
        outer_probabilities=p_outer.astype(np.float64),
        outer_pred_labels=pred_outer.astype(np.int8),
        selected_source_indices=np.asarray(view_outer["top_original"], dtype=np.int64),
    )
    obj = {
        "status": "PASS",
        "stage": "4B3D",
        "version": "1.0",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "execution_lock_sha256": lock_sha,
        "seed": int(seed),
        "outer_fold": int(fold),
        "outer_train_hash": tr_hash,
        "outer_val_hash": va_hash,
        "branch": BRANCH,
        "inner_threshold": float(threshold),
        "inner_metrics": inner_metrics,
        "outer_metrics": outer_metrics,
        "outer_train_rows_model": int(len(outer_tr)),
        "outer_validation_rows": int(len(outer_va)),
        "feature_count_model": K,
        "model_seed": int(model_seed),
        "selected_source_indices": np.asarray(view_outer["top_original"], dtype=int).tolist(),
        "selected_feature_names": list(view_outer["top_names"]),
        "inner_meta": inner_meta,
        "peak_outer_cuda_allocated_mib": peak_outer_mb,
        "elapsed_seconds": round(time.time() - t0, 3),
        "protected_test_loaded": False,
    }
    atomic_json(final_json, obj)
    print(
        f"PASS seed={seed} fold={fold} T4 "
        f"MCC={outer_metrics['mcc']:.4f} AUPRC={outer_metrics['auprc']:.4f} "
        f"AUROC={outer_metrics['auroc']:.4f} Sens={outer_metrics['sensitivity']:.4f} "
        f"Spec={outer_metrics['specificity']:.4f} | time={hms(obj['elapsed_seconds'])} "
        f"| CUDA-alloc-peak={peak_outer_mb:.0f} MiB",
        flush=True,
    )
    return obj


def load_parent_t4(root: Path, lock: dict):
    metrics_path = root / "results/stage4b3c_tabpfn26_v1/STAGE4B3C_OUTER_METRICS.csv"
    oof_path = root / "results/stage4b3c_tabpfn26_v1/STAGE4B3C_OOF_PREDICTIONS.csv"
    freq_path = root / "results/stage4b3c_tabpfn26_v1/TABLE_STAGE4B3C_OUTER_FEATURE_FREQUENCY.csv"
    for p in [metrics_path, oof_path, freq_path]:
        rel = str(p.relative_to(root))
        expected = lock["artifact_sha256"].get(rel)
        if expected is None or sha256_file(p) != expected:
            raise RuntimeError(f"Parent Stage 4B3C artifact no longer matches Stage 4B3D lock: {rel}")

    pm = pd.read_csv(metrics_path)
    po = pd.read_csv(oof_path)
    pf = pd.read_csv(freq_path)
    pm = pm.loc[pm.branch == "T4"].copy()
    po = po.loc[po.branch == "T4"].copy()
    pf = pf.loc[pf.branch == "T4"].copy()

    if len(pm) != 15 or set(pm.seed.astype(int)) != set(HISTORICAL_SEEDS):
        raise RuntimeError("Parent T4 outer metric universe is not exactly 15 folds / 3 historical seeds")
    if len(po) != EXPECTED_ROWS * len(HISTORICAL_SEEDS):
        raise RuntimeError("Parent T4 OOF record count mismatch")
    if po.duplicated(["seed", "row_index"]).any():
        raise RuntimeError("Duplicate parent T4 OOF row detected")
    for seed, g in po.groupby("seed"):
        if len(g) != EXPECTED_ROWS or set(g.row_index.astype(int)) != set(range(EXPECTED_ROWS)):
            raise RuntimeError(f"Parent T4 OOF coverage incomplete for seed {seed}")

    # Verify OOF-derived core parent values against the stored Stage 4B3C metrics.
    for (seed, fold), g in po.groupby(["seed", "outer_fold"], sort=True):
        th = np.unique(np.asarray(g.threshold, dtype=float))
        if len(th) != 1:
            raise RuntimeError(f"Parent fold has multiple thresholds: seed={seed} fold={fold}")
        calc = metric_dict_from_labels(
            g.label.to_numpy(np.int8), g.probability.to_numpy(float), g.pred_label.to_numpy(np.int8)
        )
        stored = pm.loc[(pm.seed == seed) & (pm.outer_fold == fold)]
        if len(stored) != 1:
            raise RuntimeError("Missing/duplicate parent fold metric row")
        s = stored.iloc[0]
        for col in ["mcc", "auprc", "auroc", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]:
            if not np.isclose(calc[col], float(s[col]), rtol=0, atol=1e-12):
                raise RuntimeError(f"Parent OOF/metric mismatch at seed={seed} fold={fold} metric={col}")

    return pm, po, pf


def aggregate(root: Path, result_root: Path, audit_root: Path, lock: dict, manifest: pd.DataFrame, y: np.ndarray):
    # Gather all available new confirmation-fold finals.
    new_oof_rows = []
    new_feature_counts = Counter()
    new_feature_index = {}
    new_fold_records = []

    for seed in CONFIRMATION_SEEDS:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        splits = list(outer.split(np.zeros(len(y)), y))
        for fold, (tr, va) in enumerate(splits, start=1):
            js, npz = final_paths(result_root, seed, fold)
            obj = valid_final(js, lock["execution_lock_sha256"], index_hash(tr), index_hash(va))
            if obj is None or not npz.is_file():
                continue
            with np.load(npz) as arr:
                idx = np.asarray(arr["outer_val_indices"], dtype=int)
                prob = np.asarray(arr["outer_probabilities"], dtype=float)
                pred = np.asarray(arr["outer_pred_labels"], dtype=np.int8)
            if not np.array_equal(idx, va):
                raise RuntimeError(f"New OOF index mismatch seed={seed} fold={fold}")
            m = metric_dict_from_labels(y[idx], prob, pred)
            new_fold_records.append({
                "source_stage": "4B3D-confirmation",
                "branch": "T4", "representation": "Fusion2121", "k": K, "sampling": "full",
                "seed": int(seed), "outer_fold": int(fold), "threshold": float(obj["inner_threshold"]),
                **m,
                "outer_train_rows_model": int(obj["outer_train_rows_model"]),
                "feature_count_model": K,
                "elapsed_seconds": float(obj["elapsed_seconds"]),
                "peak_outer_cuda_allocated_mib": float(obj.get("peak_outer_cuda_allocated_mib", np.nan)),
            })
            for j, gidx in enumerate(idx):
                new_oof_rows.append({
                    "source_stage": "4B3D-confirmation",
                    "branch": "T4", "seed": int(seed), "outer_fold": int(fold),
                    "row_index": int(gidx), "row_id": str(manifest.iloc[gidx].row_id),
                    "label": int(y[gidx]), "probability": float(prob[j]), "pred_label": int(pred[j]),
                    "threshold": float(obj["inner_threshold"]),
                })
            if len(obj["selected_source_indices"]) != K or len(obj["selected_feature_names"]) != K:
                raise RuntimeError(f"Selected-feature record is not exactly K={K}")
            for src, name in zip(obj["selected_source_indices"], obj["selected_feature_names"]):
                key = str(name)
                new_feature_counts[key] += 1
                new_feature_index[key] = int(src)

    new_metrics = pd.DataFrame(new_fold_records)
    new_oof = pd.DataFrame(new_oof_rows)
    result_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)

    new_metrics_path = result_root / "STAGE4B3D_NEW_OUTER_METRICS.csv"
    new_oof_path = result_root / "STAGE4B3D_NEW_OOF_PREDICTIONS.csv"
    new_metrics.to_csv(new_metrics_path, index=False)
    new_oof.to_csv(new_oof_path, index=False)

    complete_new = len(new_metrics) == len(CONFIRMATION_SEEDS) * N_OUTER
    artifacts = {
        "new_outer_metrics": str(new_metrics_path.relative_to(root)),
        "new_oof_predictions": str(new_oof_path.relative_to(root)),
    }

    combined_metrics = pd.DataFrame()
    combined_oof = pd.DataFrame()
    summary = pd.DataFrame()
    pooled = pd.DataFrame()
    combined_freq = pd.DataFrame()

    if complete_new:
        if len(new_oof) != EXPECTED_ROWS * len(CONFIRMATION_SEEDS):
            raise RuntimeError("Complete confirmation run has wrong new OOF record count")
        if new_oof.duplicated(["seed", "row_index"]).any():
            raise RuntimeError("Duplicate new OOF record")
        for seed, g in new_oof.groupby("seed"):
            if len(g) != EXPECTED_ROWS or set(g.row_index.astype(int)) != set(range(EXPECTED_ROWS)):
                raise RuntimeError(f"Incomplete new OOF coverage for seed {seed}")

        parent_metrics, parent_oof, parent_freq = load_parent_t4(root, lock)
        parent_oof2 = parent_oof.copy()
        parent_oof2.insert(0, "source_stage", "4B3C-screen")
        combined_oof = pd.concat([parent_oof2, new_oof], ignore_index=True, sort=False)
        if len(combined_oof) != EXPECTED_ROWS * len(ALL_FIVE_SEEDS):
            raise RuntimeError("Combined five-seed OOF count mismatch")
        if combined_oof.duplicated(["seed", "row_index"]).any():
            raise RuntimeError("Duplicate combined five-seed OOF record")
        if set(combined_oof.seed.astype(int)) != set(ALL_FIVE_SEEDS):
            raise RuntimeError("Combined five-seed seed universe mismatch")

        # Derive all 25 outer-fold metrics uniformly from OOF records.
        rows = []
        for (seed, fold), g in combined_oof.groupby(["seed", "outer_fold"], sort=True):
            th = np.unique(np.asarray(g.threshold, dtype=float))
            if len(th) != 1:
                raise RuntimeError(f"Multiple thresholds within combined seed={seed} fold={fold}")
            m = metric_dict_from_labels(
                g.label.to_numpy(np.int8), g.probability.to_numpy(float), g.pred_label.to_numpy(np.int8)
            )
            rows.append({
                "source_stage": "4B3C-screen" if int(seed) in HISTORICAL_SEEDS else "4B3D-confirmation",
                "branch": "T4", "representation": "Fusion2121", "k": K, "sampling": "full",
                "seed": int(seed), "outer_fold": int(fold), "threshold": float(th[0]), **m,
            })
        combined_metrics = pd.DataFrame(rows).sort_values(["seed", "outer_fold"])
        if len(combined_metrics) != len(ALL_FIVE_SEEDS) * N_OUTER:
            raise RuntimeError("Combined metric table is not exactly 25 outer evaluations")

        summary_row = {
            "branch": "T4", "representation": "Fusion2121", "k": K, "sampling": "full",
            "seeds": "101,202,303,404,505", "outer_fold_evaluations": int(len(combined_metrics)),
        }
        for col in CORE_METRICS + ["threshold"]:
            vals = combined_metrics[col].to_numpy(float)
            lo, hi = t_ci95(vals)
            summary_row[f"{col}_mean"] = float(np.mean(vals))
            summary_row[f"{col}_sd"] = float(np.std(vals, ddof=1))
            summary_row[f"{col}_ci95_low"] = lo
            summary_row[f"{col}_ci95_high"] = hi
        summary = pd.DataFrame([summary_row])

        pooled_rows = []
        for seed, g in combined_oof.groupby("seed", sort=True):
            m = metric_dict_from_labels(
                g.label.to_numpy(np.int8), g.probability.to_numpy(float), g.pred_label.to_numpy(np.int8)
            )
            thresholds = (
                g[["outer_fold", "threshold"]].drop_duplicates().sort_values("outer_fold").threshold.to_numpy(float)
            )
            pooled_rows.append({
                "branch": "T4", "seed": int(seed), "oof_rows": int(len(g)), **m,
                "fold_threshold_mean": float(np.mean(thresholds)),
                "fold_threshold_sd": float(np.std(thresholds, ddof=1)),
                "fold_threshold_min": float(np.min(thresholds)),
                "fold_threshold_max": float(np.max(thresholds)),
            })
        pooled = pd.DataFrame(pooled_rows).sort_values("seed")

        # Combine historical 15-fold selection counts with the new 10-fold counts.
        hist = parent_freq[["source_feature_index", "feature_name", "outer_folds_selected"]].copy()
        hist_counts = {str(r.feature_name): int(r.outer_folds_selected) for r in hist.itertuples(index=False)}
        hist_idx = {str(r.feature_name): int(r.source_feature_index) for r in hist.itertuples(index=False)}
        all_names = sorted(set(hist_counts) | set(new_feature_counts))
        freq_rows = []
        for name in all_names:
            count = hist_counts.get(name, 0) + int(new_feature_counts.get(name, 0))
            src = hist_idx.get(name, new_feature_index.get(name, -1))
            if src < 0:
                raise RuntimeError(f"Could not resolve source feature index for {name}")
            family = "ESM2_650M" if name.startswith("ESM2_650M_MASKED_SUM::") else "RichRep"
            freq_rows.append({
                "branch": "T4", "source_feature_index": int(src), "feature_name": name, "feature_family": family,
                "outer_folds_selected": int(count), "outer_fold_evaluations_available": 25,
                "selection_fraction": float(count / 25.0),
            })
        combined_freq = pd.DataFrame(freq_rows).sort_values(
            ["outer_folds_selected", "feature_name"], ascending=[False, True]
        )

        combined_metrics_path = result_root / "STAGE4B3D_T4_5SEED_OUTER_METRICS.csv"
        combined_oof_path = result_root / "STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv"
        summary_path = result_root / "TABLE_STAGE4B3D_T4_5SEED_SUMMARY.csv"
        pooled_path = result_root / "STAGE4B3D_T4_5SEED_POOLED_OOF_BY_SEED.csv"
        freq_path = result_root / "TABLE_STAGE4B3D_T4_5SEED_FEATURE_FREQUENCY.csv"
        combined_metrics.to_csv(combined_metrics_path, index=False)
        combined_oof.to_csv(combined_oof_path, index=False)
        summary.to_csv(summary_path, index=False)
        pooled.to_csv(pooled_path, index=False)
        combined_freq.to_csv(freq_path, index=False)
        artifacts.update({
            "five_seed_outer_metrics": str(combined_metrics_path.relative_to(root)),
            "five_seed_oof_predictions": str(combined_oof_path.relative_to(root)),
            "five_seed_summary": str(summary_path.relative_to(root)),
            "five_seed_pooled_oof_by_seed": str(pooled_path.relative_to(root)),
            "five_seed_feature_frequency": str(freq_path.relative_to(root)),
        })

    integrity = {
        "stage": "4B3D",
        "version": "1.0",
        "status": "PASS" if complete_new else "PARTIAL_PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "survivor": BRANCH,
        "confirmation_seeds": CONFIRMATION_SEEDS,
        "historical_seeds": HISTORICAL_SEEDS,
        "expected_new_outer_records": 10,
        "observed_new_outer_records": int(len(new_metrics)),
        "expected_new_oof_records": EXPECTED_ROWS * 2,
        "observed_new_oof_records": int(len(new_oof)),
        "combined_outer_records": int(len(combined_metrics)) if complete_new else None,
        "combined_oof_records": int(len(combined_oof)) if complete_new else None,
        "protected_test_loaded": False,
        "tabpfn_distribution": md.version("tabpfn"),
        "tabpfn_model_version": "v2.6",
        "artifacts": artifacts,
    }
    integrity_path = audit_root / "STAGE4B3D_INTEGRITY_REPORT.json"
    atomic_json(integrity_path, integrity)

    sha_path = audit_root / "SHA256SUMS.txt"
    with sha_path.open("w") as f:
        for rel in artifacts.values():
            p = root / rel
            if p.is_file():
                f.write(f"{sha256_file(p)}  {rel}\n")
        f.write(f"{sha256_file(integrity_path)}  {integrity_path.relative_to(root)}\n")

    summary_json = {
        "stage": "4B3D",
        "status": integrity["status"],
        "survivor": BRANCH,
        "confirmation_seeds": CONFIRMATION_SEEDS,
        "protected_test_loaded": False,
        "five_seed_summary": summary.to_dict(orient="records") if complete_new else [],
    }
    atomic_json(result_root / "STAGE4B3D_SUMMARY.json", summary_json)
    return integrity, summary, pooled


def parse_int_list(text: str) -> List[int]:
    vals = []
    for x in text.split(","):
        x = x.strip()
        if x:
            vals.append(int(x))
    if len(vals) != len(set(vals)):
        raise ValueError("Duplicate values are not allowed")
    return vals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--seeds", type=str, default="404,505")
    ap.add_argument("--outer-folds", type=str, default="1,2,3,4,5")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    runner = Path(__file__).resolve()
    result_root = root / "results/stage4b3d_t4_5seed_v1"
    audit_root = root / "audits/stage4b3d_t4_5seed_v1"

    seeds = parse_int_list(args.seeds)
    folds = parse_int_list(args.outer_folds)
    if not seeds or not set(seeds).issubset(CONFIRMATION_SEEDS):
        raise ValueError("Stage 4B3D seeds must be a non-empty subset of locked {404,505}")
    if not folds or not set(folds).issubset({1,2,3,4,5}):
        raise ValueError("outer-folds must be a non-empty subset of {1,2,3,4,5}")

    lock = load_execution_lock(root, runner)
    if md.version("tabpfn") != EXPECTED_TABPFN_DIST:
        raise RuntimeError(f"Installed tabpfn changed after lock: {md.version('tabpfn')}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("=" * 112)
    print("STAGE 4B3D T4 FIVE-SEED CONFIRMATION")
    print("=" * 112)
    print(f"Root              : {root}")
    print(f"Frozen survivor   : T4 Fusion2121 -> MI700 -> FULL -> TabPFN-2.6")
    print(f"Requested seeds   : {seeds}")
    print(f"Requested folds   : {folds}")
    print(f"Final seed set    : {ALL_FIVE_SEEDS}")
    print(f"TabPFN            : distribution {EXPECTED_TABPFN_DIST}, explicit model v2.6")
    print(f"Scientific config : n_estimators={lock['tabpfn']['scientific_n_estimators']}, "
          f"fit_mode={lock['tabpfn']['scientific_fit_mode']}, memory_saving={lock['tabpfn']['scientific_memory_saving_mode']}")
    print("Protected test    : NOT LOADED / no protected-test path exists in this runner")

    manifest, y, fused, names = load_data(root, lock)
    print(f"Rows              : {len(y)} ({int((y==1).sum())} positive + {int((y==0).sum())} negative)")
    print(f"Fusion            : {fused.shape}, raw NaN={int(np.isnan(fused).sum())}, raw Inf={int(np.isinf(fused).sum())}")
    print(f"Feature names     : {len(names)} unique")
    print("PREFLIGHT         : PASS")
    if args.preflight_only:
        return 0

    split_cache = {}
    tasks = []
    for seed in seeds:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        splits = list(outer.split(np.zeros(len(y)), y))
        split_cache[seed] = splits
        for fold in folds:
            tr, va = splits[fold-1]
            tasks.append((seed, fold, tr, va))

    pending = []
    for seed, fold, tr, va in tasks:
        js, npz = final_paths(result_root, seed, fold)
        if valid_final(js, lock["execution_lock_sha256"], index_hash(tr), index_hash(va)) is None or not npz.is_file():
            pending.append((seed, fold))
    print(f"Tasks             : {len(tasks)} requested, {len(pending)} pending, {len(tasks)-len(pending)} reusable")

    started = time.time()
    durations = []
    task_i = 0
    for seed in seeds:
        for fold in folds:
            task_i += 1
            outer_tr, outer_va = split_cache[seed][fold-1]
            js, npz = final_paths(result_root, seed, fold)
            if valid_final(js, lock["execution_lock_sha256"], index_hash(outer_tr), index_hash(outer_va)) is not None and npz.is_file():
                print(f"[{task_i:02d}/{len(tasks):02d}] REUSE seed={seed} fold={fold}")
                continue

            print("\n" + "-" * 112)
            print(f"[{task_i:02d}/{len(tasks):02d}] SEED {seed} | OUTER FOLD {fold}/{N_OUTER} | train={len(outer_tr)} val={len(outer_va)}")
            print("-" * 112)
            t_pre = time.time()
            inner_views = build_inner_views(outer_tr, seed, fold, fused, y, names)
            outer_view = build_outer_view(outer_tr, outer_va, seed, fold, fused, y, names)
            print(f"  PREPROCESS complete in {hms(time.time()-t_pre)}", flush=True)

            t0 = time.time()
            evaluate_fold(inner_views, outer_view, outer_tr, outer_va, y, seed, fold, lock, result_root)
            dt = time.time() - t0
            durations.append(dt)
            remain = max(0, len(pending) - len(durations))
            eta = float(np.mean(durations) * remain) if durations else float("nan")
            print(
                f"  GLOBAL elapsed={hms(time.time()-started)} | mean-new-fold={hms(float(np.mean(durations)))} "
                f"| rough ETA={hms(eta)}",
                flush=True,
            )
            del inner_views, outer_view
            gc.collect()
            torch.cuda.empty_cache()

    integrity, summary, pooled = aggregate(root, result_root, audit_root, lock, manifest, y)
    print("\n" + "=" * 112)
    print(f"STAGE 4B3D T4 FIVE-SEED CONFIRMATION: {integrity['status']}")
    print("=" * 112)
    print(f"New outer records : {integrity['observed_new_outer_records']}/{integrity['expected_new_outer_records']}")
    print(f"New OOF records   : {integrity['observed_new_oof_records']}/{integrity['expected_new_oof_records']}")
    if integrity["status"] == "PASS":
        row = summary.iloc[0]
        print("\nFINAL 5-SEED / 25-OUTER-EVALUATION T4 SUMMARY")
        print(f"MCC   : {row.mcc_mean:.6f} ± {row.mcc_sd:.6f}  [95% descriptive CI {row.mcc_ci95_low:.6f}, {row.mcc_ci95_high:.6f}]")
        print(f"AUPRC : {row.auprc_mean:.6f} ± {row.auprc_sd:.6f}  [95% descriptive CI {row.auprc_ci95_low:.6f}, {row.auprc_ci95_high:.6f}]")
        print(f"AUROC : {row.auroc_mean:.6f} ± {row.auroc_sd:.6f}  [95% descriptive CI {row.auroc_ci95_low:.6f}, {row.auroc_ci95_high:.6f}]")
        print(f"Sens  : {row.sensitivity_mean:.6f} ± {row.sensitivity_sd:.6f}")
        print(f"Spec  : {row.specificity_mean:.6f} ± {row.specificity_sd:.6f}")
        print(f"Brier : {row.brier_mean:.6f} ± {row.brier_sd:.6f}")
        print("\nProtected test: False")
        print("NEXT: package Stage 4B3D evidence and audit it before moving to the modern TabPFN challenger.")
    else:
        print("\nPARTIAL confirmation: rerun the full command; complete checkpoints are durable.")
    print(f"Results : {result_root}")
    print(f"Audits  : {audit_root}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user. Completed inner/fold checkpoints are durable; rerun the same command to resume.", file=sys.stderr)
        raise
    except Exception as exc:
        print("\nSTAGE 4B3D T4 FIVE-SEED CONFIRMATION: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
