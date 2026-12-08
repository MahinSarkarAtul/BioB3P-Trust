#!/usr/bin/env python3
"""
BioB3P-Trust — Attempt-5 Phase 2
Cross-Fitted Biological-View Expert Representation v1.0.0
Runner hardening revision: 1.0.2-saga-warm-continuation

Scientific purpose
------------------
Test whether a leakage-safe, ATGPred-FL-inspired representation built from
out-of-fold probabilities of heterogeneous biological descriptor experts adds
non-redundant predictive information beyond the locked T4 TabPFN anchor.

Frozen branches
---------------
P0: historical T4 probability + already-promoted D1 target-prior threshold.
P1: cross-fitted biological-view probability representation -> sparse meta-model.
P2: T4 + P1 probability -> sparse cross-fitted late stack.

Biological views
----------------
BioCore13 plus the 11 already-audited RichRep families:
AAC, DPC, CTDC, CTDT, CTDD, PAAC, QSOrder, APAAC, GAAC, Moran, Geary.

Per-view learners (fixed; no hyperparameter search)
----------------------------------------------------
LR       : linear probability expert
RBF_SVM  : nonlinear margin/kernel probability expert
ET       : nonlinear tree-ensemble probability expert

Integrity principles
--------------------
* B-PRIMARY development only; no protected-test path is read.
* Exact five T4 seed/fold universe: seeds 101/202/303/404/505, 5 outer folds.
* Every base probability used as a training feature is out-of-fold for that row.
* The P1 and P2 meta layers are themselves cross-fitted for threshold fitting.
* All threshold selection uses the already-promoted target prior pi=0.50.
* No row deletion, no undersampling, no augmentation, no feature-family search.
* Constant-zero NaN handling for RichRep is preserved inside each fit pipeline.
* Completed channel/fold checkpoints are atomic and restart-safe.
* First Ctrl+C/SIGTERM requests a safe stop at the next completed model fit.
  A second signal forces immediate interruption.

This phase is development-only. It does NOT estimate the protected 85+85 result.
"""
from __future__ import annotations

# Freeze common BLAS/OpenMP thread counts before NumPy / sklearn imports.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import signal
import sys
import time
import warnings
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.svm import SVC

VERSION = "1.0.0"
RUNNER_REVISION = "1.0.2-saga-warm-continuation"
META_MAX_ITER_RETRY_LADDER = (20000, 50000, 100000, 200000, 500000)
META_WARM_CONTINUATION_CHUNKS = (50000, 100000, 200000, 500000)
CONVERGENCE_AUDIT_EVENTS: List[dict] = []
STAGE = "ATTEMPT5_BIOVIEW_EXPERT_REPRESENTATION"
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_OOF = 35605
EXPECTED_RICHREP_DIM = 841
EXPECTED_RICHREP_NAN = 72
EXPECTED_RICHREP_INF = 0
TARGET_PRIOR = 0.50
SEEDS = [101, 202, 303, 404, 505]
HISTORICAL_SEEDS = {101, 202, 303}
N_OUTER = 5
N_INNER = 3

EXPECTED_HASHES = {
    "manifest": "8193da1c795e95bec80df34dc71a2b1da1db468b2f8291fbac394740964e5d19",
    "richrep": "1dcffd18ff96bd21f5c3ad86ca998c6d63e489490b1ada7f116f5a787b1090e9",
    "rich_names": "ffa445ccd734478021547d4af1a1e8797ea70862bd7b5f4063334fb844805a50",
    "biocore_csv": "1be9d8bfc9250daa4e399996e0d4762830cfe9d14ba7c76e2d8d977c4b8800b8",
    "biocore_code": "1c3ad1aeef1ccca27480a177273b6fae9b96279cb24c20620683c9cf15484f8e",
    "target_prior_audit": "f386d51c43950e022a44ebea04a211a9a1e1b6053564c6f4b0df4d9c046c63c2",
    "target_prior_lock": "8b78022007a3978ab416c6d2c88a7805ae92539aabda520f46ec1ac8bf2f39c4",
}
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"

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

RICHREP_FAMILIES: List[Tuple[str, int]] = [
    ("AAC", 20),
    ("DPC", 400),
    ("CTDC", 39),
    ("CTDT", 39),
    ("CTDD", 195),
    ("PAAC", 23),
    ("QSOrder", 46),
    ("APAAC", 26),
    ("GAAC", 5),
    ("Moran", 24),
    ("Geary", 24),
]
LEARNERS = ["LR", "RBF_SVM", "ET"]
VIEW_INDEX = {"BioCore13": 0, **{name: i + 1 for i, (name, _dim) in enumerate(RICHREP_FAMILIES)}}

STOP_REQUESTED = False
STOP_SIGNAL_COUNT = 0


class SafePause(RuntimeError):
    pass


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256_text(raw)


def index_hash(idx: np.ndarray) -> str:
    arr = np.asarray(idx, dtype=np.int64)
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


def dataset_signature(df: pd.DataFrame) -> str:
    lines = [
        f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}"
        for r in df.itertuples(index=False)
    ]
    return sha256_text("\n".join(lines) + "\n")


def stable_seed(*parts: int) -> int:
    raw = "|".join(str(int(x)) for x in parts).encode("ascii")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") & 0x7FFFFFFF


def atomic_json(path: Path, obj: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    os.replace(tmp, path)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def hms(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def request_safe_stop(signum: int, _frame) -> None:
    global STOP_REQUESTED, STOP_SIGNAL_COUNT
    STOP_SIGNAL_COUNT += 1
    if STOP_SIGNAL_COUNT >= 2:
        raise KeyboardInterrupt
    STOP_REQUESTED = True
    print(
        f"\n[PAUSE REQUESTED] signal={signum}. The current sklearn fit will be allowed to finish; "
        "its checkpoint will be written, then the runner will stop safely. Press Ctrl+C again only for emergency hard-stop.",
        flush=True,
    )


def check_pause() -> None:
    if STOP_REQUESTED:
        raise SafePause("Safe pause requested after durable checkpoint")


def target_confusion_from_rates(sensitivity: float, specificity: float, prior: float) -> tuple[float, float, float, float]:
    tp = prior * sensitivity
    fn = prior * (1.0 - sensitivity)
    tn = (1.0 - prior) * specificity
    fp = (1.0 - prior) * (1.0 - specificity)
    return tp, tn, fp, fn


def mcc_from_confusion(tp: float, tn: float, fp: float, fn: float) -> float:
    num = tp * tn - fp * fn
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(num / den) if den > 0 else 0.0


def target_choose_threshold(y_true: np.ndarray, prob: np.ndarray, prior: float = TARGET_PRIOR) -> tuple[float, dict]:
    """Exact score-boundary search copied from the promoted Phase-1 policy."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("Threshold arrays must be same-shape 1D")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Invalid probabilities")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold selection requires both classes")

    order = np.argsort(-p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    cum_tp = np.cumsum(ys == 1, dtype=np.int64)
    cum_fp = np.cumsum(ys == 0, dtype=np.int64)
    total_pos = int((y == 1).sum())
    total_neg = int((y == 0).sum())
    group_end = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    thresholds = ps[group_end].astype(float)
    tp = cum_tp[group_end].astype(float)
    fp = cum_fp[group_end].astype(float)
    fn = float(total_pos) - tp
    tn = float(total_neg) - fp
    sens = tp / float(total_pos)
    spec = tn / float(total_neg)
    thresholds = np.r_[np.nextafter(float(ps[0]), math.inf), thresholds]
    sens = np.r_[0.0, sens]
    spec = np.r_[1.0, spec]

    ttp = prior * sens
    tfn = prior * (1.0 - sens)
    ttn = (1.0 - prior) * spec
    tfp = (1.0 - prior) * (1.0 - spec)
    num = ttp * ttn - tfp * tfn
    den = np.sqrt((ttp + tfp) * (ttp + tfn) * (ttn + tfp) * (ttn + tfn))
    tmcc = np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)

    best_i = None
    best_key = None
    for i, t in enumerate(thresholds):
        key = (float(tmcc[i]), -abs(float(t) - 0.5), -float(t))
        if best_key is None or key > best_key:
            best_key = key
            best_i = i
    if best_i is None:
        raise RuntimeError("Target-prior threshold selection failed")
    return float(thresholds[best_i]), {
        "inner_target_mcc": float(tmcc[best_i]),
        "inner_sensitivity": float(sens[best_i]),
        "inner_specificity": float(spec[best_i]),
        "candidate_count": int(len(thresholds)),
    }


def target_average_precision(y_true: np.ndarray, prob: np.ndarray, prior: float = TARGET_PRIOR) -> float:
    """Average precision after prevalence reweighting to a declared target prior.

    Ranking is unchanged; precision is reconstructed from TPR/FPR at each unique
    score boundary under the target class prevalence, then integrated with the
    same step-wise convention used by average precision.
    """
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Target AP requires same-shape binary labels and probabilities")
    if not (0.0 < float(prior) < 1.0) or not np.isfinite(p).all():
        raise ValueError("Invalid target prior or probability vector")
    order = np.argsort(-p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    group_end = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    tp = np.cumsum(ys == 1, dtype=np.int64)[group_end].astype(float)
    fp = np.cumsum(ys == 0, dtype=np.int64)[group_end].astype(float)
    total_pos = float(np.sum(y == 1))
    total_neg = float(np.sum(y == 0))
    tpr = tp / total_pos
    fpr = fp / total_neg
    denom = float(prior) * tpr + (1.0 - float(prior)) * fpr
    precision_t = np.divide(
        float(prior) * tpr, denom,
        out=np.ones_like(tpr, dtype=float), where=denom > 0,
    )
    recall_prev = np.r_[0.0, tpr[:-1]]
    ap = float(np.sum((tpr - recall_prev) * precision_t))
    return min(1.0, max(0.0, ap))


def metric_record(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    ttp, ttn, tfp, tfn = target_confusion_from_rates(sens, spec, TARGET_PRIOR)
    pos_mask = y == 1
    neg_mask = y == 0
    pos_brier = float(np.mean((1.0 - p[pos_mask]) ** 2))
    neg_brier = float(np.mean((0.0 - p[neg_mask]) ** 2))
    return {
        "threshold": float(threshold),
        "source_mcc": float(matthews_corrcoef(y, pred)),
        "target_mcc": mcc_from_confusion(ttp, ttn, tfp, tfn),
        "auprc": float(average_precision_score(y, p)),
        "target_auprc": target_average_precision(y, p, TARGET_PRIOR),
        "auroc": float(roc_auc_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": sens,
        "specificity": spec,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "target_precision": float(ttp / (ttp + tfp)) if (ttp + tfp) > 0 else 0.0,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "positive_brier": pos_brier,
        "negative_brier": neg_brier,
        "class_balanced_brier": float(0.5 * (pos_brier + neg_brier)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "target_tp_prop": float(ttp), "target_tn_prop": float(ttn),
        "target_fp_prop": float(tfp), "target_fn_prop": float(tfn),
    }


def deterministic_permutation(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n)


def _fit_once_capture_convergence(model: Pipeline, X: np.ndarray, y: np.ndarray) -> tuple[Pipeline, list]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    return model, conv


def _coef_snapshot(model: Pipeline) -> np.ndarray | None:
    try:
        clf = model.named_steps["clf"]
        coef = np.asarray(clf.coef_, dtype=np.float64)
        intercept = np.asarray(clf.intercept_, dtype=np.float64).reshape(1, -1)
        return np.concatenate([coef.ravel(), intercept.ravel()])
    except Exception:
        return None


def fit_model_checked(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    *,
    context: Mapping | None = None,
) -> Pipeline:
    """Fit fail-closed; continue a warned SAGA meta fit without changing its objective.

    v1.0.0 used one cold fit with max_iter=20000 and raised on any
    ConvergenceWarning.  v1.0.1 retried larger *cold* fits from scratch.  The
    observed seed-505/fold-2 failure showed that even 100000 cold iterations did
    not satisfy the locked tol=1e-5 criterion.

    v1.0.2 therefore keeps the exact first attempt and exact scientific
    hyperparameters, but if and only if SAGA reaches the iteration ceiling it
    enables warm_start on that already-fitted estimator and grants deterministic
    additional iteration chunks.  The coefficients produced by the warned fit
    are not accepted as a result; they are only an optimizer state from which the
    same convex elastic-net logistic objective continues.  Success still requires
    sklearn to finish a fit with *no* ConvergenceWarning at the original tol.

    No solver, C, l1_ratio, class_weight, scaler, tolerance, split, feature,
    threshold, or promotion setting is changed.  If the continuation ladder is
    exhausted, the phase still fails closed.
    """
    clf = model.named_steps.get("clf") if isinstance(model, Pipeline) else None
    is_saga_meta = isinstance(clf, LogisticRegression) and str(getattr(clf, "solver", "")) == "saga"

    if not is_saga_meta:
        fitted, conv = _fit_once_capture_convergence(model, X, y)
        if conv:
            raise RuntimeError(f"Model convergence warning: {conv[0].message}")
        return fitted

    original_cap = int(clf.max_iter)
    # The first attempt is byte-for-byte equivalent in scientific settings to
    # the locked v1.0.0 fit (warm_start is False by default).
    candidate = clone(model)
    candidate.set_params(clf__max_iter=original_cap, clf__warm_start=False)
    fitted, conv = _fit_once_capture_convergence(candidate, X, y)
    if not conv:
        return fitted

    event = {
        "context": dict(context or {}),
        "initial_max_iter": original_cap,
        "tol": float(fitted.named_steps["clf"].tol),
        "solver": str(fitted.named_steps["clf"].solver),
        "C": float(fitted.named_steps["clf"].C),
        "l1_ratio": float(fitted.named_steps["clf"].l1_ratio),
        "continuation_chunks": [],
        "status": "IN_PROGRESS",
    }
    total_budget = original_cap
    last_message = str(conv[0].message)
    previous = _coef_snapshot(fitted)

    # Continue from the warned coefficients.  Resetting the same integer
    # random_state on each call makes the stochastic ordering deterministic;
    # warm_start preserves the current coefficient/intercept state.
    fitted.set_params(clf__warm_start=True)
    print(
        f"      [TECHNICAL HARDENING v1.0.2] SAGA hit max_iter={original_cap}; "
        "continuing from the warned optimizer state with the SAME objective/tol.",
        flush=True,
    )

    for chunk in META_WARM_CONTINUATION_CHUNKS:
        fitted.set_params(clf__max_iter=int(chunk), clf__warm_start=True)
        fitted, conv = _fit_once_capture_convergence(fitted, X, y)
        total_budget += int(chunk)
        current = _coef_snapshot(fitted)
        max_abs_delta = None
        if previous is not None and current is not None and previous.shape == current.shape:
            max_abs_delta = float(np.max(np.abs(current - previous)))
        n_iter = getattr(fitted.named_steps["clf"], "n_iter_", None)
        n_iter_list = None if n_iter is None else np.asarray(n_iter).astype(int).tolist()
        event["continuation_chunks"].append({
            "additional_max_iter": int(chunk),
            "total_iteration_budget": int(total_budget),
            "n_iter_reported": n_iter_list,
            "max_abs_parameter_change_from_previous_chunk": max_abs_delta,
            "convergence_warning": bool(conv),
        })
        if not conv:
            event["status"] = "CONVERGED"
            event["total_iteration_budget"] = int(total_budget)
            CONVERGENCE_AUDIT_EVENTS.append(event)
            print(
                f"      [TECHNICAL HARDENING v1.0.2] SAGA CONVERGED by warm continuation; "
                f"total_budget={total_budget}; last_chunk={chunk}; n_iter={n_iter_list}; "
                f"max|Δparam|={max_abs_delta}",
                flush=True,
            )
            return fitted
        last_message = str(conv[0].message)
        print(
            f"      [TECHNICAL HARDENING v1.0.2] additional chunk={chunk} also hit its ceiling; "
            f"total_budget={total_budget}; max|Δparam|={max_abs_delta}; continuing.",
            flush=True,
        )
        previous = current

    event["status"] = "FAILED_CLOSED"
    event["total_iteration_budget"] = int(total_budget)
    event["last_warning"] = last_message
    CONVERGENCE_AUDIT_EVENTS.append(event)
    raise RuntimeError(
        "SAGA meta-model failed to converge after deterministic warm continuation "
        f"with total iteration budget {total_budget}. Last warning: {last_message}. "
        "Scientific settings were not relaxed; phase remains fail-closed."
    )

def make_base_model(learner: str, seed: int) -> Pipeline:
    common = [
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("variance", VarianceThreshold(threshold=0.0)),
    ]
    if learner == "LR":
        return Pipeline(common + [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                penalty="l2",
                max_iter=5000,
                random_state=seed,
            )),
        ])
    if learner == "RBF_SVM":
        return Pipeline(common + [
            ("scaler", StandardScaler()),
            ("clf", SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                class_weight="balanced",
                cache_size=2048,
                random_state=seed,
            )),
        ])
    if learner == "ET":
        return Pipeline(common + [
            ("clf", ExtraTreesClassifier(
                n_estimators=300,
                criterion="gini",
                max_features="sqrt",
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            )),
        ])
    raise KeyError(learner)


def make_sparse_meta(seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0,
            penalty="elasticnet",
            l1_ratio=0.50,
            solver="saga",
            class_weight="balanced",
            max_iter=20000,
            tol=1e-5,
            random_state=seed,
            n_jobs=1,
        )),
    ])


def predict_positive(model: Pipeline, X: np.ndarray) -> np.ndarray:
    p = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise RuntimeError("Invalid predicted probability vector")
    return p


def family_slices() -> Dict[str, slice]:
    out: Dict[str, slice] = {}
    start = 0
    for name, dim in RICHREP_FAMILIES:
        out[name] = slice(start, start + dim)
        start += dim
    if start != EXPECTED_RICHREP_DIM:
        raise AssertionError("RichRep family dimensions do not sum to 841")
    return out


def load_lock(root: Path, runner_path: Path) -> dict:
    lock_path = root / "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"
    require_file(lock_path, "Attempt-5 BioView lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "LOCKED_BEFORE_BIOVIEW_RESULTS":
        raise RuntimeError("BioView execution lock status is invalid")
    if lock.get("stage") != STAGE or lock.get("version") != VERSION:
        raise RuntimeError("BioView lock stage/version mismatch")
    payload = dict(lock)
    stored = payload.pop("lock_payload_sha256", None)
    if stored != canonical_hash(payload):
        raise RuntimeError("BioView lock self-integrity check failed")

    current_runner_sha = sha256_file(runner_path)
    original_runner_sha = lock.get("runner_sha256")
    if original_runner_sha == current_runner_sha:
        return lock

    # Transparent technical-maintenance path.  The original scientific lock is
    # NEVER rewritten; it remains the authority for splits, views, learners,
    # regularisation, target prior, thresholding and promotion rule.
    hardening_v102 = root / "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json"
    require_file(hardening_v102, "BioView SAGA warm-continuation hardening lock")
    hard = json.loads(hardening_v102.read_text(encoding="utf-8"))
    hbody = dict(hard)
    hstored = hbody.pop("lock_payload_sha256", None)
    if hstored != canonical_hash(hbody):
        raise RuntimeError("BioView v1.0.2 technical-hardening lock self-integrity check failed")
    if hard.get("status") != "TECHNICAL_HARDENING_SAGA_WARM_CONTINUATION":
        raise RuntimeError("BioView v1.0.2 technical-hardening lock status is invalid")
    if hard.get("parent_scientific_lock_sha256") != sha256_file(lock_path):
        raise RuntimeError("v1.0.2 hardening lock is not bound to the current scientific lock")
    if hard.get("original_runner_sha256") != original_runner_sha:
        raise RuntimeError("v1.0.2 hardening lock original-runner SHA mismatch")
    if hard.get("hardened_runner_sha256") != current_runner_sha:
        raise RuntimeError("Current runner is not authorized by the v1.0.2 hardening lock")
    if hard.get("scientific_design_changed") is not False:
        raise RuntimeError("v1.0.2 hardening lock does not certify scientific-design invariance")
    if hard.get("runner_revision") != RUNNER_REVISION:
        raise RuntimeError("v1.0.2 technical-hardening runner revision mismatch")
    if hard.get("meta_warm_continuation_chunks") != list(META_WARM_CONTINUATION_CHUNKS):
        raise RuntimeError("v1.0.2 warm-continuation ladder mismatch")

    # Bind the complete maintenance genealogy: original locked runner -> v1.0.1
    # cold-retry runner -> v1.0.2 warm-continuation runner.
    for rel_key, sha_key in [
        ("original_runner_backup", "original_runner_sha256"),
        ("v101_runner_backup", "v101_runner_sha256"),
    ]:
        rel = hard.get(rel_key)
        if not isinstance(rel, str) or not rel:
            raise RuntimeError(f"v1.0.2 hardening lock missing {rel_key}")
        p = root / rel
        require_file(p, rel_key)
        if sha256_file(p) != hard.get(sha_key):
            raise RuntimeError(f"v1.0.2 hardening backup hash mismatch: {rel_key}")

    prior_rel = hard.get("parent_v101_hardening_lock")
    if not isinstance(prior_rel, str) or not prior_rel:
        raise RuntimeError("v1.0.2 hardening lock missing parent v1.0.1 lock")
    prior = root / prior_rel
    require_file(prior, "v1.0.1 technical-hardening lock")
    if sha256_file(prior) != hard.get("parent_v101_hardening_lock_sha256"):
        raise RuntimeError("v1.0.1 hardening-lock hash mismatch in v1.0.2 genealogy")

    maint_rel = hard.get("hardening_lock_script")
    if isinstance(maint_rel, str) and maint_rel:
        maint = root / maint_rel
        require_file(maint, "v1.0.2 technical-hardening lock script")
        if sha256_file(maint) != hard.get("hardening_lock_script_sha256"):
            raise RuntimeError("v1.0.2 technical-hardening script hash mismatch")

    return lock


def verify_locked_inputs(root: Path, lock: Mapping) -> None:
    expected = lock.get("input_artifact_sha256")
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("Execution lock does not bind authoritative Phase-2 input artifacts")
    for rel, wanted in sorted(expected.items()):
        path = root / rel
        require_file(path, f"locked input {rel}")
        actual = sha256_file(path)
        if actual != wanted:
            raise RuntimeError(f"Locked input hash mismatch: {rel}: {actual} != {wanted}")


def verify_locked_t4_states(root: Path, lock: Mapping) -> None:
    expected = lock.get("t4_state_sha256")
    if not isinstance(expected, dict) or len(expected) != 25:
        raise RuntimeError("Execution lock does not bind all 25 historical T4 inner-state files")
    seen = set()
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            key = f"seed_{seed:04d}_fold_{fold:02d}"
            path = resolve_t4_state(root, seed, fold)
            actual = sha256_file(path)
            if expected.get(key) != actual:
                raise RuntimeError(f"Locked T4 state hash mismatch {key}: {actual} != {expected.get(key)}")
            seen.add(key)
    if seen != set(expected):
        raise RuntimeError("Execution lock T4 state key universe mismatch")


@dataclass
class DataBundle:
    manifest: pd.DataFrame
    y: np.ndarray
    views: Dict[str, np.ndarray]
    channel_names: List[str]
    t4_oof: pd.DataFrame
    phase1_paired: pd.DataFrame
    input_hashes: Dict[str, str]


def load_data(root: Path) -> DataBundle:
    paths = {
        "manifest": root / "cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv",
        "richrep": root / "cache/stage4b1_richrep_v1_1/RICHREP_841_RAW_FLOAT64.npy",
        "rich_names": root / "cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json",
        "biocore_csv": root / "results/phase1/b_primary_train_features.csv",
        "biocore_code": root / "code/05_stage0_1_physchem_baselines.py",
        "target_prior_audit": root / "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json",
        "target_prior_lock": root / "locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json",
        "target_prior_paired": root / "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv",
        "t4_oof": root / "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv",
    }
    for key, path in paths.items():
        require_file(path, key)

    for key, expected in EXPECTED_HASHES.items():
        actual = sha256_file(paths[key])
        if actual != expected:
            raise RuntimeError(f"Input hash mismatch for {key}: {actual} != {expected}")

    phase1 = json.loads(paths["target_prior_audit"].read_text(encoding="utf-8"))
    if phase1.get("status") != "PASS" or phase1.get("decision") != "PROMOTE_D1_TARGET_PRIOR_POLICY":
        raise RuntimeError("Attempt-5 Phase-1 D1 policy was not cleanly promoted")
    if phase1.get("protected_test_loaded") is not False or phase1.get("model_training_performed") is not False:
        raise RuntimeError("Attempt-5 Phase-1 provenance guardrail failed")
    if abs(float(phase1.get("target_positive_prior")) - TARGET_PRIOR) > 1e-15:
        raise RuntimeError("Attempt-5 Phase-1 target prior mismatch")
    if int(phase1["fold_level_descriptive"].get("D1_target_mcc_wins", -1)) != 25:
        raise RuntimeError("Attempt-5 Phase-1 25/25 D1 fold-win evidence not present")

    manifest = pd.read_csv(paths["manifest"])
    required_manifest = {"row_index", "row_id", "label", "canonical_sequence", "sequence_sha256", "source_split"}
    if required_manifest - set(manifest.columns):
        raise RuntimeError("Development manifest schema mismatch")
    if len(manifest) != EXPECTED_ROWS or dataset_signature(manifest) != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Development manifest/dataset signature mismatch")
    if not np.array_equal(manifest.row_index.to_numpy(int), np.arange(EXPECTED_ROWS)):
        raise RuntimeError("Manifest row_index must be contiguous 0..7120")
    if set(manifest.source_split.astype(str)) != {"B-PRIMARY-development"}:
        raise RuntimeError("Unexpected source_split in development manifest")
    y = manifest.label.to_numpy(dtype=np.int8)
    if int(y.sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise RuntimeError("Development class counts changed")
    if manifest.canonical_sequence.duplicated().any():
        raise RuntimeError("Unexpected duplicate canonical sequence in development manifest")

    rich = np.load(paths["richrep"], mmap_mode="r")
    if rich.shape != (EXPECTED_ROWS, EXPECTED_RICHREP_DIM):
        raise RuntimeError(f"RichRep shape mismatch: {rich.shape}")
    if int(np.isnan(rich).sum()) != EXPECTED_RICHREP_NAN:
        raise RuntimeError("RichRep NaN count changed")
    if int(np.isinf(rich).sum()) != EXPECTED_RICHREP_INF:
        raise RuntimeError("RichRep infinity count changed")

    name_obj = json.loads(paths["rich_names"].read_text(encoding="utf-8"))
    rich_names = name_obj.get("feature_names", name_obj if isinstance(name_obj, list) else None)
    if not isinstance(rich_names, list) or len(rich_names) != EXPECTED_RICHREP_DIM or len(set(map(str, rich_names))) != EXPECTED_RICHREP_DIM:
        raise RuntimeError("RichRep feature-name universe mismatch")

    bio = pd.read_csv(paths["biocore_csv"])
    required_bio = {"sha256", "sequence", "label", *BIOCORE_NAMES}
    if required_bio - set(bio.columns):
        raise RuntimeError(f"BioCore CSV missing columns: {sorted(required_bio - set(bio.columns))}")
    if len(bio) != EXPECTED_ROWS:
        raise RuntimeError("BioCore row count mismatch")
    if not np.array_equal(bio.label.to_numpy(np.int8), y):
        raise RuntimeError("BioCore labels are not aligned to manifest")
    if not np.array_equal(bio.sha256.astype(str).to_numpy(), manifest.sequence_sha256.astype(str).to_numpy()):
        raise RuntimeError("BioCore sequence hashes are not exactly aligned to manifest")
    if not np.array_equal(bio.sequence.astype(str).to_numpy(), manifest.canonical_sequence.astype(str).to_numpy()):
        raise RuntimeError("BioCore sequences are not exactly aligned to manifest")
    X_bio = bio[BIOCORE_NAMES].to_numpy(dtype=np.float64)
    if not np.isfinite(X_bio).all():
        raise RuntimeError("BioCore contains non-finite values")

    views: Dict[str, np.ndarray] = {"BioCore13": X_bio}
    for fam, sl in family_slices().items():
        X = rich[:, sl]
        if X.shape[1] != dict(RICHREP_FAMILIES)[fam]:
            raise RuntimeError(f"Family dimension mismatch: {fam}")
        views[fam] = X

    t4_oof = pd.read_csv(paths["t4_oof"])
    required_t4 = {"seed", "outer_fold", "row_index", "row_id", "label", "probability", "threshold", "branch"}
    if required_t4 - set(t4_oof.columns):
        raise RuntimeError("T4 combined OOF schema mismatch")
    if len(t4_oof) != EXPECTED_OOF or set(t4_oof.seed.astype(int)) != set(SEEDS):
        raise RuntimeError("T4 combined OOF universe mismatch")
    if set(t4_oof.branch.astype(str)) != {"T4"}:
        raise RuntimeError("Unexpected branch in T4 OOF")
    if t4_oof.duplicated(["seed", "row_index"]).any():
        raise RuntimeError("Duplicate seed/row_index in T4 OOF")
    if not np.isfinite(t4_oof.probability.to_numpy(float)).all():
        raise RuntimeError("T4 OOF contains non-finite probabilities")

    paired = pd.read_csv(paths["target_prior_paired"])
    if len(paired) != 25 or set(paired.seed.astype(int)) != set(SEEDS):
        raise RuntimeError("Attempt-5 Phase-1 paired table universe mismatch")

    channel_names = [f"{view}__{learner}" for view in views for learner in LEARNERS]
    if len(channel_names) != 36 or len(set(channel_names)) != 36:
        raise RuntimeError("Expected exactly 36 unique biological-view expert channels")

    input_hashes = {k: sha256_file(v) for k, v in paths.items()}
    return DataBundle(manifest, y, views, channel_names, t4_oof, paired, input_hashes)


def resolve_t4_state(root: Path, seed: int, fold: int) -> Path:
    stage = "stage4b3c_tabpfn26_v1" if seed in HISTORICAL_SEEDS else "stage4b3d_t4_5seed_v1"
    path = root / f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}/T4_STATE.npz"
    require_file(path, f"T4 inner OOF state seed={seed} fold={fold}")
    return path


def get_t4_fold(bundle: DataBundle, root: Path, seed: int, fold: int, outer_tr: np.ndarray, outer_va: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    state_path = resolve_t4_state(root, seed, fold)
    with np.load(state_path, allow_pickle=False) as z:
        inner_oof = np.asarray(z["inner_oof"], dtype=float)
        inner_done = np.asarray(z["inner_done"], dtype=np.int8)
    if inner_oof.shape != (len(outer_tr),) or inner_done.shape != (N_INNER,) or not np.all(inner_done == 1):
        raise RuntimeError(f"Incomplete T4 inner state seed={seed} fold={fold}")
    if not np.isfinite(inner_oof).all():
        raise RuntimeError(f"Non-finite T4 inner OOF seed={seed} fold={fold}")

    g = bundle.t4_oof[(bundle.t4_oof.seed.astype(int) == seed) & (bundle.t4_oof.outer_fold.astype(int) == fold)].copy()
    if len(g) != len(outer_va) or set(g.row_index.astype(int)) != set(map(int, outer_va)):
        raise RuntimeError(f"T4 outer OOF index mismatch seed={seed} fold={fold}")
    by_idx = g.set_index(g.row_index.astype(int))
    outer_prob = np.asarray([float(by_idx.loc[int(i), "probability"]) for i in outer_va], dtype=float)
    outer_label = np.asarray([int(by_idx.loc[int(i), "label"]) for i in outer_va], dtype=np.int8)
    outer_rowid = np.asarray([str(by_idx.loc[int(i), "row_id"]) for i in outer_va], dtype=str)
    if not np.array_equal(outer_label, bundle.y[outer_va]):
        raise RuntimeError("T4 outer labels differ from manifest")
    if not np.array_equal(outer_rowid, bundle.manifest.iloc[outer_va].row_id.astype(str).to_numpy()):
        raise RuntimeError("T4 outer row IDs differ from manifest")

    d1, _ = target_choose_threshold(bundle.y[outer_tr], inner_oof, TARGET_PRIOR)
    row = bundle.phase1_paired[(bundle.phase1_paired.seed.astype(int) == seed) & (bundle.phase1_paired.outer_fold.astype(int) == fold)]
    if len(row) != 1:
        raise RuntimeError("Missing Phase-1 D1 fold record")
    frozen = float(row.iloc[0]["D1_threshold"])
    if not math.isclose(d1, frozen, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f"D1 threshold drift seed={seed} fold={fold}: {d1} != {frozen}")
    return inner_oof, outer_prob, frozen


def channel_paths(fold_dir: Path, channel: str) -> tuple[Path, Path]:
    safe = channel.replace("/", "_")
    d = fold_dir / "channels"
    return d / f"{safe}.json", d / f"{safe}.npz"


def channel_fingerprint(lock: dict, seed: int, fold: int, channel: str, outer_tr: np.ndarray, outer_va: np.ndarray, input_hashes: Mapping[str, str]) -> str:
    payload = {
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "seed": int(seed), "fold": int(fold), "channel": channel,
        "outer_train_index_sha256": index_hash(outer_tr),
        "outer_val_index_sha256": index_hash(outer_va),
        "input_hashes": dict(sorted(input_hashes.items())),
    }
    return canonical_hash(payload)


def load_or_init_channel_state(
    fold_dir: Path,
    lock: dict,
    seed: int,
    fold: int,
    channel: str,
    outer_tr: np.ndarray,
    outer_va: np.ndarray,
    input_hashes: Mapping[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict]:
    js, npz = channel_paths(fold_dir, channel)
    fp = channel_fingerprint(lock, seed, fold, channel, outer_tr, outer_va, input_hashes)
    if js.exists() or npz.exists():
        if not npz.exists():
            raise RuntimeError(f"Readable JSON exists without authoritative NPZ channel state: {channel}")
        # The NPZ is the single atomic source of truth. The JSON is a readable
        # mirror. This makes a power loss between NPZ and JSON writes resumable:
        # the mirror can be regenerated from the self-contained NPZ metadata.
        with np.load(npz, allow_pickle=False) as z:
            oof = np.asarray(z["inner_oof"], dtype=float)
            done = np.asarray(z["inner_done"], dtype=np.int8)
            outer_prob = np.asarray(z["outer_prob"], dtype=float)
            outer_done = int(np.asarray(z["outer_done"]).item())
            if "meta_json" not in z.files:
                raise RuntimeError(f"Legacy/incomplete channel NPZ lacks embedded metadata: {channel}")
            meta = json.loads(str(np.asarray(z["meta_json"]).item()))
        if meta.get("fingerprint") != fp or meta.get("status") not in {"IN_PROGRESS", "COMPLETE"}:
            raise RuntimeError(f"Incompatible channel checkpoint: {channel}")
        if oof.shape != (len(outer_tr),) or done.shape != (N_INNER,) or outer_prob.shape != (len(outer_va),):
            raise RuntimeError(f"Channel checkpoint shape mismatch: {channel}")
        complete = bool(np.all(done == 1) and outer_done == 1 and np.isfinite(oof).all() and np.isfinite(outer_prob).all())
        if (meta.get("status") == "COMPLETE") != complete:
            raise RuntimeError(f"Channel checkpoint status/content mismatch: {channel}")
        if np.any((done != 0) & (done != 1)) or outer_done not in {0, 1}:
            raise RuntimeError(f"Invalid completion flags in channel checkpoint: {channel}")
        if outer_done == 1 and not np.isfinite(outer_prob).all():
            raise RuntimeError(f"Completed outer prediction contains non-finite values: {channel}")
        # Repair a missing/stale readable mirror from the authoritative NPZ; this
        # does not alter predictions or scientific state.
        npz_sha = sha256_file(npz)
        mirror = dict(meta)
        mirror["state_npz_sha256"] = npz_sha
        rewrite_mirror = True
        if js.exists():
            try:
                existing = json.loads(js.read_text(encoding="utf-8"))
                rewrite_mirror = not (existing.get("state_npz_sha256") == npz_sha and existing.get("fingerprint") == fp)
            except Exception:
                rewrite_mirror = True
        if rewrite_mirror:
            atomic_json(js, mirror)
        return oof, done, outer_prob, outer_done, meta

    oof = np.full(len(outer_tr), np.nan, dtype=np.float64)
    done = np.zeros(N_INNER, dtype=np.int8)
    outer_prob = np.full(len(outer_va), np.nan, dtype=np.float64)
    outer_done = 0
    meta = {
        "stage": STAGE,
        "version": VERSION,
        "status": "IN_PROGRESS",
        "fingerprint": fp,
        "seed": int(seed), "outer_fold": int(fold), "channel": channel,
        "inner_meta": [],
    }
    return oof, done, outer_prob, outer_done, meta


def save_channel_state(
    fold_dir: Path,
    channel: str,
    oof: np.ndarray,
    done: np.ndarray,
    outer_prob: np.ndarray,
    outer_done: int,
    meta: dict,
) -> None:
    js, npz = channel_paths(fold_dir, channel)
    complete = bool(np.all(done == 1) and int(outer_done) == 1 and np.isfinite(oof).all() and np.isfinite(outer_prob).all())
    meta = dict(meta)
    meta["status"] = "COMPLETE" if complete else "IN_PROGRESS"
    meta["inner_done"] = [int(x) for x in done]
    meta["outer_done"] = int(outer_done)
    # NPZ is authoritative and embeds all metadata required to validate/resume.
    # JSON is written second as a readable mirror and may be safely regenerated.
    meta_for_npz = dict(meta)
    atomic_npz(
        npz, inner_oof=oof, inner_done=done, outer_prob=outer_prob,
        outer_done=np.asarray(outer_done, dtype=np.int8),
        meta_json=np.asarray(json.dumps(meta_for_npz, sort_keys=True, allow_nan=False), dtype=str),
    )
    mirror = dict(meta)
    mirror["state_npz_sha256"] = sha256_file(npz)
    atomic_json(js, mirror)


def fit_channel(
    X_view: np.ndarray,
    y: np.ndarray,
    outer_tr: np.ndarray,
    outer_va: np.ndarray,
    seed: int,
    fold: int,
    view_name: str,
    learner: str,
    fold_dir: Path,
    lock: dict,
    input_hashes: Mapping[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    channel = f"{view_name}__{learner}"
    oof, done, outer_prob, outer_done, meta = load_or_init_channel_state(
        fold_dir, lock, seed, fold, channel, outer_tr, outer_va, input_hashes
    )
    y_outer = y[outer_tr]
    inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed + fold * 10000 + 17)
    splits = list(inner.split(np.zeros(len(y_outer)), y_outer))

    for inner_fold, (tr_local, va_local) in enumerate(splits, start=1):
        if done[inner_fold - 1] == 1:
            if not np.isfinite(oof[va_local]).all():
                raise RuntimeError(f"Done inner channel has NaNs: {channel} fold={inner_fold}")
            continue
        tr_global = outer_tr[tr_local]
        va_global = outer_tr[va_local]
        model_seed = stable_seed(seed, fold, inner_fold, VIEW_INDEX[view_name], LEARNERS.index(learner), 6101)
        perm = deterministic_permutation(len(tr_global), stable_seed(model_seed, 77))
        Xtr = np.asarray(X_view[tr_global], dtype=np.float64)[perm]
        ytr = y[tr_global][perm]
        Xva = np.asarray(X_view[va_global], dtype=np.float64)
        model = make_base_model(learner, model_seed)
        print(f"      {channel:<24s} inner {inner_fold}/{N_INNER} fit train={len(tr_global)} val={len(va_global)} dim={Xtr.shape[1]}", flush=True)
        model = fit_model_checked(model, Xtr, ytr)
        p = predict_positive(model, Xva)
        oof[va_local] = p
        done[inner_fold - 1] = 1
        meta["inner_meta"] = [m for m in meta.get("inner_meta", []) if int(m.get("inner_fold", -1)) != inner_fold]
        meta["inner_meta"].append({
            "inner_fold": inner_fold,
            "train_index_sha256": index_hash(tr_global),
            "val_index_sha256": index_hash(va_global),
            "model_seed": int(model_seed),
            "train_rows": int(len(tr_global)),
            "val_rows": int(len(va_global)),
            "dimension": int(Xtr.shape[1]),
        })
        meta["inner_meta"] = sorted(meta["inner_meta"], key=lambda x: int(x["inner_fold"]))
        save_channel_state(fold_dir, channel, oof, done, outer_prob, outer_done, meta)
        check_pause()

    if not np.isfinite(oof).all() or not np.all(done == 1):
        raise RuntimeError(f"Channel OOF incomplete after inner loop: {channel}")

    if not outer_done:
        model_seed = stable_seed(seed, fold, VIEW_INDEX[view_name], LEARNERS.index(learner), 7101)
        perm = deterministic_permutation(len(outer_tr), stable_seed(model_seed, 88))
        Xtr = np.asarray(X_view[outer_tr], dtype=np.float64)[perm]
        ytr = y[outer_tr][perm]
        Xva = np.asarray(X_view[outer_va], dtype=np.float64)
        model = make_base_model(learner, model_seed)
        print(f"      {channel:<24s} OUTER fit train={len(outer_tr)} val={len(outer_va)} dim={Xtr.shape[1]}", flush=True)
        model = fit_model_checked(model, Xtr, ytr)
        outer_prob[:] = predict_positive(model, Xva)
        outer_done = 1
        meta["outer_meta"] = {
            "train_index_sha256": index_hash(outer_tr),
            "val_index_sha256": index_hash(outer_va),
            "model_seed": int(model_seed),
            "train_rows": int(len(outer_tr)),
            "val_rows": int(len(outer_va)),
            "dimension": int(Xtr.shape[1]),
        }
        save_channel_state(fold_dir, channel, oof, done, outer_prob, outer_done, meta)
        check_pause()

    return oof, outer_prob


def crossfit_sparse_meta(X_oof: np.ndarray, y_outer: np.ndarray, seed: int, fold: int, layer_code: int) -> tuple[np.ndarray, Pipeline]:
    cv = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=stable_seed(seed, fold, layer_code, 8101))
    pred = np.full(len(y_outer), np.nan, dtype=np.float64)
    for j, (tr, va) in enumerate(cv.split(np.zeros(len(y_outer)), y_outer), start=1):
        model_seed = stable_seed(seed, fold, layer_code, j, 8201)
        model = make_sparse_meta(model_seed)
        model = fit_model_checked(
            model, X_oof[tr], y_outer[tr],
            context={"seed": int(seed), "outer_fold": int(fold), "meta_layer": int(layer_code), "meta_inner_fold": int(j), "role": "crossfit"},
        )
        pred[va] = predict_positive(model, X_oof[va])
        check_pause()
    if not np.isfinite(pred).all():
        raise RuntimeError("Meta cross-fit left non-finite predictions")
    final_seed = stable_seed(seed, fold, layer_code, 9901)
    final_model = make_sparse_meta(final_seed)
    final_model = fit_model_checked(
        final_model, X_oof, y_outer,
        context={"seed": int(seed), "outer_fold": int(fold), "meta_layer": int(layer_code), "role": "final_outer_train"},
    )
    check_pause()
    return pred, final_model


def final_fold_paths(fold_dir: Path) -> tuple[Path, Path]:
    return fold_dir / "FOLD_FINAL.json", fold_dir / "FOLD_FINAL.npz"


def fold_fingerprint(lock: dict, seed: int, fold: int, outer_tr: np.ndarray, outer_va: np.ndarray, input_hashes: Mapping[str, str]) -> str:
    return canonical_hash({
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "seed": seed, "fold": fold,
        "outer_train_index_sha256": index_hash(outer_tr),
        "outer_val_index_sha256": index_hash(outer_va),
        "input_hashes": dict(sorted(input_hashes.items())),
    })


def load_valid_final(fold_dir: Path, expected_fp: str) -> bool:
    js, npz = final_fold_paths(fold_dir)
    if not (js.exists() and npz.exists()):
        return False
    obj = json.loads(js.read_text(encoding="utf-8"))
    if obj.get("status") != "PASS" or obj.get("fingerprint") != expected_fp:
        raise RuntimeError(f"Incompatible completed fold checkpoint: {fold_dir}")
    if obj.get("final_npz_sha256") != sha256_file(npz):
        raise RuntimeError(f"Completed fold NPZ hash mismatch: {fold_dir}")
    return True


def evaluate_fold(bundle: DataBundle, root: Path, lock: dict, seed: int, fold: int, outer_tr: np.ndarray, outer_va: np.ndarray, result_root: Path) -> dict:
    fold_dir = result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}"
    fp = fold_fingerprint(lock, seed, fold, outer_tr, outer_va, bundle.input_hashes)
    if load_valid_final(fold_dir, fp):
        print(f"  REUSE completed seed={seed} fold={fold}", flush=True)
        return json.loads(final_fold_paths(fold_dir)[0].read_text(encoding="utf-8"))

    t4_inner, t4_outer, p0_threshold = get_t4_fold(bundle, root, seed, fold, outer_tr, outer_va)
    convergence_event_start = len(CONVERGENCE_AUDIT_EVENTS)
    y_outer = bundle.y[outer_tr]
    y_val = bundle.y[outer_va]

    base_oof_cols: List[np.ndarray] = []
    base_outer_cols: List[np.ndarray] = []
    for view_name, X_view in bundle.views.items():
        print(f"    VIEW {view_name} dim={X_view.shape[1]}", flush=True)
        for learner in LEARNERS:
            oof, outer = fit_channel(
                X_view, bundle.y, outer_tr, outer_va, seed, fold,
                view_name, learner, fold_dir, lock, bundle.input_hashes,
            )
            base_oof_cols.append(oof)
            base_outer_cols.append(outer)

    base_oof = np.column_stack(base_oof_cols).astype(np.float64)
    base_outer = np.column_stack(base_outer_cols).astype(np.float64)
    if base_oof.shape != (len(outer_tr), 36) or base_outer.shape != (len(outer_va), 36):
        raise RuntimeError("Base probability representation shape mismatch")
    if not np.isfinite(base_oof).all() or not np.isfinite(base_outer).all():
        raise RuntimeError("Base probability representation contains non-finite values")

    # P1: cross-fitted biological-view meta-expert.
    p1_meta_oof, p1_final_model = crossfit_sparse_meta(base_oof, y_outer, seed, fold, 1)
    p1_outer = predict_positive(p1_final_model, base_outer)
    p1_threshold, p1_inner_meta = target_choose_threshold(y_outer, p1_meta_oof, TARGET_PRIOR)

    # P2: sparse late stack using only row-wise out-of-sample T4 and P1 features.
    p2_train_X = np.column_stack([t4_inner, p1_meta_oof])
    p2_outer_X = np.column_stack([t4_outer, p1_outer])
    p2_meta_oof, p2_final_model = crossfit_sparse_meta(p2_train_X, y_outer, seed, fold, 2)
    p2_outer = predict_positive(p2_final_model, p2_outer_X)
    p2_threshold, p2_inner_meta = target_choose_threshold(y_outer, p2_meta_oof, TARGET_PRIOR)

    metrics = {
        "P0": metric_record(y_val, t4_outer, p0_threshold),
        "P1": metric_record(y_val, p1_outer, p1_threshold),
        "P2": metric_record(y_val, p2_outer, p2_threshold),
    }

    p1_clf = p1_final_model.named_steps["clf"]
    p2_clf = p2_final_model.named_steps["clf"]
    p1_coef = np.asarray(p1_clf.coef_[0], dtype=np.float64)
    p2_coef = np.asarray(p2_clf.coef_[0], dtype=np.float64)
    if p1_coef.shape != (36,) or p2_coef.shape != (2,):
        raise RuntimeError("Meta coefficient shape mismatch")

    # Per-channel outer ranking metrics are threshold-free diagnostics only.
    channel_metrics = []
    for j, channel in enumerate(bundle.channel_names):
        channel_metrics.append({
            "channel": channel,
            "auroc": float(roc_auc_score(y_val, base_outer[:, j])),
            "auprc": float(average_precision_score(y_val, base_outer[:, j])),
            "target_auprc": target_average_precision(y_val, base_outer[:, j], TARGET_PRIOR),
        })

    final_obj = {
        "stage": STAGE,
        "version": VERSION,
        "runner_revision": RUNNER_REVISION,
        "status": "PASS",
        "fingerprint": fp,
        "seed": int(seed),
        "outer_fold": int(fold),
        "outer_train_rows": int(len(outer_tr)),
        "outer_val_rows": int(len(outer_va)),
        "outer_train_index_sha256": index_hash(outer_tr),
        "outer_val_index_sha256": index_hash(outer_va),
        "target_prior": TARGET_PRIOR,
        "channel_count": 36,
        "channel_names": bundle.channel_names,
        "P0_phase1_frozen_threshold": float(p0_threshold),
        "P1_inner_threshold_meta": p1_inner_meta,
        "P2_inner_threshold_meta": p2_inner_meta,
        "metrics": metrics,
        "P1_nonzero_coefficients": int(np.count_nonzero(np.abs(p1_coef) > 1e-12)),
        "P2_nonzero_coefficients": int(np.count_nonzero(np.abs(p2_coef) > 1e-12)),
        "channel_outer_metrics": channel_metrics,
        "technical_convergence_events": CONVERGENCE_AUDIT_EVENTS[convergence_event_start:],
        "protected_test_loaded": False,
    }

    js, npz = final_fold_paths(fold_dir)
    atomic_npz(
        npz,
        outer_train_index=np.asarray(outer_tr, dtype=np.int64),
        outer_val_index=np.asarray(outer_va, dtype=np.int64),
        y_outer_train=np.asarray(y_outer, dtype=np.int8),
        y_outer_val=np.asarray(y_val, dtype=np.int8),
        base_oof=base_oof.astype(np.float32),
        base_outer=base_outer.astype(np.float32),
        t4_inner_oof=np.asarray(t4_inner, dtype=np.float32),
        t4_outer_prob=np.asarray(t4_outer, dtype=np.float32),
        p1_meta_oof=np.asarray(p1_meta_oof, dtype=np.float32),
        p1_outer_prob=np.asarray(p1_outer, dtype=np.float32),
        p2_meta_oof=np.asarray(p2_meta_oof, dtype=np.float32),
        p2_outer_prob=np.asarray(p2_outer, dtype=np.float32),
        thresholds=np.asarray([p0_threshold, p1_threshold, p2_threshold], dtype=np.float64),
        p1_coef=p1_coef,
        p1_intercept=np.asarray(p1_clf.intercept_, dtype=np.float64),
        p2_coef=p2_coef,
        p2_intercept=np.asarray(p2_clf.intercept_, dtype=np.float64),
        channel_names=np.asarray(bundle.channel_names, dtype=str),
    )
    final_obj["final_npz_sha256"] = sha256_file(npz)
    atomic_json(js, final_obj)
    return final_obj


def all_expected_final_paths(result_root: Path) -> List[Tuple[int, int, Path, Path]]:
    out = []
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            d = result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}"
            js, npz = final_fold_paths(d)
            out.append((seed, fold, js, npz))
    return out


def aggregate(bundle: DataBundle, root: Path, lock: dict, result_root: Path, audit_root: Path) -> tuple[bool, dict | None]:
    expected = all_expected_final_paths(result_root)
    complete = [(s, f, js, npz) for s, f, js, npz in expected if js.is_file() and npz.is_file()]
    if len(complete) != 25:
        print(f"\nPARTIAL STAGE: completed outer folds {len(complete)}/25. No promotion decision is permitted yet.")
        return False, None

    fold_rows = []
    oof_rows = []
    coef_rows = []
    channel_rows = []
    all_convergence_events = []
    seen_seed_row = set()

    for seed, fold, js, npz in complete:
        obj = json.loads(js.read_text(encoding="utf-8"))
        all_convergence_events.extend(obj.get("technical_convergence_events", []))
        if obj.get("status") != "PASS" or obj.get("final_npz_sha256") != sha256_file(npz):
            raise RuntimeError(f"Final fold integrity failure seed={seed} fold={fold}")
        with np.load(npz, allow_pickle=False) as z:
            va_idx = np.asarray(z["outer_val_index"], dtype=np.int64)
            y_val = np.asarray(z["y_outer_val"], dtype=np.int8)
            probs = {
                "P0": np.asarray(z["t4_outer_prob"], dtype=float),
                "P1": np.asarray(z["p1_outer_prob"], dtype=float),
                "P2": np.asarray(z["p2_outer_prob"], dtype=float),
            }
            thresholds = np.asarray(z["thresholds"], dtype=float)
            p1_coef = np.asarray(z["p1_coef"], dtype=float)
            p2_coef = np.asarray(z["p2_coef"], dtype=float)
            channels = [str(x) for x in z["channel_names"].tolist()]
            base_outer = np.asarray(z["base_outer"], dtype=float)

        if not np.array_equal(y_val, bundle.y[va_idx]):
            raise RuntimeError("Aggregated fold label mismatch")
        for idx in va_idx:
            key = (seed, int(idx))
            if key in seen_seed_row:
                raise RuntimeError(f"Duplicate outer OOF row across folds: {key}")
            seen_seed_row.add(key)

        wide = {"seed": seed, "outer_fold": fold, "outer_val_rows": len(va_idx)}
        for bi, branch in enumerate(["P0", "P1", "P2"]):
            m = metric_record(y_val, probs[branch], float(thresholds[bi]))
            for k, v in m.items():
                wide[f"{branch}_{k}"] = v
            for local, gidx in enumerate(va_idx):
                oof_rows.append({
                    "seed": seed, "outer_fold": fold, "row_index": int(gidx),
                    "row_id": str(bundle.manifest.iloc[gidx].row_id),
                    "label": int(y_val[local]), "branch": branch,
                    "probability": float(probs[branch][local]),
                    "threshold": float(thresholds[bi]),
                    "pred_label": int(probs[branch][local] >= thresholds[bi]),
                })
        for branch in ["P1", "P2"]:
            for metric in ["target_mcc", "auroc", "auprc", "target_auprc", "balanced_accuracy", "sensitivity", "specificity", "class_balanced_brier"]:
                wide[f"delta_{metric}_{branch}_minus_P0"] = wide[f"{branch}_{metric}"] - wide[f"P0_{metric}"]
        fold_rows.append(wide)

        for j, ch in enumerate(channels):
            coef_rows.append({
                "seed": seed, "outer_fold": fold, "layer": "P1", "feature": ch,
                "coefficient": float(p1_coef[j]), "nonzero": int(abs(p1_coef[j]) > 1e-12),
            })
            channel_rows.append({
                "seed": seed, "outer_fold": fold, "channel": ch,
                "auroc": float(roc_auc_score(y_val, base_outer[:, j])),
                "auprc": float(average_precision_score(y_val, base_outer[:, j])),
                "target_auprc": target_average_precision(y_val, base_outer[:, j], TARGET_PRIOR),
            })
        for j, name in enumerate(["T4_probability", "BioView_P1_probability"]):
            coef_rows.append({
                "seed": seed, "outer_fold": fold, "layer": "P2", "feature": name,
                "coefficient": float(p2_coef[j]), "nonzero": int(abs(p2_coef[j]) > 1e-12),
            })

    if len(seen_seed_row) != EXPECTED_OOF:
        raise RuntimeError(f"Expected {EXPECTED_OOF} unique seed/row OOF assignments, found {len(seen_seed_row)}")

    fold_df = pd.DataFrame(fold_rows).sort_values(["seed", "outer_fold"]).reset_index(drop=True)
    oof_df = pd.DataFrame(oof_rows).sort_values(["branch", "seed", "row_index"]).reset_index(drop=True)
    coef_df = pd.DataFrame(coef_rows).sort_values(["layer", "feature", "seed", "outer_fold"]).reset_index(drop=True)
    channel_df = pd.DataFrame(channel_rows).sort_values(["channel", "seed", "outer_fold"]).reset_index(drop=True)

    result_root.mkdir(parents=True, exist_ok=True)
    atomic_csv(result_root / "TABLE_ATTEMPT5_BIOVIEW_PAIRED_OUTER.csv", fold_df)
    atomic_csv(result_root / "ATTEMPT5_BIOVIEW_OOF_PREDICTIONS.csv", oof_df)
    atomic_csv(result_root / "ATTEMPT5_BIOVIEW_META_COEFFICIENTS.csv", coef_df)
    atomic_csv(result_root / "ATTEMPT5_BIOVIEW_CHANNEL_OUTER_METRICS.csv", channel_df)

    branch_summary_rows = []
    for branch in ["P0", "P1", "P2"]:
        row = {"branch": branch, "outer_fold_evaluations": 25}
        for metric in [
            "source_mcc", "target_mcc", "auroc", "auprc", "target_auprc", "balanced_accuracy",
            "sensitivity", "specificity", "precision", "target_precision", "f1", "brier",
            "positive_brier", "negative_brier", "class_balanced_brier", "threshold",
        ]:
            vals = fold_df[f"{branch}_{metric}"].to_numpy(float)
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_sd"] = float(np.std(vals, ddof=1))
        branch_summary_rows.append(row)
    branch_summary = pd.DataFrame(branch_summary_rows)
    atomic_csv(result_root / "TABLE_ATTEMPT5_BIOVIEW_PRIMARY_SUMMARY.csv", branch_summary)

    seed_rows = []
    for seed in SEEDS:
        g_oof = oof_df[oof_df.seed.astype(int) == seed]
        for branch in ["P0", "P1", "P2"]:
            b = g_oof[g_oof.branch == branch].sort_values("row_index")
            if len(b) != EXPECTED_ROWS:
                raise RuntimeError(f"Seed-level pooled OOF count mismatch seed={seed} branch={branch}")
            # Fold-specific thresholds are already encoded in pred_label. Compute pooled confusion.
            yv = b.label.to_numpy(np.int8)
            pv = b.probability.to_numpy(float)
            pred = b.pred_label.to_numpy(np.int8)
            tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
            sens = tp / (tp + fn)
            spec = tn / (tn + fp)
            ttp, ttn, tfp, tfn = target_confusion_from_rates(float(sens), float(spec), TARGET_PRIOR)
            pos_b = float(np.mean((1.0 - pv[yv == 1]) ** 2))
            neg_b = float(np.mean(pv[yv == 0] ** 2))
            seed_rows.append({
                "seed": seed, "branch": branch,
                "target_mcc": mcc_from_confusion(ttp, ttn, tfp, tfn),
                "source_mcc": float(matthews_corrcoef(yv, pred)),
                "auroc": float(roc_auc_score(yv, pv)),
                "auprc": float(average_precision_score(yv, pv)),
                "target_auprc": target_average_precision(yv, pv, TARGET_PRIOR),
                "sensitivity": float(sens), "specificity": float(spec),
                "balanced_accuracy": float(0.5 * (sens + spec)),
                "positive_brier": pos_b, "negative_brier": neg_b,
                "class_balanced_brier": float(0.5 * (pos_b + neg_b)),
            })
    seed_df = pd.DataFrame(seed_rows)
    atomic_csv(result_root / "TABLE_ATTEMPT5_BIOVIEW_SEED_SUMMARY.csv", seed_df)

    channel_summary = (
        channel_df.groupby("channel", as_index=False)
        .agg(
            auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
            auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std"),
            target_auprc_mean=("target_auprc", "mean"), target_auprc_sd=("target_auprc", "std"),
        )
        .sort_values(["auroc_mean", "target_auprc_mean"], ascending=False)
        .reset_index(drop=True)
    )
    atomic_csv(result_root / "TABLE_ATTEMPT5_BIOVIEW_CHANNEL_SUMMARY.csv", channel_summary)

    coeff_summary = (
        coef_df[coef_df.layer == "P1"].groupby("feature", as_index=False)
        .agg(
            nonzero_folds=("nonzero", "sum"),
            mean_coefficient=("coefficient", "mean"),
            mean_abs_coefficient=("coefficient", lambda x: float(np.mean(np.abs(x)))),
            median_abs_coefficient=("coefficient", lambda x: float(np.median(np.abs(x)))),
        )
        .sort_values(["nonzero_folds", "mean_abs_coefficient"], ascending=False)
        .reset_index(drop=True)
    )
    atomic_csv(result_root / "TABLE_ATTEMPT5_BIOVIEW_P1_COEFFICIENT_STABILITY.csv", coeff_summary)

    p2_delta_tmcc = fold_df["delta_target_mcc_P2_minus_P0"].to_numpy(float)
    p2_wins = int(np.sum(p2_delta_tmcc > 0))
    p2_mean_delta_tmcc = float(np.mean(p2_delta_tmcc))
    seed_pivot = seed_df.pivot(index="seed", columns="branch", values="target_mcc")
    p2_seed_wins = int(np.sum((seed_pivot["P2"] - seed_pivot["P0"]).to_numpy(float) > 0))
    p2_mean_delta_auroc = float(np.mean(fold_df["delta_auroc_P2_minus_P0"].to_numpy(float)))
    p2_mean_delta_auprc = float(np.mean(fold_df["delta_auprc_P2_minus_P0"].to_numpy(float)))
    p2_mean_delta_target_auprc = float(np.mean(fold_df["delta_target_auprc_P2_minus_P0"].to_numpy(float)))

    promotion = (
        p2_mean_delta_tmcc > 0.0
        and p2_wins >= 15
        and p2_seed_wins >= 4
        and max(p2_mean_delta_auroc, p2_mean_delta_target_auprc) > 0.0
        and p2_mean_delta_auroc >= -0.002
        and p2_mean_delta_target_auprc >= -0.002
    )
    decision = "PROMOTE_P2_BIOVIEW_FUSION" if promotion else "DO_NOT_PROMOTE_BIOVIEW_FUSION"

    summary = {
        "stage": STAGE,
        "version": VERSION,
        "runner_revision": RUNNER_REVISION,
        "status": "PASS",
        "decision": decision,
        "promotion_rule": {
            "primary": "mean paired P2-P0 target-prior MCC > 0",
            "consistency": "P2 target-prior MCC wins at least 15/25 outer folds and at least 4/5 seed-level pooled OOF evaluations",
            "ranking_guardrail": "at least one of mean AUROC/target-prior AUPRC improves; neither may fall by more than 0.002",
        },
        "fold_evaluations": 25,
        "seed_evaluations": 5,
        "target_prior": TARGET_PRIOR,
        "P2_vs_P0": {
            "mean_delta_target_mcc": p2_mean_delta_tmcc,
            "target_mcc_fold_wins": p2_wins,
            "target_mcc_seed_wins": p2_seed_wins,
            "mean_delta_auroc": p2_mean_delta_auroc,
            "mean_delta_auprc": p2_mean_delta_auprc,
            "mean_delta_target_auprc": p2_mean_delta_target_auprc,
        },
        "protected_test_loaded": False,
        "interpretation_guardrail": "Development-only repeated nested/cross-fitted evidence; not a protected-test estimate.",
        "execution_lock_sha256": sha256_file(root / "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"),
        "technical_hardening_lock_sha256": (
            sha256_file(root / "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json")
            if (root / "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json").is_file()
            else None
        ),
        "technical_hardening_scope": "SAGA elastic-net meta-model warm continuation after max_iter-only convergence failure; objective/tolerance/solver/regularisation/splits/features/threshold/promotion unchanged",
        "technical_convergence_event_count": int(len(all_convergence_events)),
        "technical_convergence_events": all_convergence_events,
    }
    summary["summary_sha256"] = canonical_hash(summary)
    audit_root.mkdir(parents=True, exist_ok=True)
    atomic_json(audit_root / "ATTEMPT5_BIOVIEW_AUDIT_SUMMARY.json", summary)

    evidence_files = [
        result_root / "TABLE_ATTEMPT5_BIOVIEW_PAIRED_OUTER.csv",
        result_root / "ATTEMPT5_BIOVIEW_OOF_PREDICTIONS.csv",
        result_root / "ATTEMPT5_BIOVIEW_META_COEFFICIENTS.csv",
        result_root / "ATTEMPT5_BIOVIEW_CHANNEL_OUTER_METRICS.csv",
        result_root / "TABLE_ATTEMPT5_BIOVIEW_PRIMARY_SUMMARY.csv",
        result_root / "TABLE_ATTEMPT5_BIOVIEW_SEED_SUMMARY.csv",
        result_root / "TABLE_ATTEMPT5_BIOVIEW_CHANNEL_SUMMARY.csv",
        result_root / "TABLE_ATTEMPT5_BIOVIEW_P1_COEFFICIENT_STABILITY.csv",
        audit_root / "ATTEMPT5_BIOVIEW_AUDIT_SUMMARY.json",
    ]
    hash_rows = [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in evidence_files]
    atomic_csv(audit_root / "SHA256_ATTEMPT5_BIOVIEW_EVIDENCE.csv", pd.DataFrame(hash_rows))
    return True, summary


def parse_int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def run_self_test() -> int:
    rng = np.random.default_rng(20260826)
    n = 240
    y = np.asarray([0] * 180 + [1] * 60, dtype=np.int8)
    perm = rng.permutation(n)
    y = y[perm]
    x1 = rng.normal(size=(n, 6)) + y[:, None] * 0.5
    x2 = rng.normal(size=(n, 10)) + y[:, None] * np.linspace(0.0, 0.7, 10)
    # Inject a few NaNs to exercise constant-zero imputation.
    x2[3, 2] = np.nan
    x2[80, 5] = np.nan
    views = {"V1": x1, "V2": x2}
    channel_oof = []
    channel_outer = []
    outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=11)
    tr, va = next(iter(outer.split(np.zeros(n), y)))
    for vi, (name, X) in enumerate(views.items()):
        for li, learner in enumerate(LEARNERS):
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=13)
            oof = np.full(len(tr), np.nan)
            for j, (itr, iva) in enumerate(inner.split(np.zeros(len(tr)), y[tr]), start=1):
                model = make_base_model(learner, stable_seed(vi, li, j, 1))
                model = fit_model_checked(model, np.asarray(X[tr[itr]], float), y[tr[itr]])
                oof[iva] = predict_positive(model, np.asarray(X[tr[iva]], float))
            final = make_base_model(learner, stable_seed(vi, li, 99))
            final = fit_model_checked(final, np.asarray(X[tr], float), y[tr])
            op = predict_positive(final, np.asarray(X[va], float))
            assert np.isfinite(oof).all() and np.isfinite(op).all()
            channel_oof.append(oof)
            channel_outer.append(op)
    base_oof = np.column_stack(channel_oof)
    base_outer = np.column_stack(channel_outer)
    p1_oof, model = crossfit_sparse_meta(base_oof, y[tr], 1, 1, 1)
    p1_outer = predict_positive(model, base_outer)
    threshold, _ = target_choose_threshold(y[tr], p1_oof)
    m = metric_record(y[va], p1_outer, threshold)
    assert -1 <= m["target_mcc"] <= 1
    assert 0 <= m["target_auprc"] <= 1

    # Target-AUPRC must reduce exactly to ordinary AP when target prevalence
    # equals the empirical prevalence. This catches integration/reweighting drift.
    empirical_prior = float(np.mean(y[va]))
    ap_ref = float(average_precision_score(y[va], p1_outer))
    ap_reweighted_same = target_average_precision(y[va], p1_outer, empirical_prior)
    assert math.isclose(ap_ref, ap_reweighted_same, rel_tol=0.0, abs_tol=1e-12)

    # Exercise the second sparse cross-fit layer used by P2.
    synthetic_t4 = np.clip(0.15 + 0.65 * y[tr] + rng.normal(0, 0.18, len(tr)), 0, 1)
    p2_X = np.column_stack([synthetic_t4, p1_oof])
    p2_oof, p2_model = crossfit_sparse_meta(p2_X, y[tr], 1, 1, 2)
    assert np.isfinite(p2_oof).all() and p2_model.named_steps["clf"].coef_.shape == (1, 2)

    # Exercise the v1.0.2 warm-continuation hardening path explicitly.
    # A deliberately tiny first cap must be continued from the warned state
    # without changing the elastic-net scientific objective or tolerance.
    hard_probe = make_sparse_meta(424242)
    hard_probe.set_params(clf__max_iter=1)
    hard_probe = fit_model_checked(hard_probe, base_oof, y[tr])
    assert hard_probe.named_steps["clf"].solver == "saga"
    assert hard_probe.named_steps["clf"].tol == 1e-5
    assert hard_probe.named_steps["clf"].max_iter >= 50000
    assert hard_probe.named_steps["clf"].warm_start is True
    assert any(e.get("status") == "CONVERGED" for e in CONVERGENCE_AUDIT_EVENTS)

    # Stable seeds are unique across all 12 locked views for one representative fit.
    seed_probe = [stable_seed(101, 1, 1, VIEW_INDEX[v], 0, 6101) for v in VIEW_INDEX]
    assert len(seed_probe) == len(set(seed_probe)) == 12

    # Exercise single-file-authoritative checkpoint recovery: if power is lost
    # after the atomic NPZ state is written but before the readable JSON mirror,
    # resume must regenerate the mirror without losing completed fit state.
    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        fake_lock = {"lock_payload_sha256": "selftest"}
        otr = np.arange(20, dtype=np.int64)
        ova = np.arange(20, 25, dtype=np.int64)
        ih = {"synthetic": "hash"}
        coof, cdone, cop, cod, cmeta = load_or_init_channel_state(
            cdir, fake_lock, 101, 1, "BioCore13__LR", otr, ova, ih
        )
        coof[:7] = 0.2
        cdone[0] = 1
        cmeta["inner_meta"] = [{"inner_fold": 1}]
        save_channel_state(cdir, "BioCore13__LR", coof, cdone, cop, cod, cmeta)
        cjs, _cnpz = channel_paths(cdir, "BioCore13__LR")
        cjs.unlink()
        coof2, cdone2, _cop2, _cod2, _cmeta2 = load_or_init_channel_state(
            cdir, fake_lock, 101, 1, "BioCore13__LR", otr, ova, ih
        )
        assert cjs.is_file() and cdone2.tolist() == [1, 0, 0] and np.allclose(coof2[:7], 0.2)

    print("ATTEMPT5 BIOVIEW SELF-TEST: PASS")
    print(f"Synthetic channels : {base_oof.shape[1]}")
    print(f"Synthetic target MCC: {m['target_mcc']:.4f}")
    print("Target-AUPRC identity: PASS")
    print("P2 meta-cross-fit     : PASS")
    print("Warm continuation      : PASS")
    print("View-seed uniqueness  : PASS")
    print("Checkpoint recovery    : PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--seeds", type=str, default=",".join(map(str, SEEDS)), help="Execution subset only; final decision requires all five locked seeds")
    ap.add_argument("--outer-folds", type=str, default="1,2,3,4,5", help="Execution subset only; final decision requires all five folds")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    root = args.root.expanduser().resolve()
    runner_path = Path(__file__).resolve()
    lock = load_lock(root, runner_path)
    verify_locked_inputs(root, lock)
    verify_locked_t4_states(root, lock)
    bundle = load_data(root)

    seeds = parse_int_list(args.seeds)
    folds = parse_int_list(args.outer_folds)
    if not seeds or not set(seeds).issubset(set(SEEDS)):
        raise ValueError(f"--seeds must be a non-empty subset of {SEEDS}")
    if not folds or not set(folds).issubset({1, 2, 3, 4, 5}):
        raise ValueError("--outer-folds must be a non-empty subset of {1,2,3,4,5}")

    result_root = root / "results/attempt5_bioview_expert_repr_v1"
    audit_root = root / "audits/attempt5_bioview_expert_repr_v1"

    # Full split integrity and Phase-1 D1 re-derivation preflight across all 25 folds.
    for seed in SEEDS:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        splits = list(outer.split(np.zeros(EXPECTED_ROWS), bundle.y))
        for fold, (tr, va) in enumerate(splits, start=1):
            get_t4_fold(bundle, root, seed, fold, tr, va)

    print("=" * 118)
    print("ATTEMPT-5 PHASE 2 — CROSS-FITTED BIOLOGICAL-VIEW EXPERT REPRESENTATION")
    print("=" * 118)
    print(f"Project root          : {root}")
    print(f"Development rows      : {EXPECTED_ROWS} ({EXPECTED_POS}+ / {EXPECTED_NEG}-)")
    print(f"Biological views      : {len(bundle.views)}")
    print(f"View-model channels   : {len(bundle.channel_names)}")
    print(f"Locked seed universe  : {SEEDS}")
    print(f"Requested seeds       : {seeds}")
    print(f"Requested outer folds : {folds}")
    print(f"Target prior          : {TARGET_PRIOR:.2f}")
    print("Protected benchmark   : NOT ACCESSED")
    print("Pause/resume          : ENABLED (durable per-channel checkpoints)")
    print("Preflight             : PASS")

    if args.preflight_only:
        print("ATTEMPT5 BIOVIEW PREFLIGHT: PASS")
        return 0

    signal.signal(signal.SIGINT, request_safe_stop)
    signal.signal(signal.SIGTERM, request_safe_stop)

    tasks = []
    split_cache = {}
    for seed in seeds:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        splits = list(outer.split(np.zeros(EXPECTED_ROWS), bundle.y))
        split_cache[seed] = splits
        for fold in folds:
            tasks.append((seed, fold, splits[fold - 1][0], splits[fold - 1][1]))

    started = time.time()
    durations: List[float] = []
    try:
        for task_i, (seed, fold, tr, va) in enumerate(tasks, start=1):
            fold_dir = result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}"
            fp = fold_fingerprint(lock, seed, fold, tr, va, bundle.input_hashes)
            if load_valid_final(fold_dir, fp):
                print(f"[{task_i:02d}/{len(tasks):02d}] REUSE seed={seed} fold={fold}")
                continue
            t0 = time.time()
            print("\n" + "-" * 118)
            print(f"[{task_i:02d}/{len(tasks):02d}] SEED {seed} | OUTER FOLD {fold}/{N_OUTER} | train={len(tr)} val={len(va)}")
            print("-" * 118)
            obj = evaluate_fold(bundle, root, lock, seed, fold, tr, va, result_root)
            elapsed = time.time() - t0
            durations.append(elapsed)
            m = obj["metrics"]
            print(
                f"PASS seed={seed} fold={fold} | "
                f"P0 targetMCC={m['P0']['target_mcc']:.4f} | "
                f"P1={m['P1']['target_mcc']:.4f} | P2={m['P2']['target_mcc']:.4f} | fold-time={hms(elapsed)}"
            )
            if durations:
                remaining = len(tasks) - task_i
                print(f"GLOBAL elapsed={hms(time.time()-started)} | mean-new-fold={hms(float(np.mean(durations)))} | rough ETA={hms(remaining * float(np.mean(durations)))}")
            check_pause()
    except SafePause:
        print("\nSAFE PAUSE COMPLETE")
        print("All completed base-model and fold checkpoints are durable.")
        print("Rerun the identical command to resume from the first unfinished model fit.")
        return 130
    except KeyboardInterrupt:
        print("\nEMERGENCY INTERRUPT: the currently running fit may need to be repeated; all earlier checkpoints remain intact.", file=sys.stderr)
        return 130

    complete, summary = aggregate(bundle, root, lock, result_root, audit_root)
    if not complete:
        print("Rerun with the remaining locked seeds/folds. Partial results must not drive design changes.")
        return 0

    print("\n" + "=" * 118)
    print("ATTEMPT5 BIOVIEW EXPERT REPRESENTATION: PASS")
    print("=" * 118)
    print(f"Decision              : {summary['decision']}")
    print(f"P2-P0 target MCC delta: {summary['P2_vs_P0']['mean_delta_target_mcc']:+.6f}")
    print(f"P2 target MCC folds   : {summary['P2_vs_P0']['target_mcc_fold_wins']}/25")
    print(f"P2 target MCC seeds   : {summary['P2_vs_P0']['target_mcc_seed_wins']}/5")
    print(f"P2-P0 AUROC delta     : {summary['P2_vs_P0']['mean_delta_auroc']:+.6f}")
    print(f"P2-P0 source AUPRC Δ  : {summary['P2_vs_P0']['mean_delta_auprc']:+.6f}")
    print(f"P2-P0 target AUPRC Δ  : {summary['P2_vs_P0']['mean_delta_target_auprc']:+.6f}")
    print("Protected benchmark   : NOT ACCESSED")
    print(f"Results                : {result_root}")
    print(f"Audit                  : {audit_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
