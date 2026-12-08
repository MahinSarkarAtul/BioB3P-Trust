#!/usr/bin/env python3
"""
BioB3P-Trust Attempt 5 — T4 target-prior decision audit v1.0.

NO MODEL TRAINING. NO PROTECTED BENCHMARK ACCESS.

For each of the 25 historical T4 outer folds this runner:
  1) reconstructs the exact outer split from the historical labels/seeds;
  2) verifies the stored inner OOF state and reproduces the historical D0 threshold;
  3) selects D1 only from that fold's inner OOF scores by maximizing MCC under
     target positive prior = 0.50 using score-derived threshold boundaries;
  4) applies D0 and D1 to the untouched historical outer-fold probabilities;
  5) creates paired fold and pooled-seed evidence.

This audit changes no probabilities. AUROC/AUPRC/Brier are therefore identical
between D0 and D1 within a fold; only the decision operating point changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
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

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"
LOCK_REL = Path("locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json")
RESULT_REL = Path("results/attempt5_t4_target_prior_v1")
AUDIT_REL = Path("audits/attempt5_t4_target_prior_v1")
REPORT_REL = Path("reports/attempt5_t4_target_prior_v1")

SEEDS = [101, 202, 303, 404, 505]
HISTORICAL_SEEDS = {101, 202, 303}
N_OUTER = 5
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_OOF = EXPECTED_ROWS * len(SEEDS)
TARGET_PRIOR = 0.50
OLD_GRID = np.linspace(0.05, 0.95, 181)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(obj: dict) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def index_hash(idx: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def verify_lock(root: Path) -> dict:
    path = root / LOCK_REL
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Attempt5 decision lock: {path}\n"
            "Run code/40_attempt5_lock_t4_target_prior_v1.py first."
        )
    obj = json.loads(path.read_text(encoding="utf-8"))
    stored = obj.get("execution_lock_sha256")
    body = dict(obj)
    body.pop("execution_lock_sha256", None)
    if stored != canonical_hash(body):
        raise RuntimeError("Attempt5 decision lock self-hash mismatch")
    if obj.get("status") != "LOCKED_BEFORE_OFFICIAL_TARGET_PRIOR_AUDIT":
        raise RuntimeError("Attempt5 decision lock status is not authoritative")
    if float(obj["comparison"]["D1"]["target_positive_prior"]) != TARGET_PRIOR:
        raise RuntimeError("Target prior changed")

    for rel, expected in obj.get("artifact_sha256", {}).items():
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Locked artifact missing: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Locked artifact changed: {rel}\nexpected={expected}\nactual={actual}")
    return obj


def state_base(root: Path, seed: int, fold: int) -> Path:
    stage = "stage4b3c_tabpfn26_v1" if seed in HISTORICAL_SEEDS else "stage4b3d_t4_5seed_v1"
    return root / f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}"


def old_choose_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best = None
    for t in OLD_GRID:
        pred = (prob >= t).astype(np.int8)
        mcc = float(matthews_corrcoef(y_true, pred))
        key = (mcc, -abs(float(t) - 0.5), -float(t))
        if best is None or key > best[0]:
            best = (key, float(t))
    if best is None:
        raise RuntimeError("Historical threshold selection failed")
    return float(best[1])


def target_confusion_from_rates(sensitivity: float, specificity: float, prior: float) -> tuple[float, float, float, float]:
    if not (0.0 < prior < 1.0):
        raise ValueError("Target prior must be in (0,1)")
    tp = prior * sensitivity
    fn = prior * (1.0 - sensitivity)
    tn = (1.0 - prior) * specificity
    fp = (1.0 - prior) * (1.0 - specificity)
    return tp, tn, fp, fn


def mcc_from_confusion(tp: float, tn: float, fp: float, fn: float) -> float:
    num = tp * tn - fp * fn
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(num / den) if den > 0 else 0.0


def target_prior_metrics_from_counts(tp: int, tn: int, fp: int, fn: int, prior: float = TARGET_PRIOR) -> dict:
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    ttp, ttn, tfp, tfn = target_confusion_from_rates(sensitivity, specificity, prior)
    precision = ttp / (ttp + tfp) if (ttp + tfp) else float("nan")
    npv = ttn / (ttn + tfn) if (ttn + tfn) else float("nan")
    accuracy = ttp + ttn
    return {
        "target_prior": float(prior),
        "target_mcc": mcc_from_confusion(ttp, ttn, tfp, tfn),
        "target_accuracy": float(accuracy),
        "target_precision": float(precision),
        "target_npv": float(npv),
        "target_tp_prop": float(ttp),
        "target_tn_prop": float(ttn),
        "target_fp_prop": float(tfp),
        "target_fn_prop": float(tfn),
    }


def target_mcc_at_threshold(y_true: np.ndarray, prob: np.ndarray, threshold: float, prior: float = TARGET_PRIOR) -> tuple[float, float, float]:
    pred = (prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) else 0.0
    ttp, ttn, tfp, tfn = target_confusion_from_rates(sens, spec, prior)
    return mcc_from_confusion(ttp, ttn, tfp, tfn), sens, spec


def target_choose_threshold(y_true: np.ndarray, prob: np.ndarray, prior: float = TARGET_PRIOR) -> tuple[float, dict]:
    """Exact O(n log n) score-boundary search; no arbitrary 0.05 lower bound."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("Threshold arrays must be same-shape 1D")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Invalid probabilities")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold selection requires both classes")

    # Sort descending. At threshold == score, every row with that score is positive.
    order = np.argsort(-p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    cum_tp = np.cumsum(ys == 1, dtype=np.int64)
    cum_fp = np.cumsum(ys == 0, dtype=np.int64)
    total_pos = int((y == 1).sum())
    total_neg = int((y == 0).sum())

    # End index of each equal-score group.
    group_end = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    thresholds = ps[group_end].astype(float)
    tp = cum_tp[group_end].astype(float)
    fp = cum_fp[group_end].astype(float)
    fn = float(total_pos) - tp
    tn = float(total_neg) - fp

    sens = tp / float(total_pos)
    spec = tn / float(total_neg)

    # Add one all-negative boundary above max to make the candidate universe complete.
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


def metric_record(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "threshold": float(threshold),
        "source_mcc": float(matthews_corrcoef(y, pred)),
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "npv": float(tn / (tn + fn)) if (tn + fn) else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    out.update(target_prior_metrics_from_counts(int(tp), int(tn), int(fp), int(fn), TARGET_PRIOR))
    return out


def load_and_validate_oof(root: Path) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    path = root / "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv"
    df = pd.read_csv(path)
    required = {"seed", "outer_fold", "row_index", "row_id", "label", "probability", "pred_label", "threshold"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Combined OOF missing columns: {sorted(missing)}")
    if len(df) != EXPECTED_OOF:
        raise RuntimeError(f"Combined OOF count mismatch: {len(df)} != {EXPECTED_OOF}")
    if set(df.seed.astype(int)) != set(SEEDS):
        raise RuntimeError("Combined OOF seed universe mismatch")
    if df.duplicated(["seed", "row_index"]).any():
        raise RuntimeError("Duplicate seed/row_index OOF predictions")
    if not np.isfinite(df.probability.to_numpy(float)).all():
        raise RuntimeError("OOF probabilities contain non-finite values")
    if np.any((df.probability.to_numpy(float) < 0) | (df.probability.to_numpy(float) > 1)):
        raise RuntimeError("OOF probabilities outside [0,1]")

    base = df.loc[df.seed.astype(int) == SEEDS[0]].sort_values("row_index")
    if base.row_index.astype(int).tolist() != list(range(EXPECTED_ROWS)):
        raise RuntimeError("Base seed does not cover row_index 0..7120 exactly")
    y = base.label.to_numpy(np.int8)
    row_ids = base.row_id.astype(str).tolist()
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise RuntimeError("OOF class counts mismatch")

    for seed, g in df.groupby("seed", sort=True):
        g2 = g.sort_values("row_index")
        if g2.row_index.astype(int).tolist() != list(range(EXPECTED_ROWS)):
            raise RuntimeError(f"Incomplete row coverage for seed {seed}")
        if not np.array_equal(g2.label.to_numpy(np.int8), y):
            raise RuntimeError(f"Row-label inconsistency for seed {seed}")
        if g2.row_id.astype(str).tolist() != row_ids:
            raise RuntimeError(f"Row-ID inconsistency for seed {seed}")
        expected_pred = (g2.probability.to_numpy(float) >= g2.threshold.to_numpy(float)).astype(np.int8)
        if not np.array_equal(expected_pred, g2.pred_label.to_numpy(np.int8)):
            raise RuntimeError(f"Stored historical predictions do not match threshold for seed {seed}")
    return df, y, row_ids


def verify_outer_metrics(root: Path, oof: pd.DataFrame) -> None:
    path = root / "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv"
    stored = pd.read_csv(path)
    if len(stored) != 25:
        raise RuntimeError("Stored outer metric table is not exactly 25 rows")
    for (seed, fold), g in oof.groupby(["seed", "outer_fold"], sort=True):
        s = stored.loc[(stored.seed.astype(int) == int(seed)) & (stored.outer_fold.astype(int) == int(fold))]
        if len(s) != 1:
            raise RuntimeError(f"Missing/duplicate stored outer metric seed={seed} fold={fold}")
        th = np.unique(g.threshold.to_numpy(float))
        if len(th) != 1 or not np.isclose(float(th[0]), float(s.iloc[0].threshold), atol=1e-12, rtol=0):
            raise RuntimeError(f"Stored threshold mismatch seed={seed} fold={fold}")
        calc = metric_record(g.label.to_numpy(np.int8), g.probability.to_numpy(float), float(th[0]))
        for col, our_key in [
            ("mcc", "source_mcc"), ("auprc", "auprc"), ("auroc", "auroc"),
            ("balanced_accuracy", "balanced_accuracy"), ("sensitivity", "sensitivity"),
            ("specificity", "specificity"), ("precision", "precision"), ("f1", "f1"),
            ("accuracy", "accuracy"), ("brier", "brier")
        ]:
            if not np.isclose(float(s.iloc[0][col]), float(calc[our_key]), atol=1e-12, rtol=0):
                raise RuntimeError(f"Stored outer metric mismatch seed={seed} fold={fold} metric={col}")


def read_state(root: Path, seed: int, fold: int, outer_tr: np.ndarray) -> np.ndarray:
    base = state_base(root, seed, fold)
    js = base / "T4_STATE.json"
    npz = base / "T4_STATE.npz"
    obj = json.loads(js.read_text(encoding="utf-8"))
    if obj.get("outer_train_hash") != index_hash(outer_tr):
        raise RuntimeError(f"State outer-train hash mismatch seed={seed} fold={fold}")
    with np.load(npz, allow_pickle=False) as arr:
        inner_oof = np.asarray(arr["inner_oof"], dtype=float)
        inner_done = np.asarray(arr["inner_done"], dtype=np.int8)
    if inner_oof.shape != (len(outer_tr),):
        raise RuntimeError(f"Inner OOF length mismatch seed={seed} fold={fold}")
    if not np.array_equal(inner_done, np.ones(3, dtype=np.int8)):
        raise RuntimeError(f"Inner OOF is incomplete seed={seed} fold={fold}: {inner_done.tolist()}")
    if not np.isfinite(inner_oof).all() or np.any((inner_oof < 0) | (inner_oof > 1)):
        raise RuntimeError(f"Inner OOF probabilities invalid seed={seed} fold={fold}")
    return inner_oof


def prefix_record(prefix: str, rec: dict) -> dict:
    return {f"{prefix}_{k}": v for k, v in rec.items()}


def run_audit(root: Path, lock: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    oof, y, row_ids = load_and_validate_oof(root)
    verify_outer_metrics(root, oof)

    paired_rows: list[dict] = []
    seed_prediction_rows: list[dict] = []

    for seed in SEEDS:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        splits = list(outer.split(np.zeros(len(y)), y))
        for fold, (outer_tr, outer_va) in enumerate(splits, start=1):
            g = oof.loc[(oof.seed.astype(int) == seed) & (oof.outer_fold.astype(int) == fold)].copy()
            g = g.sort_values("row_index")
            if g.row_index.astype(int).tolist() != sorted(map(int, outer_va.tolist())):
                raise RuntimeError(f"OOF outer validation indices mismatch seed={seed} fold={fold}")

            inner_oof = read_state(root, seed, fold, outer_tr)
            y_outer = y[outer_tr]

            # Integrity proof: rederive the historical D0 threshold from the stored inner OOF.
            d0_rederived = old_choose_threshold(y_outer, inner_oof)
            d0_stored = float(np.unique(g.threshold.to_numpy(float))[0])
            if not np.isclose(d0_rederived, d0_stored, atol=1e-12, rtol=0):
                raise RuntimeError(
                    f"Historical D0 threshold cannot be reproduced seed={seed} fold={fold}: "
                    f"rederived={d0_rederived} stored={d0_stored}"
                )

            d1_threshold, inner_meta = target_choose_threshold(y_outer, inner_oof, TARGET_PRIOR)
            y_val = g.label.to_numpy(np.int8)
            p_val = g.probability.to_numpy(float)
            d0 = metric_record(y_val, p_val, d0_stored)
            d1 = metric_record(y_val, p_val, d1_threshold)

            row = {
                "seed": seed,
                "outer_fold": fold,
                "outer_train_rows": int(len(outer_tr)),
                "outer_val_rows": int(len(outer_va)),
                "outer_val_positive": int((y_val == 1).sum()),
                "outer_val_negative": int((y_val == 0).sum()),
                "inner_candidate_count_D1": int(inner_meta["candidate_count"]),
                "inner_D1_target_mcc": float(inner_meta["inner_target_mcc"]),
                "inner_D1_sensitivity": float(inner_meta["inner_sensitivity"]),
                "inner_D1_specificity": float(inner_meta["inner_specificity"]),
            }
            row.update(prefix_record("D0", d0))
            row.update(prefix_record("D1", d1))
            for metric in [
                "threshold", "source_mcc", "target_mcc", "balanced_accuracy",
                "sensitivity", "specificity", "precision", "npv", "f1", "accuracy"
            ]:
                row[f"delta_{metric}_D1_minus_D0"] = float(d1[metric] - d0[metric])
            row["D1_target_mcc_win"] = int(d1["target_mcc"] > d0["target_mcc"])
            paired_rows.append(row)

            pred0 = (p_val >= d0_stored).astype(np.int8)
            pred1 = (p_val >= d1_threshold).astype(np.int8)
            for ridx, rid, label, prob, p0, p1 in zip(
                g.row_index.astype(int), g.row_id.astype(str), y_val, p_val, pred0, pred1
            ):
                seed_prediction_rows.append({
                    "seed": seed, "outer_fold": fold, "row_index": int(ridx), "row_id": rid,
                    "label": int(label), "probability": float(prob),
                    "D0_threshold": float(d0_stored), "D0_pred_label": int(p0),
                    "D1_threshold": float(d1_threshold), "D1_pred_label": int(p1),
                })

    paired = pd.DataFrame(paired_rows).sort_values(["seed", "outer_fold"]).reset_index(drop=True)
    preds = pd.DataFrame(seed_prediction_rows).sort_values(["seed", "row_index"]).reset_index(drop=True)
    if len(paired) != 25 or len(preds) != EXPECTED_OOF:
        raise RuntimeError("Official output cardinality mismatch")

    seed_rows = []
    for seed, g in preds.groupby("seed", sort=True):
        y_s = g.label.to_numpy(np.int8)
        p_s = g.probability.to_numpy(float)
        # Metrics from fold-specific predictions, not one post-hoc global threshold.
        seed_row = {"seed": int(seed), "rows": int(len(g)), "positive": int((y_s == 1).sum()), "negative": int((y_s == 0).sum())}
        for policy in ["D0", "D1"]:
            pred = g[f"{policy}_pred_label"].to_numpy(np.int8)
            tn, fp, fn, tp = confusion_matrix(y_s, pred, labels=[0, 1]).ravel()
            sens = float(tp / (tp + fn))
            spec = float(tn / (tn + fp))
            source_mcc = float(matthews_corrcoef(y_s, pred))
            target = target_prior_metrics_from_counts(int(tp), int(tn), int(fp), int(fn), TARGET_PRIOR)
            seed_row.update({
                f"{policy}_source_mcc": source_mcc,
                f"{policy}_target_mcc": target["target_mcc"],
                f"{policy}_sensitivity": sens,
                f"{policy}_specificity": spec,
                f"{policy}_balanced_accuracy": float((sens + spec) / 2.0),
                f"{policy}_tp": int(tp), f"{policy}_tn": int(tn), f"{policy}_fp": int(fp), f"{policy}_fn": int(fn),
            })
        seed_row["delta_target_mcc_D1_minus_D0"] = seed_row["D1_target_mcc"] - seed_row["D0_target_mcc"]
        seed_row["delta_sensitivity_D1_minus_D0"] = seed_row["D1_sensitivity"] - seed_row["D0_sensitivity"]
        seed_row["delta_specificity_D1_minus_D0"] = seed_row["D1_specificity"] - seed_row["D0_specificity"]
        seed_row["D1_target_mcc_win"] = int(seed_row["delta_target_mcc_D1_minus_D0"] > 0)
        seed_rows.append(seed_row)
    seeds = pd.DataFrame(seed_rows).sort_values("seed").reset_index(drop=True)

    seed_delta_mean = float(seeds.delta_target_mcc_D1_minus_D0.mean())
    seed_wins = int(seeds.D1_target_mcc_win.sum())
    promote = bool(seed_delta_mean > 0.0 and seed_wins >= 4)

    def mean_sd(series: pd.Series) -> dict:
        a = series.to_numpy(float)
        return {"mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1))}

    summary = {
        "stage": "ATTEMPT5_T4_TARGET_PRIOR_DECISION_AUDIT",
        "version": "1.0",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "PASS",
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "protected_test_loaded": False,
        "model_training_performed": False,
        "target_positive_prior": TARGET_PRIOR,
        "fold_evaluations": int(len(paired)),
        "seed_evaluations": int(len(seeds)),
        "integrity": {
            "combined_oof_records": int(len(oof)),
            "official_prediction_records": int(len(preds)),
            "historical_D0_thresholds_rederived_exactly": 25,
            "inner_oof_complete_folds": 25,
        },
        "fold_level_descriptive": {
            "D0_threshold": mean_sd(paired.D0_threshold),
            "D1_threshold": mean_sd(paired.D1_threshold),
            "D0_target_mcc": mean_sd(paired.D0_target_mcc),
            "D1_target_mcc": mean_sd(paired.D1_target_mcc),
            "delta_target_mcc_D1_minus_D0": mean_sd(paired.delta_target_mcc_D1_minus_D0),
            "D0_sensitivity": mean_sd(paired.D0_sensitivity),
            "D1_sensitivity": mean_sd(paired.D1_sensitivity),
            "D0_specificity": mean_sd(paired.D0_specificity),
            "D1_specificity": mean_sd(paired.D1_specificity),
            "D0_balanced_accuracy": mean_sd(paired.D0_balanced_accuracy),
            "D1_balanced_accuracy": mean_sd(paired.D1_balanced_accuracy),
            "D1_target_mcc_wins": int(paired.D1_target_mcc_win.sum()),
            "D1_target_mcc_losses_or_ties": int(len(paired) - paired.D1_target_mcc_win.sum()),
        },
        "seed_level_pooled": {
            "mean_delta_target_mcc_D1_minus_D0": seed_delta_mean,
            "D1_target_mcc_seed_wins": seed_wins,
            "D1_target_mcc_seed_losses_or_ties": int(len(seeds) - seed_wins),
        },
        "promotion_rule": lock["promotion_rule"],
        "decision": "PROMOTE_D1_TARGET_PRIOR_POLICY" if promote else "RETAIN_D0_HISTORICAL_POLICY",
        "interpretation_guardrail": (
            "This is development-only nested decision-policy evidence. It does not estimate or imply the protected 85+85 benchmark MCC."
        ),
    }
    summary["summary_sha256"] = canonical_hash(summary)
    return paired, seeds, summary, preds


def make_figures(report_dir: Path, paired: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"WARNING: matplotlib unavailable; figures skipped: {exc}")
        return
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: paired target-prior MCC.
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    x = np.arange(len(paired))
    ax.plot(x, paired.D0_target_mcc.to_numpy(float), marker="o", linewidth=1.2, label="D0 historical")
    ax.plot(x, paired.D1_target_mcc.to_numpy(float), marker="o", linewidth=1.2, label="D1 target-prior")
    ax.set_xlabel("Matched outer evaluation (seed/fold order)")
    ax.set_ylabel("Target-prior MCC (π=0.50)")
    ax.set_title("T4 decision policy: matched outer-fold target-prior MCC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "FIG_A5_TARGET_PRIOR_PAIRED_MCC.png", dpi=600)
    fig.savefig(fig_dir / "FIG_A5_TARGET_PRIOR_PAIRED_MCC.pdf")
    plt.close(fig)

    # Figure 2: thresholds.
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(paired.D0_threshold, paired.D1_threshold)
    ax.set_xlabel("D0 historical threshold")
    ax.set_ylabel("D1 target-prior threshold")
    ax.set_title("Matched T4 thresholds across 25 outer evaluations")
    fig.tight_layout()
    fig.savefig(fig_dir / "FIG_A5_TARGET_PRIOR_THRESHOLDS.png", dpi=600)
    fig.savefig(fig_dir / "FIG_A5_TARGET_PRIOR_THRESHOLDS.pdf")
    plt.close(fig)


def write_manifest(root: Path, paths: Iterable[Path], output: Path) -> None:
    rows = []
    for p in sorted(set(paths), key=lambda q: str(q)):
        if p.is_file():
            rows.append({"path": str(p.relative_to(root)), "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    atomic_csv(output, pd.DataFrame(rows))


def self_test() -> None:
    # Perfect separation should achieve target MCC=1 and select a boundary that separates classes.
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    p = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)
    t, meta = target_choose_threshold(y, p, 0.5)
    assert meta["inner_target_mcc"] == 1.0
    assert 0.2 < t <= 0.8

    # Prior conversion sanity: sens=.8/spec=.9 at .5 prior.
    tp, tn, fp, fn = target_confusion_from_rates(0.8, 0.9, 0.5)
    assert np.isclose(tp, 0.4) and np.isclose(fn, 0.1)
    assert np.isclose(tn, 0.45) and np.isclose(fp, 0.05)
    assert mcc_from_confusion(tp, tn, fp, fn) > 0.70

    # Historical grid tie logic basic sanity.
    y2 = np.array([0, 0, 1, 1], dtype=np.int8)
    p2 = np.array([0.1, 0.4, 0.6, 0.9])
    t2 = old_choose_threshold(y2, p2)
    assert 0.4 < t2 <= 0.6
    print("SELF-TEST: PASS")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    lock = verify_lock(root)
    oof, _, _ = load_and_validate_oof(root)
    verify_outer_metrics(root, oof)

    # Preflight every state without doing the official target-prior selection.
    y = oof.loc[oof.seed.astype(int) == SEEDS[0]].sort_values("row_index").label.to_numpy(np.int8)
    state_count = 0
    for seed in SEEDS:
        splits = list(StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
        for fold, (tr, va) in enumerate(splits, start=1):
            inner = read_state(root, seed, fold, tr)
            if len(inner) != len(tr):
                raise AssertionError
            state_count += 1
    print("ATTEMPT5 TARGET-PRIOR PREFLIGHT: PASS")
    print(f"Combined OOF records : {len(oof)}")
    print(f"Complete inner states: {state_count}/25")
    print("Protected benchmark  : NOT ACCESSED")
    print("Model training        : NONE")
    if args.preflight_only:
        return 0

    paired, seeds, summary, preds = run_audit(root, lock)
    result_dir = root / RESULT_REL
    audit_dir = root / AUDIT_REL
    report_dir = root / REPORT_REL
    result_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    paired_path = result_dir / "TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv"
    seed_path = result_dir / "TABLE_ATTEMPT5_T4_TARGET_PRIOR_SEED_SUMMARY.csv"
    pred_path = result_dir / "ATTEMPT5_T4_TARGET_PRIOR_OOF_DECISIONS.csv"
    summary_path = audit_dir / "ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json"
    atomic_csv(paired_path, paired)
    atomic_csv(seed_path, seeds)
    atomic_csv(pred_path, preds)
    atomic_json(summary_path, summary)

    make_figures(report_dir, paired)

    # Human-readable compact report.
    report_txt = report_dir / "ATTEMPT5_T4_TARGET_PRIOR_REPORT.txt"
    f = summary["fold_level_descriptive"]
    text = [
        "BioB3P-Trust Attempt5 — T4 target-prior decision audit v1.0",
        "",
        "STATUS: PASS",
        "Protected benchmark accessed: NO",
        "Model training performed: NO",
        f"Target positive prior: {TARGET_PRIOR:.2f}",
        "",
        f"D0 threshold mean ± SD: {f['D0_threshold']['mean']:.6f} ± {f['D0_threshold']['sd']:.6f}",
        f"D1 threshold mean ± SD: {f['D1_threshold']['mean']:.6f} ± {f['D1_threshold']['sd']:.6f}",
        f"D0 target-MCC mean ± SD: {f['D0_target_mcc']['mean']:.6f} ± {f['D0_target_mcc']['sd']:.6f}",
        f"D1 target-MCC mean ± SD: {f['D1_target_mcc']['mean']:.6f} ± {f['D1_target_mcc']['sd']:.6f}",
        f"Delta target-MCC mean ± SD: {f['delta_target_mcc_D1_minus_D0']['mean']:.6f} ± {f['delta_target_mcc_D1_minus_D0']['sd']:.6f}",
        f"D0 sensitivity: {f['D0_sensitivity']['mean']:.6f}",
        f"D1 sensitivity: {f['D1_sensitivity']['mean']:.6f}",
        f"D0 specificity: {f['D0_specificity']['mean']:.6f}",
        f"D1 specificity: {f['D1_specificity']['mean']:.6f}",
        f"Fold target-MCC wins D1: {f['D1_target_mcc_wins']}/25",
        f"Seed target-MCC wins D1: {summary['seed_level_pooled']['D1_target_mcc_seed_wins']}/5",
        "",
        f"DECISION: {summary['decision']}",
        "",
        "Guardrail: this is development-only nested evidence and is not a protected-test result.",
    ]
    report_txt.write_text("\n".join(text) + "\n", encoding="utf-8")

    manifest_path = audit_dir / "SHA256_ATTEMPT5_T4_TARGET_PRIOR_EVIDENCE.csv"
    outputs = [paired_path, seed_path, pred_path, summary_path, report_txt]
    outputs.extend((report_dir / "figures").glob("*"))
    write_manifest(root, outputs, manifest_path)

    print("\nATTEMPT5 T4 TARGET-PRIOR DECISION AUDIT: PASS")
    print(f"Decision            : {summary['decision']}")
    print(f"D0 threshold mean   : {f['D0_threshold']['mean']:.6f}")
    print(f"D1 threshold mean   : {f['D1_threshold']['mean']:.6f}")
    print(f"D0 target MCC mean  : {f['D0_target_mcc']['mean']:.6f}")
    print(f"D1 target MCC mean  : {f['D1_target_mcc']['mean']:.6f}")
    print(f"Mean paired delta   : {f['delta_target_mcc_D1_minus_D0']['mean']:+.6f}")
    print(f"Fold wins D1        : {f['D1_target_mcc_wins']}/25")
    print(f"Seed wins D1        : {summary['seed_level_pooled']['D1_target_mcc_seed_wins']}/5")
    print("Protected benchmark : NOT ACCESSED")
    print("Model training       : NONE")
    print(f"Results              : {result_dir}")
    print(f"Audit                : {audit_dir}")
    print(f"Report               : {report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
