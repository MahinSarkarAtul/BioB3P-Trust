#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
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

STAGE = "attempt5_t4_anchored_asymmetric_fusion_v1"
VERSION = "1.0.1"

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
SEEDS = [101, 202, 303]
N_OUTER = 5
N_INNER = 3
TARGET_PRIOR = 0.50
EPS = 1e-6

BRANCHES = ("F0_T4_D1", "F1_EQUAL_MARGIN", "F2_ASYM_NEGCONF")
PROMOTABLE_BRANCH = "F2_ASYM_NEGCONF"

# Pre-result scientific design.
F1_SPEC = {
    "description": (
        "Non-promotable conventional sanity baseline: equal-weight average of "
        "threshold-centered, RMS-scaled T4 and E2_150 logits."
    ),
    "weight_t4": 0.50,
    "weight_e2": 0.50,
    "promotable": False,
}

F2_SPEC = {
    "description": (
        "T4-anchored one-sided negative-confirmation fusion. T4 evidence keeps a "
        "fixed coefficient of 1.0. E2_150 may only subtract evidence when its "
        "probability lies below its own frozen Stage5A1 inner-OOF threshold."
    ),
    "t4_coefficient": 1.0,
    "gamma_bounds": [0.0, 1.0],
    "gamma_fit_objective": "class-balanced binary log loss on paired outer-training inner-OOF predictions",
    "gamma_tie_break": "smaller gamma (more conservative sequence influence)",
    "promotable": True,
}

PROMOTION_GATE = {
    "primary_comparison": "F2_ASYM_NEGCONF minus F0_T4_D1",
    "mean_target_mcc_delta_strictly_positive": True,
    "minimum_fold_wins_out_of_15": 9,
    "minimum_seed_wins_out_of_3": 2,
    "minimum_mean_auroc_delta": -0.002,
    "minimum_mean_target_auprc_delta": -0.002,
    "require_positive_mean_delta_in_auroc_or_target_auprc": True,
    "minimum_mean_sensitivity_delta": -0.020,
    "tie_tolerance": 1e-12,
    "pass_action": "PROMOTE_F2_TO_5SEED_CONFIRMATION",
    "fail_action": "DO_NOT_PROMOTE_ASYMMETRIC_FUSION",
    "f1_cannot_be_promoted_from_this_stage": True,
}

BOOTSTRAP_SPEC = {
    "replicates": 5000,
    "random_seed": 20260828,
    "unit": "unique development peptide row_index; retain all 3 seed-level OOF records",
    "interval": "percentile 95%",
    "primary": "pooled target-MCC delta F2 minus F0",
}

# Authoritative path contract.
MANIFEST_REL = Path("cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv")
STAGE5A_MANIFEST_REL = Path("cache/stage5a_sequence_peft_v1/DEV_MANIFEST.csv")
T4_OOF_REL = Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv")
D1_PAIRED_REL = Path("results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv")
D1_AUDIT_REL = Path("audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json")
BIOVIEW_LOCK_REL = Path("locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json")
SEQCOMP_LOCK_REL = Path("locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json")
SEQCOMP_AUDIT_REL = Path("audits/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json")
E2_OUTER_REL = Path("results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OOF_PREDICTIONS.csv")
RECON_LOCK_REL = Path(
    "locks/attempt5_e2150_inner_oof_reconstruction_v1/"
    "ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_LOCK_v1.0.json"
)
RECON_AUDIT_REL = Path(
    "audits/attempt5_e2150_inner_oof_reconstruction_v1/"
    "ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_AUDIT.json"
)
RECON_TABLE_REL = Path(
    "results/attempt5_e2150_inner_oof_reconstruction_v1/"
    "TABLE_E2150_INNER_RECONSTRUCTION_VERIFICATION.csv"
)
RECON_ALL_REL = Path(
    "results/attempt5_e2150_inner_oof_reconstruction_v1/"
    "E2_150_RECONSTRUCTED_INNER_OOF_ALL_FOLDS.csv"
)

LOCK_REL = Path(
    "locks/attempt5_t4_anchored_asymmetric_fusion_v1/"
    "ATTEMPT5_T4_ANCHORED_ASYMMETRIC_FUSION_LOCK_v1.0.json"
)
RESULT_REL = Path("results/attempt5_t4_anchored_asymmetric_fusion_v1")
AUDIT_REL = Path("audits/attempt5_t4_anchored_asymmetric_fusion_v1")
REPORT_REL = Path("reports/attempt5_t4_anchored_asymmetric_fusion_v1")

# Exact already-verified input hashes from the sequence-complementarity parent lock.
EXPECTED_INPUT_SHA256 = {
    str(MANIFEST_REL): "8193da1c795e95bec80df34dc71a2b1da1db468b2f8291fbac394740964e5d19",
    str(STAGE5A_MANIFEST_REL): "85836973bf6e3c069ef992b4a2d2aebf0456ba871c57b6a89e4a80b4b54840f2",
    str(T4_OOF_REL): "35b678ebf76ba58468a1c8cde6718b61e5cdd106e16bb5324446c920a55c08a7",
    str(D1_PAIRED_REL): "2b1acc591e091f170f9e55c02fa596f7704f6e5f152461a10a758e7ff814ae36",
    str(D1_AUDIT_REL): "f386d51c43950e022a44ebea04a211a9a1e1b6053564c6f4b0df4d9c046c63c2",
    str(E2_OUTER_REL): "5619066b5c0e1e549d215cbd138b654788a8919b0815c3b84702332387f341a5",
    str(SEQCOMP_LOCK_REL): "619348e1dc37d110dcaf42de3933d3553c853df95636c30ea21ed45e34d27c15",
    str(SEQCOMP_AUDIT_REL): "3e9ab47c86e6d81634044d53ea1a2d1e18a6d2d055dc9866026923255bbdea25",
    str(RECON_LOCK_REL): "505464cea8ab570c6112f59d87f789c970a4d6f7cc8d2a32bc03d5073152937c",
    str(RECON_AUDIT_REL): "2d1d673c7f0d50e911f0ba7313fc7108d3655aa30090e3d8b9b1466f12214197",
    str(RECON_TABLE_REL): "e82290d552f7dcf7f0b58eb873240f20add09b88e232c7fe3c6f814e67013e61",
    str(RECON_ALL_REL): "a544ff7bd54b62721116f34edeb595d8587c2cd9e98ffbe605156dd783088888",
}

EXPECTED_SEQCOMP_PAYLOAD_SHA256 = "c749fef9a17af0d8b1f01d856c40df61f4e65d9c9dbe055613bb6d4022b71a1d"
EXPECTED_BIOVIEW_PAYLOAD_SHA256 = "06e4355750fb1257f9a29d91f07d8126f9a1f71aaf93d8dd51552b0661b3ba0b"
EXPECTED_RECON_PAYLOAD_SHA256 = "2707fd7dbe502ba2f9eaaec29171a78f1bd7bde3e28ffa24864b98fbbea9bc95"


def current_core_versions() -> dict:
    out = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn"]:
        try:
            out[name] = md.version(name)
        except Exception:
            out[name] = "UNAVAILABLE"
    return out


class FusionError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def index_hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes(order="C")).hexdigest()


def atomic_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise FusionError(f"Expected JSON object: {path}")
    return obj


def require_file(root: Path, rel: Path, label: str) -> Path:
    p = root / rel
    if not p.is_file():
        raise FusionError(f"Missing {label}: {p}")
    return p


def verify_hash(path: Path, wanted: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != wanted:
        raise FusionError(f"{label} SHA256 drift: {actual} != {wanted}: {path}")
    return actual


def verify_canonical_lock(path: Path, expected_payload: str | None = None) -> dict:
    d = read_json(path)
    stored = d.get("lock_payload_sha256")
    if not stored:
        raise FusionError(f"Lock lacks lock_payload_sha256: {path}")
    body = dict(d)
    body.pop("lock_payload_sha256", None)
    if canonical_hash(body) != stored:
        raise FusionError(f"Lock self-integrity failure: {path}")
    if expected_payload is not None and stored != expected_payload:
        raise FusionError(f"Unexpected lock payload SHA: {stored} != {expected_payload}: {path}")
    return d


def load_manifest(root: Path) -> pd.DataFrame:
    # Primary manifest: Stage4B1 authoritative development manifest.
    # It carries the stable row_id required for paper/evidence OOF tables.
    p = require_file(root, MANIFEST_REL, "Stage4B1 development manifest")
    verify_hash(p, EXPECTED_INPUT_SHA256[str(MANIFEST_REL)], "Stage4B1 development manifest")
    df = pd.read_csv(p)
    needed = {
        "row_index", "row_id", "label", "canonical_sequence",
        "sequence_sha256", "source_split", "length",
    }
    if needed - set(df.columns):
        raise FusionError(
            f"Stage4B1 development manifest missing columns: "
            f"{sorted(needed - set(df.columns))}"
        )
    if len(df) != EXPECTED_ROWS:
        raise FusionError("Development row count drift")
    df["row_index"] = pd.to_numeric(df["row_index"], errors="raise").astype(int)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(np.int8)
    df["length"] = pd.to_numeric(df["length"], errors="raise").astype(int)
    if not np.array_equal(df["row_index"].to_numpy(int), np.arange(EXPECTED_ROWS)):
        raise FusionError("Stage4B1 row_index is not exactly 0..7120")
    if int(df["label"].sum()) != EXPECTED_POS or int((df["label"] == 0).sum()) != EXPECTED_NEG:
        raise FusionError("Development class counts drift")
    if df["row_id"].astype(str).duplicated().any():
        raise FusionError("Stage4B1 row_id is not unique")
    if df["sequence_sha256"].astype(str).duplicated().any():
        raise FusionError("Stage4B1 sequence_sha256 is not unique")
    if set(df["source_split"].astype(str)) != {"B-PRIMARY-development"}:
        raise FusionError("Stage4B1 manifest contains non-development rows")
    seq = df["canonical_sequence"].astype(str).to_numpy()
    if not np.array_equal(np.asarray([len(s) for s in seq], dtype=int), df["length"].to_numpy(int)):
        raise FusionError("Stage4B1 sequence length mismatch")

    # Secondary Stage5A manifest: exact-hash-bound and required to align the
    # reconstructed sequence branch with the Stage4B1/T4 row universe.
    sp = require_file(root, STAGE5A_MANIFEST_REL, "Stage5A1 development manifest")
    verify_hash(sp, EXPECTED_INPUT_SHA256[str(STAGE5A_MANIFEST_REL)], "Stage5A1 development manifest")
    s5 = pd.read_csv(sp)
    required_s5 = {"row_index", "label", "sequence", "length"}
    if required_s5 - set(s5.columns):
        raise FusionError(
            f"Stage5A1 development manifest missing columns: "
            f"{sorted(required_s5 - set(s5.columns))}"
        )
    if len(s5) != EXPECTED_ROWS:
        raise FusionError("Stage5A1 development row count drift")
    s5_row = pd.to_numeric(s5["row_index"], errors="raise").astype(int).to_numpy()
    s5_lab = pd.to_numeric(s5["label"], errors="raise").astype(np.int8).to_numpy()
    s5_len = pd.to_numeric(s5["length"], errors="raise").astype(int).to_numpy()
    s5_seq = s5["sequence"].astype(str).str.replace(r"\s+", "", regex=True).str.upper().to_numpy()

    if not np.array_equal(s5_row, df["row_index"].to_numpy(int)):
        raise FusionError("Stage5A1 and Stage4B1 row_index ordering differ")
    if not np.array_equal(s5_lab, df["label"].to_numpy(np.int8)):
        raise FusionError("Stage5A1 and Stage4B1 labels differ")
    if not np.array_equal(s5_len, df["length"].to_numpy(int)):
        raise FusionError("Stage5A1 and Stage4B1 lengths differ")
    if not np.array_equal(s5_seq, df["canonical_sequence"].astype(str).to_numpy()):
        raise FusionError("Stage5A1 and Stage4B1 canonical sequences differ")

    # If Stage5A carries a sequence hash, verify it too; historical Stage5A
    # manifests have used 'sha256'.
    hash_col = None
    for candidate in ("sha256", "sequence_sha256"):
        if candidate in s5.columns:
            hash_col = candidate
            break
    if hash_col is not None:
        if not np.array_equal(
            s5[hash_col].astype(str).to_numpy(),
            df["sequence_sha256"].astype(str).to_numpy(),
        ):
            raise FusionError("Stage5A1 and Stage4B1 sequence hashes differ")

    return df.reset_index(drop=True)


def make_outer_splits(y: np.ndarray) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    out: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    xdummy = np.zeros(len(y), dtype=np.int8)
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(skf.split(xdummy, y), start=1):
            out[(seed, fold)] = (
                np.asarray(tr, dtype=np.int64),
                np.asarray(va, dtype=np.int64),
            )
    return out


def t4_state_path(root: Path, seed: int, fold: int) -> Path:
    # The three screening seeds live in the original historical Stage4B3C state tree.
    return (
        root
        / "results/stage4b3c_tabpfn26_v1/checkpoints"
        / f"seed_{seed:04d}"
        / f"fold_{fold:02d}"
        / "T4_STATE.npz"
    )


def recon_final_paths(root: Path, seed: int, fold: int) -> Tuple[Path, Path]:
    d = (
        root
        / RESULT_REL.parent
        / "attempt5_e2150_inner_oof_reconstruction_v1"
        / "folds"
        / f"seed_{seed:04d}"
        / f"fold_{fold:02d}"
    )
    return d / "E2_150_INNER_OOF_FINAL.npz", d / "E2_150_INNER_OOF_FINAL.json"


def clip_prob(p: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


def logit(p: np.ndarray | float) -> np.ndarray:
    q = clip_prob(p)
    return np.log(q) - np.log1p(-q)


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    out = np.empty_like(a, dtype=float)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    e = np.exp(a[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def rms_scale(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    s = float(np.sqrt(np.mean(x * x)))
    if not math.isfinite(s) or s <= 1e-12:
        raise FusionError(f"Invalid RMS scale: {s}")
    return s


def target_confusion_from_rates(sensitivity: float, specificity: float, prior: float) -> Tuple[float, float, float, float]:
    tp = prior * sensitivity
    fn = prior * (1.0 - sensitivity)
    tn = (1.0 - prior) * specificity
    fp = (1.0 - prior) * (1.0 - specificity)
    return tp, tn, fp, fn


def mcc_from_confusion(tp: float, tn: float, fp: float, fn: float) -> float:
    num = tp * tn - fp * fn
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(num / den) if den > 0 else 0.0


def target_mcc_from_counts(tp: float, tn: float, fp: float, fn: float, prior: float = TARGET_PRIOR) -> float:
    pos = tp + fn
    neg = tn + fp
    if pos <= 0 or neg <= 0:
        return 0.0
    sens = tp / pos
    spec = tn / neg
    ttp, ttn, tfp, tfn = target_confusion_from_rates(sens, spec, prior)
    return mcc_from_confusion(ttp, ttn, tfp, tfn)


def target_choose_threshold(y_true: np.ndarray, prob: np.ndarray, prior: float = TARGET_PRIOR) -> Tuple[float, dict]:
    """Exact score-boundary target-prior threshold search copied from the promoted D1 policy."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise FusionError("Threshold arrays must be same-shape 1D")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise FusionError("Invalid probabilities for target threshold")
    if set(np.unique(y)) != {0, 1}:
        raise FusionError("Threshold selection requires both classes")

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
        raise FusionError("Target-prior threshold selection failed")
    return float(thresholds[best_i]), {
        "inner_target_mcc": float(tmcc[best_i]),
        "inner_sensitivity": float(sens[best_i]),
        "inner_specificity": float(spec[best_i]),
        "candidate_count": int(len(thresholds)),
    }


def target_average_precision(y_true: np.ndarray, prob: np.ndarray, prior: float = TARGET_PRIOR) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise FusionError("Target AP requires same-shape binary arrays")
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
    denom = prior * tpr + (1.0 - prior) * fpr
    precision_t = np.divide(
        prior * tpr,
        denom,
        out=np.ones_like(tpr, dtype=float),
        where=denom > 0,
    )
    recall_prev = np.r_[0.0, tpr[:-1]]
    ap = float(np.sum((tpr - recall_prev) * precision_t))
    return min(1.0, max(0.0, ap))


def metric_record(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    pred = (p >= float(threshold)).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    ttp, ttn, tfp, tfn = target_confusion_from_rates(sens, spec, TARGET_PRIOR)
    pos = y == 1
    neg = y == 0
    pos_brier = float(np.mean((1.0 - p[pos]) ** 2))
    neg_brier = float(np.mean(p[neg] ** 2))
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
    }


def balanced_logloss(y: np.ndarray, prob: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int8)
    p = clip_prob(prob)
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        raise FusionError("Balanced log loss requires both classes")
    lp = -np.mean(np.log(p[pos]))
    ln = -np.mean(np.log1p(-p[neg]))
    return float(0.5 * (lp + ln))


def stage5a_native_threshold_from_row(recon_table: pd.DataFrame, seed: int, fold: int) -> float:
    g = recon_table[
        (recon_table["seed"].astype(int) == seed)
        & (recon_table["fold"].astype(int) == fold)
    ]
    if len(g) != 1:
        raise FusionError(f"Missing unique E2_150 reconstructed threshold seed={seed} fold={fold}")
    def _as_true(v: Any) -> bool:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, np.integer)):
            return int(v) == 1
        return str(v).strip().lower() in {"true", "1", "yes"}
    if not _as_true(g.iloc[0]["threshold_exact_match"]) or not _as_true(g.iloc[0]["inner_mcc_exact_match"]):
        raise FusionError("Reconstruction verification is not exact")
    return float(g.iloc[0]["threshold"])


def fit_fusion_parameters(
    y: np.ndarray,
    t4_prob: np.ndarray,
    e2_prob: np.ndarray,
    t4_threshold: float,
    e2_threshold: float,
) -> dict:
    y = np.asarray(y, dtype=np.int8)
    p_t = np.asarray(t4_prob, dtype=float)
    p_s = np.asarray(e2_prob, dtype=float)
    if y.shape != p_t.shape or y.shape != p_s.shape:
        raise FusionError("Fusion training arrays are not aligned")
    if not np.isfinite(p_t).all() or not np.isfinite(p_s).all():
        raise FusionError("Fusion input contains non-finite probability")

    margin_t = logit(p_t) - float(logit(t4_threshold))
    margin_s = logit(p_s) - float(logit(e2_threshold))
    scale_t = rms_scale(margin_t)
    scale_s = rms_scale(margin_s)
    x_t = margin_t / scale_t
    x_s = margin_s / scale_s

    # F1 is deliberately fixed and non-promotable.
    f1_score = F1_SPEC["weight_t4"] * x_t + F1_SPEC["weight_e2"] * x_s
    f1_prob = sigmoid(f1_score)

    # F2 uses E2_150 only as one-sided negative confirmation.
    neg_confirm = np.maximum(0.0, -x_s)

    def objective(gamma: float) -> float:
        score = x_t - float(gamma) * neg_confirm
        return balanced_logloss(y, sigmoid(score))

    opt = minimize_scalar(
        objective,
        bounds=(F2_SPEC["gamma_bounds"][0], F2_SPEC["gamma_bounds"][1]),
        method="bounded",
        options={"xatol": 1e-12, "maxiter": 500},
    )
    if not opt.success or not math.isfinite(float(opt.x)):
        raise FusionError(f"F2 gamma optimizer failed: {opt.message}")
    candidates = [
        (0.0, objective(0.0)),
        (1.0, objective(1.0)),
    ]
    gx = min(1.0, max(0.0, float(opt.x)))
    candidates.append((gx, objective(gx)))
    # Deterministic conservative tie-break: lower gamma.
    gamma, loss = min(candidates, key=lambda q: (float(q[1]), float(q[0])))
    f2_prob = sigmoid(x_t - gamma * neg_confirm)

    return {
        "t4_threshold": float(t4_threshold),
        "e2_threshold": float(e2_threshold),
        "scale_t4_margin": float(scale_t),
        "scale_e2_margin": float(scale_s),
        "gamma": float(gamma),
        "balanced_logloss": float(loss),
        "optimizer_success": bool(opt.success),
        "optimizer_message": str(opt.message),
        "f1_inner_prob": np.asarray(f1_prob, dtype=float),
        "f2_inner_prob": np.asarray(f2_prob, dtype=float),
    }


def apply_fusions(
    t4_prob: np.ndarray,
    e2_prob: np.ndarray,
    params: Mapping[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    p_t = np.asarray(t4_prob, dtype=float)
    p_s = np.asarray(e2_prob, dtype=float)
    margin_t = logit(p_t) - float(logit(float(params["t4_threshold"])))
    margin_s = logit(p_s) - float(logit(float(params["e2_threshold"])))
    x_t = margin_t / float(params["scale_t4_margin"])
    x_s = margin_s / float(params["scale_e2_margin"])
    f1 = sigmoid(F1_SPEC["weight_t4"] * x_t + F1_SPEC["weight_e2"] * x_s)
    neg_confirm = np.maximum(0.0, -x_s)
    f2 = sigmoid(x_t - float(params["gamma"]) * neg_confirm)
    return np.asarray(f1, dtype=float), np.asarray(f2, dtype=float)


def summarize_branch(fold_df: pd.DataFrame, branch: str) -> dict:
    g = fold_df[fold_df["branch"] == branch]
    if len(g) != 15:
        raise FusionError(f"Expected 15 fold rows for {branch}, found {len(g)}")
    row: Dict[str, Any] = {"branch": branch, "outer_evaluations": int(len(g))}
    metrics = [
        "target_mcc", "source_mcc", "auroc", "auprc", "target_auprc",
        "balanced_accuracy", "sensitivity", "specificity", "precision",
        "target_precision", "f1", "brier", "class_balanced_brier", "threshold",
    ]
    for m in metrics:
        a = g[m].to_numpy(float)
        row[f"{m}_mean"] = float(np.mean(a))
        row[f"{m}_sd"] = float(np.std(a, ddof=1))
    return row


def promotion_decision(fold_df: pd.DataFrame) -> dict:
    wide = fold_df.pivot(index=["seed", "outer_fold"], columns="branch")
    f0 = fold_df[fold_df.branch == "F0_T4_D1"].sort_values(["seed", "outer_fold"]).reset_index(drop=True)
    f2 = fold_df[fold_df.branch == "F2_ASYM_NEGCONF"].sort_values(["seed", "outer_fold"]).reset_index(drop=True)
    if not np.array_equal(f0[["seed", "outer_fold"]].to_numpy(), f2[["seed", "outer_fold"]].to_numpy()):
        raise FusionError("F0/F2 fold alignment mismatch")
    tol = float(PROMOTION_GATE["tie_tolerance"])
    d_tmcc = f2.target_mcc.to_numpy(float) - f0.target_mcc.to_numpy(float)
    d_auc = f2.auroc.to_numpy(float) - f0.auroc.to_numpy(float)
    d_tap = f2.target_auprc.to_numpy(float) - f0.target_auprc.to_numpy(float)
    d_sens = f2.sensitivity.to_numpy(float) - f0.sensitivity.to_numpy(float)

    seed_rows = []
    seed_wins = 0
    for seed in SEEDS:
        a = f0[f0.seed == seed].target_mcc.mean()
        b = f2[f2.seed == seed].target_mcc.mean()
        delta = float(b - a)
        win = bool(delta > tol)
        seed_wins += int(win)
        seed_rows.append({"seed": seed, "F0_target_mcc": float(a), "F2_target_mcc": float(b), "delta": delta, "win": win})

    checks = {
        "mean_target_mcc_delta_positive": bool(float(np.mean(d_tmcc)) > tol),
        "fold_wins_at_least_9": bool(int(np.sum(d_tmcc > tol)) >= int(PROMOTION_GATE["minimum_fold_wins_out_of_15"])),
        "seed_wins_at_least_2": bool(seed_wins >= int(PROMOTION_GATE["minimum_seed_wins_out_of_3"])),
        "auroc_guardrail": bool(float(np.mean(d_auc)) >= float(PROMOTION_GATE["minimum_mean_auroc_delta"])),
        "target_auprc_guardrail": bool(float(np.mean(d_tap)) >= float(PROMOTION_GATE["minimum_mean_target_auprc_delta"])),
        "ranking_one_positive": bool(float(np.mean(d_auc)) > tol or float(np.mean(d_tap)) > tol),
        "sensitivity_guardrail": bool(float(np.mean(d_sens)) >= float(PROMOTION_GATE["minimum_mean_sensitivity_delta"])),
    }
    passed = bool(all(checks.values()))
    return {
        "passed": passed,
        "decision": PROMOTION_GATE["pass_action"] if passed else PROMOTION_GATE["fail_action"],
        "checks": checks,
        "mean_delta_target_mcc": float(np.mean(d_tmcc)),
        "fold_wins": int(np.sum(d_tmcc > tol)),
        "fold_losses": int(np.sum(d_tmcc < -tol)),
        "fold_ties": int(np.sum(np.abs(d_tmcc) <= tol)),
        "seed_wins": int(seed_wins),
        "seed_detail": seed_rows,
        "mean_delta_auroc": float(np.mean(d_auc)),
        "mean_delta_target_auprc": float(np.mean(d_tap)),
        "mean_delta_sensitivity": float(np.mean(d_sens)),
    }


def clustered_bootstrap_target_mcc_delta(
    oof_df: pd.DataFrame,
    branch_a: str = "F2_ASYM_NEGCONF",
    branch_b: str = "F0_T4_D1",
    replicates: int = 5000,
    seed: int = 20260828,
) -> dict:
    # Convert each unique peptide cluster into confusion-count contributions across its 3 seed records.
    def branch_cluster_counts(branch: str) -> np.ndarray:
        g = oof_df[oof_df.branch == branch].copy()
        if len(g) != EXPECTED_ROWS * len(SEEDS):
            raise FusionError(f"OOF size mismatch for bootstrap branch {branch}")
        g["tp"] = ((g.label == 1) & (g.pred_label == 1)).astype(np.int16)
        g["tn"] = ((g.label == 0) & (g.pred_label == 0)).astype(np.int16)
        g["fp"] = ((g.label == 0) & (g.pred_label == 1)).astype(np.int16)
        g["fn"] = ((g.label == 1) & (g.pred_label == 0)).astype(np.int16)
        agg = g.groupby("row_index", sort=True)[["tp", "tn", "fp", "fn"]].sum()
        if len(agg) != EXPECTED_ROWS or not np.array_equal(agg.index.to_numpy(int), np.arange(EXPECTED_ROWS)):
            raise FusionError("Bootstrap cluster universe mismatch")
        return agg.to_numpy(dtype=np.int64)

    a = branch_cluster_counts(branch_a)
    b = branch_cluster_counts(branch_b)
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=float)
    chunk = 100
    done = 0
    while done < replicates:
        k = min(chunk, replicates - done)
        sample = rng.integers(0, EXPECTED_ROWS, size=(k, EXPECTED_ROWS), endpoint=False)
        ca = a[sample].sum(axis=1)
        cb = b[sample].sum(axis=1)
        for j in range(k):
            ma = target_mcc_from_counts(*map(float, ca[j]), prior=TARGET_PRIOR)
            mb = target_mcc_from_counts(*map(float, cb[j]), prior=TARGET_PRIOR)
            deltas[done + j] = ma - mb
        done += k
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "replicates": int(replicates),
        "random_seed": int(seed),
        "unit": BOOTSTRAP_SPEC["unit"],
        "mean_bootstrap_delta": float(np.mean(deltas)),
        "median_bootstrap_delta": float(np.median(deltas)),
        "ci95": [float(lo), float(hi)],
        "fraction_positive": float(np.mean(deltas > 0)),
    }


def self_test_core() -> None:
    rng = np.random.default_rng(7)
    n = 600
    y = np.zeros(n, dtype=np.int8)
    y[:100] = 1
    rng.shuffle(y)
    latent = rng.normal(size=n) + 1.7 * y
    p_t = sigmoid(latent - 0.2 + rng.normal(scale=0.8, size=n))
    # Sequence expert is more conservative and provides useful negative confirmation.
    p_s = sigmoid(1.4 * latent - 1.5 + rng.normal(scale=1.0, size=n))
    t_t, _ = target_choose_threshold(y, p_t)
    # For synthetic test only, use a valid fixed sequence threshold.
    t_s = 0.75
    params = fit_fusion_parameters(y, p_t, p_s, t_t, t_s)
    if not (0.0 <= params["gamma"] <= 1.0):
        raise FusionError("Synthetic gamma outside lock")
    f1, f2 = apply_fusions(p_t, p_s, params)
    for p in (f1, f2):
        if p.shape != (n,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise FusionError("Synthetic fusion output invalid")
        th, _ = target_choose_threshold(y, p)
        _ = metric_record(y, p, th)

    # Verify one-sided property: raising E2 evidence above its threshold cannot
    # create extra sequence boost in F2; it only removes negative correction.
    one_t = np.asarray([0.7])
    low_s = np.asarray([0.05])
    hi_s = np.asarray([0.95])
    _, low = apply_fusions(one_t, low_s, params)
    _, high = apply_fusions(one_t, hi_s, params)
    if float(high[0]) < float(low[0]):
        raise FusionError("Synthetic one-sided negative-confirmation monotonicity failed")


def ensure_no_protected_paths(paths: Iterable[Path]) -> None:
    bad_tokens = ("test_pos.fasta", "test_neg.fasta", "85x85", "85_85", "protected_test")
    for p in paths:
        low = str(p).lower()
        if any(t in low for t in bad_tokens):
            raise FusionError(f"Protected-like path is forbidden in development fusion: {p}")
