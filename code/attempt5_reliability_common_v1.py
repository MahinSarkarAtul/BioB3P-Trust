#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

STAGE = "attempt5_final_anchor_reliability_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
SEEDS = [101, 202, 303, 404, 505]
N_OUTER = 5
TARGET_PRIOR = 0.50
EPS = 1e-7

# Exact authoritative parent hashes verified from the closed evidence chain.
EXPECTED = {
    "d1_lock_file_sha256": "8b78022007a3978ab416c6d2c88a7805ae92539aabda520f46ec1ac8bf2f39c4",
    "d1_lock_payload_sha256": "97244bc8a3ffc6e3ecc3826f33da74a530ddc20b520b19013f22bfbe7efdf2c9",
    "d1_audit_file_sha256": "f386d51c43950e022a44ebea04a211a9a1e1b6053564c6f4b0df4d9c046c63c2",
    "t4_oof_sha256": "35b678ebf76ba58468a1c8cde6718b61e5cdd106e16bb5324446c920a55c08a7",
    "d1_paired_sha256": "2b1acc591e091f170f9e55c02fa596f7704f6e5f152461a10a758e7ff814ae36",
    "nonlocal_lock_file_sha256": "1ce879cf4b8f94231c813df867067dbbd1570c1bf3831e5b2ab52947dd590636",
    "nonlocal_lock_payload_sha256": "c3212cadf93d93ec1c953c8e2d4dba2bd2988a3946b24e70e2fcfaca8d5774d3",
    "nonlocal_audit_file_sha256": "63c19ce63dc4bff487a07cc8ec402c8361d7451df2ebe1c7317648515b73a9f6",
    "nonlocal_q1_manifest_sha256": "0ef6ca3aced40386f5001567166413ff168b87dae04b3490b02fc6feed571533",
}

D1_LOCK_REL = Path("locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json")
D1_AUDIT_REL = Path("audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json")
D1_PAIRED_REL = Path("results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv")
T4_OOF_REL = Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv")
T4_OUTER_METRICS_REL = Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv")
STAGE4B3D_LOCK_REL = Path("locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json")
STAGE4B3D_INTEGRITY_REL = Path("audits/stage4b3d_t4_5seed_v1/STAGE4B3D_INTEGRITY_REPORT.json")

NONLOCAL_LOCK_REL = Path("locks/attempt5_nonlocalpair_final_gate_v1/ATTEMPT5_NONLOCALPAIR_FINAL_GATE_LOCK_v1.0.json")
NONLOCAL_AUDIT_REL = Path("audits/attempt5_nonlocalpair_final_gate_v1/ATTEMPT5_NONLOCALPAIR_SCREEN_AUDIT.json")
NONLOCAL_Q1_REL = Path("reports/attempt5_nonlocalpair_final_gate_v1/Q1_ASSET_MANIFEST.json")

LOCK_REL = Path("locks/attempt5_final_anchor_reliability_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_LOCK_v1.0.json")
RESULT_REL = Path("results/attempt5_final_anchor_reliability_v1")
AUDIT_REL = Path("audits/attempt5_final_anchor_reliability_v1")
REPORT_REL = Path("reports/attempt5_final_anchor_reliability_v1")

CALIBRATION_SPEC = {
    "anchor": "T4 + D1",
    "performance_search_status": "CLOSED",
    "source_view": {
        "raw": "historical T4 probability",
        "calibrated": "temperature scaling sigmoid(logit(p)/T_source)",
        "fit_data": "outer-training inner-OOF probabilities only",
        "objective": "natural-prevalence binary log loss",
        "temperature_bounds": [0.05, 20.0],
    },
    "target_prior_view": {
        "target_prior": TARGET_PRIOR,
        "raw": "fixed prior-logit shift from outer-training source prior to target prior 0.50",
        "calibrated": "prior-shifted logit followed by temperature scaling",
        "fit_data": "outer-training inner-OOF probabilities only",
        "objective": "class-balanced/target-prior binary log loss",
        "temperature_bounds": [0.05, 20.0],
    },
    "decision_invariance": (
        "D1 threshold is transformed through the same monotone probability map; hard labels must be "
        "bit-identical to the frozen raw T4+D1 decisions for every outer prediction"
    ),
    "source_retention_gate": {
        "mean_logloss_delta_temp_minus_raw_strictly_negative": True,
        "minimum_fold_wins_out_of_25": 15,
        "minimum_seed_wins_out_of_5": 4,
        "mean_brier_delta_temp_minus_raw_nonpositive": True,
    },
    "target_retention_gate": {
        "mean_weighted_logloss_delta_temp_minus_shift_strictly_negative": True,
        "minimum_fold_wins_out_of_25": 15,
        "minimum_seed_wins_out_of_5": 4,
        "mean_weighted_brier_delta_temp_minus_shift_nonpositive": True,
    },
    "ece": "adaptive/quantile ECE with 15 deterministic bins; descriptive, not a promotion gate",
    "calibration_line": "descriptive held-out intercept/slope only; never used to recalibrate the same fold",
    "bootstrap": {
        "replicates": 5000,
        "seed": 20260829,
        "unit": "unique development peptide row_index; retain all five seed-level predictions",
        "interval": "percentile 95%",
    },
}

FORBIDDEN = [
    "new representation search",
    "new model-family search",
    "new feature/K search",
    "TabPFN retraining",
    "D1 threshold refitting on outer validation labels",
    "calibration fitting on outer validation labels",
    "protected benchmark prediction",
    "protected benchmark calibration",
    "protected benchmark threshold optimization",
]

class ReliabilityError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def index_hash(idx) -> str:
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def require(path: Path, label: str = "file") -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def read_json(path: Path) -> dict:
    return json.loads(require(path).read_text(encoding="utf-8"))


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == raw:
            return
        raise ReliabilityError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = df.to_csv(index=False, float_format="%.17g")
    if path.exists():
        if path.read_text(encoding="utf-8") == raw:
            return
        raise ReliabilityError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)


def verify_self_hash(obj: dict, key: str) -> str:
    stored = obj.get(key)
    body = dict(obj)
    body.pop(key, None)
    actual = canonical_hash(body)
    if stored != actual:
        raise ReliabilityError(f"Self-hash mismatch for key={key}: stored={stored} actual={actual}")
    return str(stored)


def state_base(root: Path, seed: int, fold: int) -> Path:
    stage = "stage4b3c_tabpfn26_v1" if seed in (101, 202, 303) else "stage4b3d_t4_5seed_v1"
    return root / f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}"


def state_paths(root: Path) -> list[Path]:
    out = []
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            b = state_base(root, seed, fold)
            out.extend([b / "T4_STATE.json", b / "T4_STATE.npz"])
    return out


def load_parent_chain(root: Path, verify_state_hashes: bool = True) -> dict:
    d1_lock_path = require(root / D1_LOCK_REL, "D1 lock")
    if sha256_file(d1_lock_path) != EXPECTED["d1_lock_file_sha256"]:
        raise ReliabilityError("D1 lock file hash drift")
    d1_lock = read_json(d1_lock_path)
    payload = verify_self_hash(d1_lock, "execution_lock_sha256")
    if payload != EXPECTED["d1_lock_payload_sha256"]:
        raise ReliabilityError("Unexpected D1 lock payload")

    d1_audit_path = require(root / D1_AUDIT_REL, "D1 audit")
    if sha256_file(d1_audit_path) != EXPECTED["d1_audit_file_sha256"]:
        raise ReliabilityError("D1 audit file hash drift")
    d1_audit = read_json(d1_audit_path)
    if d1_audit.get("status") != "PASS" or d1_audit.get("decision") != "PROMOTE_D1_TARGET_PRIOR_POLICY":
        raise ReliabilityError("D1 audit is not the promoted clean PASS")
    if d1_audit.get("protected_test_loaded") is not False:
        raise ReliabilityError("D1 audit protected-test guardrail failed")
    if int(d1_audit.get("fold_level_descriptive", {}).get("D1_target_mcc_wins", -1)) != 25:
        raise ReliabilityError("D1 25/25 evidence missing")

    nonlocal_lock_path = require(root / NONLOCAL_LOCK_REL, "NonLocalPair lock")
    if sha256_file(nonlocal_lock_path) != EXPECTED["nonlocal_lock_file_sha256"]:
        raise ReliabilityError("NonLocalPair lock file hash drift")
    nonlocal_lock = read_json(nonlocal_lock_path)
    payload2 = verify_self_hash(nonlocal_lock, "lock_payload_sha256")
    if payload2 != EXPECTED["nonlocal_lock_payload_sha256"]:
        raise ReliabilityError("Unexpected NonLocalPair lock payload")

    nonlocal_audit_path = require(root / NONLOCAL_AUDIT_REL, "NonLocalPair screen audit")
    if sha256_file(nonlocal_audit_path) != EXPECTED["nonlocal_audit_file_sha256"]:
        raise ReliabilityError("NonLocalPair audit file hash drift")
    nonlocal_audit = read_json(nonlocal_audit_path)
    if nonlocal_audit.get("status") != "PASS" or nonlocal_audit.get("decision") != "DO_NOT_PROMOTE_NONLOCALPAIR":
        raise ReliabilityError("Performance-search hard-stop evidence is not the expected closure")
    if nonlocal_audit.get("protected_benchmark_accessed") is not False:
        raise ReliabilityError("NonLocalPair protected-benchmark guardrail failed")

    q1 = require(root / NONLOCAL_Q1_REL, "NonLocalPair Q1 manifest")
    if sha256_file(q1) != EXPECTED["nonlocal_q1_manifest_sha256"]:
        raise ReliabilityError("NonLocalPair Q1 manifest hash drift")

    t4 = require(root / T4_OOF_REL, "T4 five-seed OOF")
    if sha256_file(t4) != EXPECTED["t4_oof_sha256"]:
        raise ReliabilityError("T4 OOF hash drift")
    pair = require(root / D1_PAIRED_REL, "D1 paired outer table")
    if sha256_file(pair) != EXPECTED["d1_paired_sha256"]:
        raise ReliabilityError("D1 paired-table hash drift")

    if verify_state_hashes:
        artifacts = d1_lock.get("artifact_sha256", {})
        checked = 0
        for p in state_paths(root):
            rel = str(p.relative_to(root))
            exp = artifacts.get(rel)
            if exp is None:
                raise ReliabilityError(f"D1 lock does not bind required calibration source: {rel}")
            require(p, "T4 inner-OOF state")
            got = sha256_file(p)
            if got != exp:
                raise ReliabilityError(f"T4 state hash drift: {rel}")
            checked += 1
        if checked != 50:
            raise ReliabilityError("Expected 50 T4 state artifacts")

    return {
        "d1_lock": d1_lock,
        "d1_audit": d1_audit,
        "nonlocal_lock": nonlocal_lock,
        "nonlocal_audit": nonlocal_audit,
    }


def load_t4_oof(root: Path) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    df = pd.read_csv(require(root / T4_OOF_REL))
    req = {"seed", "outer_fold", "row_index", "row_id", "label", "probability", "threshold"}
    if req - set(df.columns):
        raise ReliabilityError(f"T4 OOF missing columns: {sorted(req-set(df.columns))}")
    if len(df) != EXPECTED_ROWS * len(SEEDS):
        raise ReliabilityError("T4 OOF cardinality mismatch")
    if set(df.seed.astype(int)) != set(SEEDS):
        raise ReliabilityError("T4 OOF seed universe mismatch")
    if df.duplicated(["seed", "row_index"]).any():
        raise ReliabilityError("Duplicate seed/row_index T4 OOF predictions")
    p = df.probability.to_numpy(float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ReliabilityError("T4 probabilities invalid")
    base = df[df.seed.astype(int) == SEEDS[0]].sort_values("row_index")
    if base.row_index.astype(int).tolist() != list(range(EXPECTED_ROWS)):
        raise ReliabilityError("T4 base seed row coverage mismatch")
    y = base.label.to_numpy(np.int8)
    row_ids = base.row_id.astype(str).tolist()
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise ReliabilityError("T4 class counts mismatch")
    for seed, g in df.groupby("seed", sort=True):
        g = g.sort_values("row_index")
        if g.row_index.astype(int).tolist() != list(range(EXPECTED_ROWS)):
            raise ReliabilityError(f"Incomplete T4 row coverage seed={seed}")
        if not np.array_equal(g.label.to_numpy(np.int8), y):
            raise ReliabilityError(f"T4 label drift seed={seed}")
        if g.row_id.astype(str).tolist() != row_ids:
            raise ReliabilityError(f"T4 row_id drift seed={seed}")
    return df, y, row_ids


def read_inner_oof(root: Path, d1_lock: dict, seed: int, fold: int, outer_tr: np.ndarray) -> np.ndarray:
    b = state_base(root, seed, fold)
    js, npz = b / "T4_STATE.json", b / "T4_STATE.npz"
    artifacts = d1_lock.get("artifact_sha256", {})
    for p in (js, npz):
        rel = str(p.relative_to(root))
        if artifacts.get(rel) != sha256_file(require(p)):
            raise ReliabilityError(f"Locked T4 state mismatch: {rel}")
    meta = read_json(js)
    if meta.get("outer_train_hash") != index_hash(outer_tr):
        raise ReliabilityError(f"T4 state outer-train hash mismatch seed={seed} fold={fold}")
    with np.load(npz, allow_pickle=False) as z:
        inner_oof = np.asarray(z["inner_oof"], dtype=float)
        inner_done = np.asarray(z["inner_done"], dtype=np.int8)
    if inner_oof.shape != (len(outer_tr),):
        raise ReliabilityError(f"Inner OOF shape mismatch seed={seed} fold={fold}")
    if not np.array_equal(inner_done, np.ones(3, dtype=np.int8)):
        raise ReliabilityError(f"Incomplete inner OOF seed={seed} fold={fold}")
    if not np.isfinite(inner_oof).all() or np.any((inner_oof < 0) | (inner_oof > 1)):
        raise ReliabilityError("Inner OOF probabilities invalid")
    return inner_oof


def logit(p: np.ndarray | float) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    return np.log(q) - np.log1p(-q)


def expit(z: np.ndarray | float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_logloss(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    loss = -(y*np.log(p) + (1-y)*np.log1p(-p))
    if weights is None:
        return float(np.mean(loss))
    w = np.asarray(weights, dtype=float)
    if w.shape != loss.shape or not np.isfinite(w).all() or np.any(w < 0) or float(w.sum()) <= 0:
        raise ReliabilityError("Invalid scoring weights")
    return float(np.sum(w*loss) / np.sum(w))


def target_weights(y: np.ndarray, pi: float = TARGET_PRIOR) -> np.ndarray:
    y = np.asarray(y, dtype=np.int8)
    npos = int(np.sum(y == 1)); nneg = int(np.sum(y == 0))
    if npos == 0 or nneg == 0:
        raise ReliabilityError("Target weighting requires both classes")
    w = np.empty(len(y), dtype=float)
    w[y == 1] = float(pi) / npos
    w[y == 0] = (1.0-float(pi)) / nneg
    return w


def weighted_brier(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> float:
    e = (np.asarray(p, dtype=float) - np.asarray(y, dtype=float))**2
    if weights is None:
        return float(np.mean(e))
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w*e)/np.sum(w))


def adaptive_ece(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None, bins: int = 15) -> float:
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    if len(y) != len(p) or len(y) == 0:
        raise ReliabilityError("ECE input mismatch")
    w = np.ones(len(y), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(p, kind="mergesort")
    chunks = np.array_split(order, min(int(bins), len(order)))
    total = float(np.sum(w))
    ece = 0.0
    for idx in chunks:
        if len(idx) == 0:
            continue
        ww = w[idx]; sw = float(np.sum(ww))
        if sw <= 0:
            continue
        conf = float(np.sum(ww*p[idx])/sw)
        obs = float(np.sum(ww*y[idx])/sw)
        ece += (sw/total)*abs(obs-conf)
    return float(ece)


def fit_temperature_from_logits(y: np.ndarray, z: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, dict]:
    z = np.asarray(z, dtype=float)
    lo, hi = CALIBRATION_SPEC["source_view"]["temperature_bounds"]
    def obj(log_t: float) -> float:
        t = math.exp(float(log_t))
        return binary_logloss(y, expit(z/t), weights)
    res = minimize_scalar(obj, bounds=(math.log(lo), math.log(hi)), method="bounded", options={"xatol": 1e-12, "maxiter": 1000})
    if not bool(res.success) or not np.isfinite(res.fun):
        raise ReliabilityError(f"Temperature optimization failed: {res.message}")
    t = float(math.exp(float(res.x)))
    if not (lo <= t <= hi):
        raise ReliabilityError("Temperature escaped frozen bounds")
    return t, {"temperature": t, "objective": float(res.fun), "optimizer_success": bool(res.success), "optimizer_message": str(res.message)}


def fit_temperature(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, dict]:
    return fit_temperature_from_logits(y, logit(p), weights)


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    return expit(logit(p)/float(t))


def prior_shift_delta(source_prior: float, target_prior: float = TARGET_PRIOR) -> float:
    if not (0 < source_prior < 1 and 0 < target_prior < 1):
        raise ReliabilityError("Prior shift requires priors in (0,1)")
    return float(logit(float(target_prior)) - logit(float(source_prior)))


def apply_prior_shift(p: np.ndarray, source_prior: float, target_prior: float = TARGET_PRIOR) -> np.ndarray:
    return expit(logit(p) + prior_shift_delta(source_prior, target_prior))


def apply_target_temperature(p: np.ndarray, source_prior: float, t_target: float, target_prior: float = TARGET_PRIOR) -> np.ndarray:
    z = logit(p) + prior_shift_delta(source_prior, target_prior)
    return expit(z/float(t_target))


def _inclusive_mapped_threshold(value: float) -> float:
    # Raw D1 uses >=. A monotone floating-point mapping can round an exact score tie
    # one ULP below a separately mapped threshold. Move the mapped threshold one ULP
    # downward deterministically so exact D1 boundary ties remain positive. No held-out
    # label or score is inspected to make this adjustment.
    return float(np.nextafter(float(value), -math.inf))


def transform_threshold_source(threshold: float, t_source: float) -> float:
    mapped=float(expit(np.array([float(logit(float(threshold)))/float(t_source)]))[0])
    return _inclusive_mapped_threshold(mapped)


def transform_threshold_target(threshold: float, source_prior: float, t_target: float | None = None) -> float:
    z = float(logit(float(threshold))) + prior_shift_delta(source_prior, TARGET_PRIOR)
    if t_target is not None:
        z /= float(t_target)
    mapped=float(expit(np.array([z]))[0])
    return _inclusive_mapped_threshold(mapped)


def target_mcc(sens: float, spec: float, pi: float = TARGET_PRIOR) -> float:
    tp=pi*sens; fn=pi*(1-sens); tn=(1-pi)*spec; fp=(1-pi)*(1-spec)
    d=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return float((tp*tn-fp*fn)/d) if d else 0.0


def target_threshold(y: np.ndarray, p: np.ndarray, pi: float = TARGET_PRIOR) -> tuple[float, dict]:
    y=np.asarray(y,np.int8); p=np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=1 or set(np.unique(y))!={0,1}:
        raise ReliabilityError("Threshold arrays invalid")
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ReliabilityError("Threshold probabilities invalid")
    order=np.argsort(-p,kind="mergesort"); ps=p[order]; ys=y[order]
    cum_tp=np.cumsum(ys==1,dtype=np.int64); cum_fp=np.cumsum(ys==0,dtype=np.int64)
    total_pos=int((y==1).sum()); total_neg=int((y==0).sum())
    ends=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
    thresholds=ps[ends].astype(float); tp=cum_tp[ends].astype(float); fp=cum_fp[ends].astype(float)
    fn=float(total_pos)-tp; tn=float(total_neg)-fp
    sens=tp/total_pos; spec=tn/total_neg
    thresholds=np.r_[np.nextafter(float(ps[0]),math.inf),thresholds]
    sens=np.r_[0.,sens]; spec=np.r_[1.,spec]
    vals=np.array([target_mcc(float(a),float(b),pi) for a,b in zip(sens,spec)],float)
    best=max(range(len(thresholds)), key=lambda i:(float(vals[i]),-abs(float(thresholds[i])-.5),-float(thresholds[i])))
    return float(thresholds[best]), {"target_mcc":float(vals[best]),"candidate_count":int(len(thresholds))}


def calibration_line(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> tuple[float,float]:
    y=np.asarray(y,float); z=logit(p)
    w=np.ones(len(y),float) if weights is None else np.asarray(weights,float)
    def obj(ab):
        a,b=float(ab[0]),float(ab[1]); q=expit(a+b*z)
        return binary_logloss(y,q,w)
    res=minimize(obj, x0=np.array([0.0,1.0]), method="L-BFGS-B", bounds=[(-20,20),(-10,10)], options={"maxiter":2000,"ftol":1e-14})
    if not bool(res.success) or not np.all(np.isfinite(res.x)):
        raise ReliabilityError(f"Calibration-line fit failed: {res.message}")
    return float(res.x[0]),float(res.x[1])


def proper_metrics(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> dict:
    a,b=calibration_line(y,p,weights)
    return {
        "logloss": binary_logloss(y,p,weights),
        "brier": weighted_brier(y,p,weights),
        "ece15": adaptive_ece(y,p,weights,15),
        "calibration_intercept": a,
        "calibration_slope": b,
        "auroc": float(roc_auc_score(y,p)),
        "auprc": float(average_precision_score(y,p)),
    }


def decision_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred=(np.asarray(p,float)>=float(threshold)).astype(np.int8)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    se=float(tp/(tp+fn)); sp=float(tn/(tn+fp))
    return {"mcc":float(matthews_corrcoef(y,pred)),"target_mcc":target_mcc(se,sp),"sensitivity":se,"specificity":sp,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}


def gate_from_tables(fold: pd.DataFrame, seed: pd.DataFrame, prefix: str) -> dict:
    # prefix is source or target; deltas are calibrated minus baseline, so negative proper-score deltas improve.
    log_col=f"{prefix}_delta_logloss"
    brier_col=f"{prefix}_delta_brier"
    seed_col=f"{prefix}_delta_logloss"
    fold_wins=int(np.sum(fold[log_col].to_numpy(float)<-1e-12))
    seed_wins=int(np.sum(seed[seed_col].to_numpy(float)<-1e-12))
    mean_log=float(fold[log_col].mean()); mean_brier=float(fold[brier_col].mean())
    passed=bool(mean_log<0 and fold_wins>=15 and seed_wins>=4 and mean_brier<=0)
    return {"mean_logloss_delta":mean_log,"mean_brier_delta":mean_brier,"fold_wins":fold_wins,"seed_wins":seed_wins,"pass":passed}


def self_test() -> None:
    rng=np.random.default_rng(123)
    y=np.array([0]*160+[1]*40,np.int8)
    latent=np.r_[rng.normal(-2,1,160),rng.normal(1,1,40)]
    p=expit(latent*1.7)
    t,meta=fit_temperature(y,p)
    assert 0.05<=t<=20 and meta["optimizer_success"]
    thr,_=target_threshold(y,p)
    p2=apply_temperature(p,t); thr2=transform_threshold_source(thr,t)
    assert np.array_equal(p>=thr,p2>=thr2)
    sp=float(y.mean()); shifted=apply_prior_shift(p,sp,.5); tw=target_weights(y,.5)
    tt,_=fit_temperature_from_logits(y,logit(p)+prior_shift_delta(sp,.5),tw); shifted2=apply_target_temperature(p,sp,tt,.5)
    thr3=transform_threshold_target(thr,sp,tt)
    assert np.array_equal(p>=thr,shifted2>=thr3)
    m=proper_metrics(y,p); mt=proper_metrics(y,shifted2,tw)
    assert all(np.isfinite(list(m.values()))) and all(np.isfinite(list(mt.values())))
    print("ATTEMPT5 RELIABILITY COMMON SELF-TEST: PASS")
    print("Monotone threshold invariance : PASS")
    print("Source/target score functions : PASS")
    print("Protected benchmark           : NOT ACCESSED")

if __name__ == "__main__":
    self_test()
