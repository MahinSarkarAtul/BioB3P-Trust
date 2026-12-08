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
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)

import attempt5_uncertainty_common_v1 as uq
import attempt5_biofusion_common_v1_2 as bio

STAGE = "attempt5_similarity_stratified_robustness_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_BIO_COMMON_SHA256 = "0b86bcd43662351cfa940f47ca1ffce6107239772d0b560e014ef49ef144d566"
EXPECTED_UNCERTAINTY_LOCK_PAYLOAD = "ed619ceb3d6418c574cd0e66829b833e5408c36f2c6c713a9ba2cccfc831ffc2"

SEEDS = [101, 202, 303, 404, 505]
N_OUTER = 5
TARGET_PRIOR = 0.50
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA20)}
TOP_K = 128
BLOCK_SIZE = 384
TRAIN_QUANTILES = [0.25, 0.50, 0.75]
STRATA = ["S1_LOW", "S2_MIDLOW", "S3_MIDHIGH", "S4_HIGH"]
BOOT_REPS = 5000
BOOT_SEED = 20260829

BIO_COMMON_REL = Path("code/attempt5_biofusion_common_v1_2.py")
UNC_COMMON_REL = Path("code/attempt5_uncertainty_common_v1.py")
UNC_LOCK_REL = Path("locks/attempt5_final_anchor_uncertainty_v1/ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_LOCK_v1.0.json")
UNC_AUDIT_REL = Path("audits/attempt5_final_anchor_uncertainty_v1/ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_AUDIT.json")
UNC_Q1_REL = Path("reports/attempt5_final_anchor_uncertainty_v1/UNCERTAINTY_Q1_CLOSURE.json")
UNC_OOF_REL = Path("results/attempt5_final_anchor_uncertainty_v1/UNCERTAINTY_OOF_PREDICTIONS.csv")
AMEND_REL = Path("audits/attempt5_final_anchor_reliability_amendment_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_TECHNICAL_AMENDMENT_v1.0.1.json")
AMEND_TABLE_REL = Path("audits/attempt5_final_anchor_reliability_amendment_v1/TABLE_D1_FULL_PRECISION_THRESHOLD_RECONSTRUCTION.csv")
T4_OOF_REL = Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv")

LOCK_REL = Path(f"locks/{STAGE}/ATTEMPT5_SIMILARITY_ROBUSTNESS_LOCK_v1.0.json")
CACHE_REL = Path(f"cache/{STAGE}")
TOPK_REL = CACHE_REL / "KMER23_TOP128_NEIGHBORS.npz"
FINGERPRINT_REL = CACHE_REL / "DEVELOPMENT_SEQUENCE_FINGERPRINTS.csv"
CACHE_AUDIT_REL = CACHE_REL / "ATTEMPT5_SIMILARITY_CACHE_AUDIT.json"
RESULT_REL = Path(f"results/{STAGE}")
AUDIT_REL = Path(f"audits/{STAGE}")
REPORT_REL = Path(f"reports/{STAGE}")

SIMILARITY_SPEC = {
    "anchor": "frozen T4 + D1; raw T4 probability; no model or threshold change",
    "sequence_support_measure": {
        "name": "equal-weighted contiguous 2-mer + 3-mer cosine support similarity",
        "definition": (
            "For each sequence, contiguous 2-mer and 3-mer count vectors are separately L2-normalized, "
            "each family is scaled by 1/sqrt(2), and the concatenated vector cosine is used. "
            "This is a k-mer neighborhood similarity, NOT sequence identity."
        ),
        "dimensions": {"2mer": 400, "3mer": 8000, "combined": 8400},
        "top_k_global_neighbors": TOP_K,
        "top_k_exactness_rule": (
            "Within each fold, the first neighbor in the globally exact top-K list that belongs to "
            "the outer-training set is the exact training-support maximum provided at least one "
            "training neighbor occurs in top-K; otherwise fail closed."
        ),
        "labels_used_to_construct_similarity": False,
    },
    "fold_policy": {
        "outer_validation": "existing frozen T4 outer fold only",
        "support_pool": "complement outer-training rows only",
        "self_match": "excluded",
        "stratum_boundaries": (
            "q25/q50/q75 of OUTER-TRAINING rows' own nearest-neighbor support similarities, "
            "computed with labels unused"
        ),
        "tie_rules": "S1 <= q25; S2 (q25,q50]; S3 (q50,q75]; S4 > q75",
        "strata": STRATA,
        "minimum_rows_per_outer_stratum": 20,
    },
    "primary_signal_gate": {
        "similarity_risk_score": "-support_similarity; larger means less supported / higher putative risk",
        "mean_fold_error_detection_auroc_gt_0_5": True,
        "minimum_error_detection_fold_wins": 15,
        "mean_fold_error_S1_minus_S4_gt_0": True,
        "minimum_S1_worse_error_fold_wins": 15,
        "minimum_S1_worse_error_seed_wins": 4,
        "decision_positive": "SIMILARITY_RISK_SIGNAL_SUPPORTED",
        "decision_negative": "SIMILARITY_RISK_SIGNAL_NOT_SUPPORTED",
    },
    "low_similarity_uncertainty_gate": {
        "subset": "S1_LOW only",
        "score": "negative frozen D1 logit-margin confidence",
        "mean_fold_error_detection_auroc_gt_0_5": True,
        "minimum_fold_wins": 15,
        "minimum_seed_wins": 4,
        "decision_positive": "UNCERTAINTY_REMAINS_INFORMATIVE_IN_LOW_SIMILARITY",
        "decision_negative": "LOW_SIMILARITY_UNCERTAINTY_NOT_SUPPORTED",
    },
    "reporting": {
        "primary_comparison": "S1_LOW versus S4_HIGH",
        "metrics": [
            "error_rate", "target_prior_MCC", "AUROC", "source_AUPRC",
            "sensitivity", "specificity", "balanced_accuracy",
            "mean_D1_logit_margin", "similarity_error_detection_AUROC",
            "low_similarity_uncertainty_error_detection_AUROC",
        ],
        "bootstrap": {
            "replicates": BOOT_REPS,
            "seed": BOOT_SEED,
            "unit": "unique development peptide row_index; retain all five repeated-seed records and fixed fold-specific strata",
            "interval": "percentile 95%",
        },
    },
    "forbidden": [
        "TabPFN retraining", "new representation search", "new feature/K search",
        "new D1 threshold fitting", "new uncertainty score search",
        "similarity threshold tuning using outer labels", "protected benchmark prediction",
        "protected benchmark similarity analysis", "protected benchmark threshold tuning",
    ],
    "protected_benchmark_accessed": False,
}

class SimilarityError(RuntimeError):
    pass

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def canonical_hash(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))

def require(path: Path, label: str = "file") -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path

def read_json(path: Path) -> dict:
    return json.loads(require(path).read_text(encoding="utf-8"))

def verify_self_hash(obj: dict, key: str) -> str:
    stored = obj.get(key)
    body = dict(obj)
    body.pop(key, None)
    actual = canonical_hash(body)
    if stored != actual:
        raise SimilarityError(f"Self-hash mismatch {key}: stored={stored} actual={actual}")
    return str(stored)

def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == raw:
            return
        raise SimilarityError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)

def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = df.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    if path.exists():
        if path.read_text(encoding="utf-8") == raw:
            return
        raise SimilarityError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)

def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    if path.exists():
        old = sha256_file(path)
        new = sha256_file(tmp)
        if old == new:
            tmp.unlink()
            return
        tmp.unlink()
        raise SimilarityError(f"Refusing to overwrite non-identical cache: {path}")
    os.replace(tmp, path)

def sequence_sha(seq: str) -> str:
    return sha256_text(str(seq).strip().upper())

def load_development(root: Path):
    bio_path = require(root / BIO_COMMON_REL, "BioFusion common")
    if sha256_file(bio_path) != EXPECTED_BIO_COMMON_SHA256:
        raise SimilarityError("Authoritative BioFusion common code hash drift")
    base = bio.load_data(root, True)
    man = base.manifest.reset_index(drop=True)
    req = {"row_id", "canonical_sequence"}
    if req - set(man.columns):
        raise SimilarityError(f"Development manifest missing columns: {sorted(req-set(man.columns))}")
    if len(man) != EXPECTED_ROWS:
        raise SimilarityError(f"Development row count drift: {len(man)}")
    y = np.asarray(base.y, dtype=np.int8)
    if y.shape != (EXPECTED_ROWS,):
        raise SimilarityError("Development label vector shape drift")
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise SimilarityError("Development class counts drift")
    ids = man.row_id.astype(str).to_numpy()
    seqs = man.canonical_sequence.astype(str).str.strip().str.upper().to_numpy()
    if not all(x.startswith("BTR_") for x in ids):
        raise SimilarityError("Unexpected non-development row_id encountered")
    if len(set(ids.tolist())) != EXPECTED_ROWS:
        raise SimilarityError("Development row_id duplicate")
    for s in seqs:
        bad = set(s) - set(AA20)
        if bad:
            raise SimilarityError(f"Noncanonical residues in development sequence: {sorted(bad)}")
        if len(s) < 5 or len(s) > 50:
            raise SimilarityError(f"Sequence length outside frozen development contract: {len(s)}")
    return base, man, y, ids, seqs

def development_fingerprint(ids: np.ndarray, seqs: np.ndarray) -> tuple[pd.DataFrame, str]:
    df = pd.DataFrame({
        "row_index": np.arange(len(ids), dtype=np.int64),
        "row_id": ids.astype(str),
        "length": np.array([len(s) for s in seqs], dtype=np.int64),
        "sequence_sha256": [sequence_sha(s) for s in seqs],
    })
    payload = "\n".join(
        f"{int(r.row_index)}\t{r.row_id}\t{int(r.length)}\t{r.sequence_sha256}"
        for r in df.itertuples(index=False)
    ) + "\n"
    return df, sha256_text(payload)

def load_parent_uncertainty(root: Path) -> dict:
    unc_common = require(root / UNC_COMMON_REL, "uncertainty common")
    lock = read_json(require(root / UNC_LOCK_REL, "uncertainty lock"))
    if verify_self_hash(lock, "lock_payload_sha256") != EXPECTED_UNCERTAINTY_LOCK_PAYLOAD:
        raise SimilarityError("Unexpected uncertainty lock payload")
    bound = lock.get("input_and_code_sha256", {})
    rel_unc_common = str(UNC_COMMON_REL)
    expected_common = bound.get(rel_unc_common)
    if expected_common is None or sha256_file(unc_common) != expected_common:
        raise SimilarityError("Uncertainty common drift from its own frozen lock")

    aud = read_json(require(root / UNC_AUDIT_REL, "uncertainty audit"))
    if aud.get("status") != "PASS":
        raise SimilarityError("Parent uncertainty stage did not PASS")
    if aud.get("selective_uncertainty_decision") != "SELECTIVE_UNCERTAINTY_SIGNAL_SUPPORTED":
        raise SimilarityError("Expected positive parent uncertainty closure")
    if aud.get("protected_benchmark_accessed") is not False:
        raise SimilarityError("Parent uncertainty benchmark guardrail failed")
    q1 = read_json(require(root / UNC_Q1_REL, "uncertainty Q1 closure"))
    if q1.get("selective_uncertainty_decision") != "SELECTIVE_UNCERTAINTY_SIGNAL_SUPPORTED":
        raise SimilarityError("Uncertainty Q1 closure drift")
    if q1.get("protected_benchmark_accessed") is not False:
        raise SimilarityError("Uncertainty Q1 benchmark guardrail failed")
    amendment = read_json(require(root / AMEND_REL, "reliability threshold amendment"))
    if amendment.get("status") != "PASS" or amendment.get("scientific_change") is not False:
        raise SimilarityError("Reliability threshold amendment not clean")
    if amendment.get("parent_confusion_matrices_reproduced") != 25:
        raise SimilarityError("Reliability amendment did not reproduce 25/25 D1 parent confusions")
    return {"uncertainty_lock": lock, "uncertainty_audit": aud, "uncertainty_q1": q1, "amendment": amendment}

def load_uncertainty_oof(root: Path, ids: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    df = pd.read_csv(require(root / UNC_OOF_REL, "uncertainty OOF"))
    req = {
        "seed", "outer_fold", "row_index", "row_id", "label", "raw_probability",
        "D1_threshold_full_precision", "D1_pred_label", "error",
        "confidence_logit_margin",
    }
    if req - set(df.columns):
        raise SimilarityError(f"Uncertainty OOF missing {sorted(req-set(df.columns))}")
    if len(df) != EXPECTED_ROWS * len(SEEDS):
        raise SimilarityError("Uncertainty OOF row count drift")
    if df.duplicated(["seed", "row_index"]).any():
        raise SimilarityError("Duplicate uncertainty OOF seed-row")
    for seed, g in df.groupby("seed", sort=True):
        g = g.sort_values("row_index")
        if g.row_index.astype(int).tolist() != list(range(EXPECTED_ROWS)):
            raise SimilarityError(f"Uncertainty row coverage drift seed={seed}")
        if g.row_id.astype(str).tolist() != ids.astype(str).tolist():
            raise SimilarityError(f"Uncertainty row_id drift seed={seed}")
        if not np.array_equal(g.label.to_numpy(np.int8), y):
            raise SimilarityError(f"Uncertainty labels drift seed={seed}")
        if set(g.outer_fold.astype(int)) != set(range(1, N_OUTER + 1)):
            raise SimilarityError(f"Uncertainty outer-fold universe drift seed={seed}")
    if not np.array_equal(df.error.to_numpy(np.int8), (df.D1_pred_label.to_numpy(np.int8) != df.label.to_numpy(np.int8)).astype(np.int8)):
        raise SimilarityError("Stored uncertainty error indicator drift")
    return df

def kmer23_matrix(seqs: np.ndarray) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    scale = 1.0 / math.sqrt(2.0)
    offset3 = 400
    for i, seq in enumerate(seqs):
        c2 = {}
        c3 = {}
        for j in range(len(seq) - 1):
            idx = AA_INDEX[seq[j]] * 20 + AA_INDEX[seq[j + 1]]
            c2[idx] = c2.get(idx, 0) + 1
        for j in range(len(seq) - 2):
            idx = AA_INDEX[seq[j]] * 400 + AA_INDEX[seq[j + 1]] * 20 + AA_INDEX[seq[j + 2]]
            c3[idx] = c3.get(idx, 0) + 1
        n2 = math.sqrt(sum(v * v for v in c2.values()))
        n3 = math.sqrt(sum(v * v for v in c3.values()))
        if n2 <= 0 or n3 <= 0:
            raise SimilarityError("Unexpected empty k-mer family")
        for k, v in c2.items():
            rows.append(i); cols.append(k); vals.append(scale * v / n2)
        for k, v in c3.items():
            rows.append(i); cols.append(offset3 + k); vals.append(scale * v / n3)
    X = sparse.csr_matrix(
        (np.asarray(vals, np.float64), (np.asarray(rows), np.asarray(cols))),
        shape=(len(seqs), 8400),
        dtype=np.float64,
    )
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    if not np.allclose(norms, 1.0, atol=1e-12):
        raise SimilarityError("Combined k-mer row normalization failure")
    return X

def exact_topk_neighbors(X: sparse.csr_matrix, k: int = TOP_K, block_size: int = BLOCK_SIZE):
    n = X.shape[0]
    if k >= n:
        raise SimilarityError("top-k must be smaller than dataset size")
    top_idx = np.empty((n, k), dtype=np.int32)
    top_sim = np.empty((n, k), dtype=np.float64)
    all_idx = np.arange(n, dtype=np.int64)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        S = (X[start:stop] @ X.T).toarray()
        for bi, i in enumerate(range(start, stop)):
            s = np.asarray(S[bi], dtype=np.float64)
            s[i] = -np.inf
            part = np.argpartition(-s, k - 1)[:k]
            cutoff = float(np.min(s[part]))
            cand = np.flatnonzero(s >= cutoff)
            order = np.lexsort((cand, -s[cand]))
            chosen = cand[order][:k]
            if len(chosen) != k:
                raise SimilarityError("Unable to construct exact deterministic top-k")
            top_idx[i] = chosen.astype(np.int32)
            top_sim[i] = s[chosen]
        print(f"[SIM-CACHE] exact top-{k}: {stop}/{n}", flush=True)
    if not np.isfinite(top_sim).all() or np.any(top_sim < -1e-12) or np.any(top_sim > 1 + 1e-12):
        raise SimilarityError("Invalid k-mer similarities")
    return top_idx, np.clip(top_sim, 0.0, 1.0)

def support_from_topk(top_idx: np.ndarray, top_sim: np.ndarray, train_mask: np.ndarray):
    n, k = top_idx.shape
    nearest_idx = np.full(n, -1, dtype=np.int32)
    nearest_sim = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        for jpos in range(k):
            j = int(top_idx[i, jpos])
            if bool(train_mask[j]) and j != i:
                nearest_idx[i] = j
                nearest_sim[i] = float(top_sim[i, jpos])
                break
    return nearest_idx, nearest_sim

def fold_support(top_idx: np.ndarray, top_sim: np.ndarray, val_idx: np.ndarray):
    n = top_idx.shape[0]
    train_mask = np.ones(n, dtype=bool)
    train_mask[np.asarray(val_idx, dtype=np.int64)] = False
    nn_idx, nn_sim = support_from_topk(top_idx, top_sim, train_mask)
    if np.any(nn_idx[train_mask] < 0) or np.any(~np.isfinite(nn_sim[train_mask])):
        raise SimilarityError("top-K insufficient to recover outer-training self-support")
    if np.any(nn_idx[val_idx] < 0) or np.any(~np.isfinite(nn_sim[val_idx])):
        raise SimilarityError("top-K insufficient to recover validation-to-training support")
    train_support = nn_sim[train_mask]
    q25, q50, q75 = np.quantile(train_support, TRAIN_QUANTILES, method="linear")
    vals = nn_sim[val_idx]
    strata = np.empty(len(vals), dtype=object)
    strata[vals <= q25] = "S1_LOW"
    strata[(vals > q25) & (vals <= q50)] = "S2_MIDLOW"
    strata[(vals > q50) & (vals <= q75)] = "S3_MIDHIGH"
    strata[vals > q75] = "S4_HIGH"
    return {
        "train_mask": train_mask,
        "nearest_idx_all": nn_idx,
        "nearest_sim_all": nn_sim,
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "val_similarity": vals.astype(np.float64),
        "val_nearest_idx": nn_idx[val_idx].astype(np.int32),
        "val_stratum": strata.astype(str),
    }

def target_mcc(sens: float, spec: float, pi: float = TARGET_PRIOR) -> float:
    tp = pi * sens
    fn = pi * (1 - sens)
    tn = (1 - pi) * spec
    fp = (1 - pi) * (1 - spec)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den else float("nan")

def decision_metrics(y, pred) -> dict:
    y = np.asarray(y, np.int8)
    pred = np.asarray(pred, np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    return {
        "n": int(len(y)),
        "positive": int((y == 1).sum()),
        "negative": int((y == 0).sum()),
        "error_rate": float(np.mean(y != pred)),
        "mcc_source": float(matthews_corrcoef(y, pred)) if len(np.unique(y)) == 2 else float("nan"),
        "target_mcc": target_mcc(sens, spec),
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": float((sens + spec) / 2.0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def ranking_metrics(y, p) -> dict:
    y = np.asarray(y, np.int8)
    p = np.asarray(p, np.float64)
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
    }

def safe_error_auroc(errors, risk_score) -> float:
    e = np.asarray(errors, np.int8)
    s = np.asarray(risk_score, np.float64)
    if len(np.unique(e)) < 2:
        return float("nan")
    return float(roc_auc_score(e, s))

def safe_spearman(x, y) -> float:
    r = spearmanr(np.asarray(x, float), np.asarray(y, float)).statistic
    return float(r) if np.isfinite(r) else float("nan")

def load_cache(root: Path):
    aud = read_json(require(root / CACHE_AUDIT_REL, "similarity cache audit"))
    if aud.get("status") != "PASS" or aud.get("protected_benchmark_accessed") is not False:
        raise SimilarityError("Similarity cache audit not clean")
    if aud.get("top_k") != TOP_K:
        raise SimilarityError("Similarity cache top-K drift")
    if sha256_file(require(root / TOPK_REL)) != aud["artifact_sha256"][str(TOPK_REL)]:
        raise SimilarityError("Similarity top-K cache hash drift")
    if sha256_file(require(root / FINGERPRINT_REL)) != aud["artifact_sha256"][str(FINGERPRINT_REL)]:
        raise SimilarityError("Sequence fingerprint hash drift")
    with np.load(root / TOPK_REL, allow_pickle=False) as z:
        idx = np.asarray(z["neighbor_index"], dtype=np.int32)
        sim = np.asarray(z["neighbor_similarity"], dtype=np.float64)
    if idx.shape != (EXPECTED_ROWS, TOP_K) or sim.shape != (EXPECTED_ROWS, TOP_K):
        raise SimilarityError("Top-K cache shape drift")
    if not np.isfinite(sim).all():
        raise SimilarityError("Non-finite top-K similarities")
    return aud, idx, sim

def bootstrap_cluster_metrics(pred: pd.DataFrame, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> dict:
    """
    Unique-peptide clustered bootstrap using additive row-level contributions.
    All five repeated-seed records for a sampled row_index are retained together.
    AUROC quantities are assessed with the locked 25-fold/5-seed consistency gates
    rather than recomputed inside every bootstrap replicate.
    """
    d = pred.sort_values(["row_index", "seed"]).copy()
    counts = d.groupby("row_index").size()
    if len(counts) != EXPECTED_ROWS or not np.all(counts.to_numpy() == len(SEEDS)):
        raise SimilarityError("Bootstrap cluster structure drift")

    # Per-record indicators.
    is1 = (d.similarity_stratum.to_numpy(str) == "S1_LOW")
    is4 = (d.similarity_stratum.to_numpy(str) == "S4_HIGH")
    y = d.label.to_numpy(np.int8)
    pr = d.D1_pred_label.to_numpy(np.int8)
    err = d.error.to_numpy(np.int8)

    # Additive contributions per record:
    # n1,e1,tn1,fp1,fn1,tp1,n4,e4,tn4,fp4,fn4,tp4
    rec = np.column_stack([
        is1.astype(float),
        (is1 & (err == 1)).astype(float),
        (is1 & (y == 0) & (pr == 0)).astype(float),
        (is1 & (y == 0) & (pr == 1)).astype(float),
        (is1 & (y == 1) & (pr == 0)).astype(float),
        (is1 & (y == 1) & (pr == 1)).astype(float),
        is4.astype(float),
        (is4 & (err == 1)).astype(float),
        (is4 & (y == 0) & (pr == 0)).astype(float),
        (is4 & (y == 0) & (pr == 1)).astype(float),
        (is4 & (y == 1) & (pr == 0)).astype(float),
        (is4 & (y == 1) & (pr == 1)).astype(float),
    ])
    row_contrib = rec.reshape(EXPECTED_ROWS, len(SEEDS), rec.shape[1]).sum(axis=1)

    rng = np.random.default_rng(seed)
    delta_err = np.empty(reps, dtype=np.float64)
    delta_mcc = np.empty(reps, dtype=np.float64)
    risk_ratio = np.empty(reps, dtype=np.float64)

    def _tmcc(tn, fp, fn, tp):
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        return target_mcc(float(sens), float(spec))

    for b in range(reps):
        sample = rng.integers(0, EXPECTED_ROWS, size=EXPECTED_ROWS)
        w = np.bincount(sample, minlength=EXPECTED_ROWS).astype(np.float64)
        z = w @ row_contrib
        n1,e1,tn1,fp1,fn1,tp1,n4,e4,tn4,fp4,fn4,tp4 = z
        r1 = e1 / n1
        r4 = e4 / n4
        delta_err[b] = r1 - r4
        risk_ratio[b] = r1 / r4 if r4 > 0 else float("nan")
        delta_mcc[b] = _tmcc(tn1,fp1,fn1,tp1) - _tmcc(tn4,fp4,fn4,tp4)

    out = {}
    for name, arr in {
        "delta_error_S1_minus_S4": delta_err,
        "risk_ratio_error_S1_over_S4": risk_ratio,
        "delta_target_mcc_S1_minus_S4": delta_mcc,
    }.items():
        a = np.asarray(arr, float)
        a = a[np.isfinite(a)]
        out[name] = {
            "mean": float(np.mean(a)),
            "ci95_low": float(np.percentile(a, 2.5)),
            "ci95_high": float(np.percentile(a, 97.5)),
        }
    return {
        "replicates": int(reps),
        "seed": int(seed),
        "unit": "unique peptide row_index; all five repeated-seed records and fixed fold-specific similarity strata retained",
        "note": "Bootstrap is reserved for additive S1-vs-S4 risk/performance contrasts; AUROC evidence uses the predeclared 25-fold/5-seed consistency gates.",
        "metrics": out,
    }

def self_test() -> None:
    seqs = np.array([
        "ACDEFG", "ACDEFA", "ACDFFG", "VVVVVV", "VVVVVA",
        "KKKKKK", "KKKKKR", "MNPQRS", "MNPQRT", "WYACDE",
    ], dtype=object)
    X = kmer23_matrix(seqs)
    dense = (X @ X.T).toarray()
    if not np.allclose(dense, dense.T, atol=1e-12):
        raise AssertionError("Similarity symmetry")
    idx, sim = exact_topk_neighbors(X, k=4, block_size=5)
    for i in range(len(seqs)):
        full = dense[i].copy()
        full[i] = -np.inf
        order = np.lexsort((np.arange(len(seqs)), -full))
        if not np.array_equal(idx[i], order[:4]):
            raise AssertionError("Exact top-k self-test")
    val = np.array([0, 3], dtype=np.int64)
    fs = fold_support(idx, sim, val)
    assert len(fs["val_stratum"]) == 2
    y = np.array([0, 0, 1, 1], np.int8)
    pr = np.array([0, 1, 1, 1], np.int8)
    m = decision_metrics(y, pr)
    assert np.isfinite(m["target_mcc"])
    print("ATTEMPT5 SIMILARITY COMMON SELF-TEST: PASS")
    print("2-mer + 3-mer cosine construction : PASS")
    print("Exact deterministic top-K          : PASS")
    print("Train-only support stratification  : PASS")
    print("Protected benchmark                : NOT ACCESSED")

if __name__ == "__main__":
    self_test()
