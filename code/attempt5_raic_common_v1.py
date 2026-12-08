#!/usr/bin/env python3
"""
BioB3P-Trust — RAIC/RAG common utilities v1.0.0

Faculty-requested post-protected retrieval-augmented in-context classification
branch. Development-only. The already-opened 85+85 protected benchmark is
forbidden here.

This module intentionally reuses the authoritative project implementation in
`code/attempt5_biofusion_common_v1_2.py` for:
  - development data loading/integrity checks;
  - fold-local imputation/variance/scaling/MI700;
  - TabPFN V2.6 construction/checkpoint verification;
  - frozen historical T4 inner/outer OOF predictions;
  - the promoted D1 exact target-prior score-boundary rule.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

STAGE = "attempt5_raic_balanced_retrieval_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

SEEDS = [101, 202, 303, 404, 505]
N_OUTER = 5
N_INNER = 3
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_FUSION_DIM = 2121
ESM_START = 841
ESM_DIM = 1280
MI_K = 700
LOCAL_K_PER_CLASS = 16
LOCAL_CONTEXT_N = 32
TARGET_PRIOR = 0.50

EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_V26_SHA = "0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a"
EXPECTED_D1_LOCK_SHA = "8b78022007a3978ab416c6d2c88a7805ae92539aabda520f46ec1ac8bf2f39c4"
EXPECTED_D1_AUDIT_SHA = "f386d51c43950e022a44ebea04a211a9a1e1b6053564c6f4b0df4d9c046c63c2"

BIO_COMMON_REL = Path("code/attempt5_biofusion_common_v1_2.py")
D1_LOCK_REL = Path("locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json")
D1_AUDIT_REL = Path("audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json")
T4_OOF_REL = Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv")
SUPPORT_REL = Path("results/attempt5_similarity_stratified_robustness_v1/SIMILARITY_SUPPORT_OOF.csv")

LOCK_REL = Path(f"locks/{STAGE}/ATTEMPT5_RAIC_PROTOCOL_LOCK_v1.0.json")
AUDIT_REL = Path(f"audits/{STAGE}")
RESULT_REL = Path(f"results/{STAGE}")
REPORT_REL = Path(f"reports/{STAGE}")
INPUT_REL = Path(f"inputs/{STAGE}")

GEOMETRY_AUDIT_REL = AUDIT_REL / "ATTEMPT5_RAIC_GEOMETRY_PREFLIGHT_v1.0.json"
GEOMETRY_CSV_REL = RESULT_REL / "preflight/RAIC_GEOMETRY_QUERY_DIAGNOSTICS.csv"
CANARY_AUDIT_REL = AUDIT_REL / "ATTEMPT5_RAIC_RUNTIME_CANARY_v1.0.json"
SEED101_GATE_REL = REPORT_REL / "ATTEMPT5_RAIC_SEED101_GATE_v1.0.json"
FINAL_Q1_REL = REPORT_REL / "ATTEMPT5_RAIC_FINAL_Q1_v1.0.json"

META_FEATURES = [
    "global_logit",
    "local_logit",
    "mi_support_margin",
    "esm_support_margin",
    "mi_positive_kth_distance",
    "esm_positive_kth_similarity",
    "view_direction_agreement",
]

BOOT_REPS = 10000
BOOT_SEED = 20260831
SCIENTIFIC_BATCH_SIZE = 64
TECHNICAL_AMENDMENT_VERSION = "1.0.1"
TECH_AMENDMENT_REL = Path(f"locks/{STAGE}/ATTEMPT5_RAIC_TECHNICAL_AMENDMENT_v1.0.1.json")

# Seed-101 early-stop gate. This is intentionally directional and strict enough
# to avoid spending the remaining four seeds on a branch that does not even
# separate retrieval relevance from balance-only exposure.
SEED101_GATE_RULE = {
    "mean_delta_target_mcc_R1_minus_RANDOM_must_be_gt": 0.0,
    "mean_delta_auprc_R1_minus_RANDOM_must_be_gt": 0.0,
    "mean_delta_target_mcc_R2_minus_T4_must_be_gt": 0.0,
    "mean_delta_auprc_R2_minus_T4_must_be_ge": -0.002,
}

FULL_PROMOTION_RULE = {
    "bootstrap_delta_target_mcc_R2_minus_T4_95ci_low_must_be_gt": 0.0,
    "seed_wins_target_mcc_R2_vs_T4_must_be_ge": 4,
    "mean_delta_auprc_R2_minus_T4_must_be_ge": -0.002,
    "mean_delta_auroc_R2_minus_T4_must_be_ge": -0.002,
    "retrieval_relevance_mean_delta_target_mcc_R1_minus_RANDOM_must_be_gt": 0.0,
    "retrieval_relevance_mean_delta_auprc_R1_minus_RANDOM_must_be_gt": 0.0,
    "retrieval_relevance_seed_wins_target_mcc_R1_vs_RANDOM_must_be_ge": 4,
    "low_support_S1_S2_delta_target_mcc_R2_minus_T4_must_be_gt": 0.0,
}


class RAICError(RuntimeError):
    pass


@contextmanager
def suppress_known_tabpfn_futurewarning():
    """Suppress only the known TabPFN 8.4 auto_scale_n_estimators deprecation spam.

    Unexpected warnings remain visible. This is a display-only technical guardrail;
    it does not change model parameters or predictions.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"auto_scale_n_estimators is deprecated and will be removed in v9\..*",
            category=FutureWarning,
        )
        yield


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def canonical_hash(o: Any) -> str:
    raw = json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def stable_seed(*parts: int) -> int:
    v = int(hashlib.sha256("|".join(map(str, map(int, parts))).encode()).hexdigest()[:8], 16)
    return v % 2_000_000_000 + 1


def require(p: Path, label: str = "file") -> Path:
    if not p.is_file():
        raise FileNotFoundError(f"Missing {label}: {p}")
    return p


def read_json(p: Path) -> dict:
    return json.loads(require(p).read_text())


def atomic_json(p: Path, o: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(o, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    if p.exists():
        if p.read_text() == raw:
            return
        raise RAICError(f"Refusing to overwrite non-identical artifact: {p}")
    t = p.with_name(p.name + f".tmp.{os.getpid()}")
    t.write_text(raw)
    os.replace(t, p)


def atomic_csv(p: Path, df: pd.DataFrame) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = df.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    if p.exists():
        if p.read_text() == raw:
            return
        raise RAICError(f"Refusing to overwrite non-identical artifact: {p}")
    t = p.with_name(p.name + f".tmp.{os.getpid()}")
    t.write_text(raw)
    os.replace(t, p)


def logit(p: np.ndarray | Iterable[float] | float) -> np.ndarray:
    a = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(a) - np.log1p(-a)


def sigmoid(x: np.ndarray | Iterable[float] | float) -> np.ndarray:
    a = np.asarray(x, float)
    out = np.empty_like(a, dtype=float)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    ea = np.exp(a[~pos])
    out[~pos] = ea / (1.0 + ea)
    return out


def parse_ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v.strip()]


def load_bio(root: Path):
    # Script is installed beside attempt5_biofusion_common_v1_2.py in code/.
    import attempt5_biofusion_common_v1_2 as bio

    if sha256_file(require(root / BIO_COMMON_REL, "authoritative BioFusion common")) != sha256_file(Path(bio.__file__).resolve()):
        raise RAICError("Imported BioFusion common does not match project code file")
    bundle = bio.load_data(root, True)
    if bio.dataset_signature(bundle.manifest) != EXPECTED_DATASET_SIGNATURE:
        raise RAICError("Development dataset signature drift")
    if not np.array_equal(bundle.manifest.row_index.to_numpy(int), np.arange(EXPECTED_ROWS, dtype=int)):
        raise RAICError("row_index must be the authoritative 0..7120 array index")
    env = bio.check_env()
    ckpt = bio.find_v26_checkpoint()
    if sha256_file(ckpt) != EXPECTED_V26_SHA:
        raise RAICError("Frozen TabPFN V2.6 checkpoint drift")

    d1_lock = require(root / D1_LOCK_REL, "D1 decision lock")
    d1_audit = require(root / D1_AUDIT_REL, "D1 audit")
    if sha256_file(d1_lock) != EXPECTED_D1_LOCK_SHA:
        raise RAICError("D1 lock SHA drift")
    if sha256_file(d1_audit) != EXPECTED_D1_AUDIT_SHA:
        raise RAICError("D1 audit SHA drift")
    ao = read_json(d1_audit)
    if ao.get("status") != "PASS" or ao.get("decision") != "PROMOTE_D1_TARGET_PRIOR_POLICY":
        raise RAICError("D1 is not the promoted authoritative operating policy")
    if ao.get("protected_test_loaded") is not False:
        raise RAICError("D1 audit provenance unexpectedly accessed protected data")
    return bio, bundle, env, ckpt


def verify_no_protected_paths(root: Path) -> None:
    """Code-side guardrail: RAIC inputs/results never point into protected namespace."""
    forbidden = [
        root / "results/attempt5_protected_85x85_once_v1",
        root / "inputs/attempt5_protected_85x85_once_v1",
    ]
    # Existence is expected; accessing them is forbidden. This function simply
    # centralizes the namespace list so runners can record it in audits.
    _ = forbidden


def fold_indices(bundle, seed: int, fold: int):
    from sklearn.model_selection import StratifiedKFold

    if seed not in SEEDS or fold not in range(1, 6):
        raise ValueError("Invalid seed/fold")
    splits = list(
        StratifiedKFold(5, shuffle=True, random_state=seed).split(
            np.zeros(len(bundle.y)), bundle.y
        )
    )
    return tuple(np.asarray(x, int) for x in splits[fold - 1])


def inner_splits(bundle, seed: int, fold: int, tr: np.ndarray):
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(3, shuffle=True, random_state=seed + fold * 10000 + 17)
    return [(np.asarray(a, int), np.asarray(b, int)) for a, b in skf.split(np.zeros(len(tr)), bundle.y[tr])]


def l2_normalize(a: np.ndarray) -> np.ndarray:
    x = np.asarray(a, np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(~np.isfinite(n)):
        raise RAICError("Nonfinite norm")
    n = np.where(n > 0, n, 1.0)
    return (x / n).astype(np.float32, copy=False)


@dataclass
class RetrievalPrepared:
    mi_train: np.ndarray
    mi_query: np.ndarray
    esm_train: np.ndarray
    esm_query: np.ndarray
    mi_selected_global: np.ndarray


def prepare_retrieval_views(bio, bundle, train_rows: np.ndarray, query_rows: np.ndarray, mi_seed: int) -> RetrievalPrepared:
    view = bio.fusion_view(
        bundle.X_fusion[train_rows], bundle.y[train_rows],
        bundle.X_fusion[query_rows], bundle.fusion_names,
        mi_seed, MI_K,
    )
    esm_train = np.asarray(bundle.X_fusion[train_rows, ESM_START:ESM_START + ESM_DIM], np.float32)
    esm_query = np.asarray(bundle.X_fusion[query_rows, ESM_START:ESM_START + ESM_DIM], np.float32)
    if esm_train.shape[1] != ESM_DIM or esm_query.shape[1] != ESM_DIM:
        raise RAICError("ESM slice dimension drift")
    if not np.isfinite(esm_train).all() or not np.isfinite(esm_query).all():
        raise RAICError("ESM retrieval view contains nonfinite values")
    return RetrievalPrepared(
        mi_train=np.asarray(view.train, np.float32),
        mi_query=np.asarray(view.val, np.float32),
        esm_train=l2_normalize(esm_train),
        esm_query=l2_normalize(esm_query),
        mi_selected_global=np.asarray(view.selected, int),
    )


def _rank01(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """0=best, 1=worst percentile rank; deterministic mergesort."""
    v = np.asarray(values, float)
    order = np.argsort(-v if higher_is_better else v, kind="mergesort")
    ranks = np.empty(len(v), dtype=float)
    ranks[order] = np.arange(len(v), dtype=float)
    if len(v) <= 1:
        return np.zeros(len(v), float)
    return ranks / float(len(v) - 1)


def _top_by_fused_rank(
    mi_dist: np.ndarray,
    esm_sim: np.ndarray,
    candidate_local: np.ndarray,
    train_global_rows: np.ndarray,
    k: int,
) -> tuple[np.ndarray, dict[str, float]]:
    if len(candidate_local) < k:
        raise RAICError(f"Candidate class has {len(candidate_local)} rows < k={k}")
    md = np.asarray(mi_dist[candidate_local], float)
    es = np.asarray(esm_sim[candidate_local], float)
    r_mi = _rank01(md, higher_is_better=False)
    r_es = _rank01(es, higher_is_better=True)
    fused = 0.5 * r_mi + 0.5 * r_es
    glob = np.asarray(train_global_rows[candidate_local], int)
    # Deterministic row-index tie break.
    order = np.lexsort((glob, fused))
    chosen_local = np.asarray(candidate_local[order[:k]], int)

    mi_top = set(map(int, candidate_local[np.argsort(md, kind="mergesort")[:k]]))
    es_top = set(map(int, candidate_local[np.argsort(-es, kind="mergesort")[:k]]))
    jac = len(mi_top & es_top) / len(mi_top | es_top) if (mi_top | es_top) else 1.0

    stats = {
        "mi_mean_distance": float(np.mean(mi_dist[chosen_local])),
        "mi_nearest_distance": float(np.min(mi_dist[chosen_local])),
        "mi_kth_distance": float(np.max(mi_dist[chosen_local])),
        "esm_mean_similarity": float(np.mean(esm_sim[chosen_local])),
        "esm_nearest_similarity": float(np.max(esm_sim[chosen_local])),
        "esm_kth_similarity": float(np.min(esm_sim[chosen_local])),
        "view_topk_jaccard": float(jac),
    }
    return chosen_local, stats


def retrieve_balanced(
    prepared: RetrievalPrepared,
    y_train: np.ndarray,
    train_global_rows: np.ndarray,
    query_global_rows: np.ndarray,
    k: int = LOCAL_K_PER_CLASS,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Return local positions of k positive and k negative neighbors per query.

    Retrieval is class-separated and uses fixed equal-weight percentile-rank
    fusion of MI700 standardized Euclidean distance and ESM2 cosine similarity.
    """
    yt = np.asarray(y_train, np.int8)
    pos = np.flatnonzero(yt == 1)
    neg = np.flatnonzero(yt == 0)
    if len(pos) < k or len(neg) < k:
        raise RAICError("Insufficient class candidates for balanced retrieval")

    # Vectorized pairwise scores. MI view is standardized by training fold.
    mi_t = prepared.mi_train.astype(np.float32, copy=False)
    mi_q = prepared.mi_query.astype(np.float32, copy=False)
    t2 = np.sum(mi_t * mi_t, axis=1, dtype=np.float64)
    q2 = np.sum(mi_q * mi_q, axis=1, dtype=np.float64)
    dots = np.asarray(mi_q @ mi_t.T, np.float64)
    d2 = q2[:, None] + t2[None, :] - 2.0 * dots
    np.maximum(d2, 0.0, out=d2)
    mi_dist_mat = np.sqrt(d2)
    esm_sim_mat = np.asarray(prepared.esm_query @ prepared.esm_train.T, np.float64)

    out_pos = np.empty((len(query_global_rows), k), dtype=np.int32)
    out_neg = np.empty((len(query_global_rows), k), dtype=np.int32)
    rows: list[dict[str, Any]] = []
    for j, qrow in enumerate(map(int, query_global_rows)):
        psel, ps = _top_by_fused_rank(mi_dist_mat[j], esm_sim_mat[j], pos, train_global_rows, k)
        nsel, ns = _top_by_fused_rank(mi_dist_mat[j], esm_sim_mat[j], neg, train_global_rows, k)
        out_pos[j] = psel
        out_neg[j] = nsel
        mi_margin = float(ns["mi_mean_distance"] - ps["mi_mean_distance"])
        esm_margin = float(ps["esm_mean_similarity"] - ns["esm_mean_similarity"])
        rows.append({
            "query_row_index": qrow,
            "mi_positive_mean_distance": ps["mi_mean_distance"],
            "mi_negative_mean_distance": ns["mi_mean_distance"],
            "mi_positive_nearest_distance": ps["mi_nearest_distance"],
            "mi_negative_nearest_distance": ns["mi_nearest_distance"],
            "mi_positive_kth_distance": ps["mi_kth_distance"],
            "mi_negative_kth_distance": ns["mi_kth_distance"],
            "mi_support_margin": mi_margin,
            "esm_positive_mean_similarity": ps["esm_mean_similarity"],
            "esm_negative_mean_similarity": ns["esm_mean_similarity"],
            "esm_positive_nearest_similarity": ps["esm_nearest_similarity"],
            "esm_negative_nearest_similarity": ns["esm_nearest_similarity"],
            "esm_positive_kth_similarity": ps["esm_kth_similarity"],
            "esm_negative_kth_similarity": ns["esm_kth_similarity"],
            "esm_support_margin": esm_margin,
            "positive_view_topk_jaccard": ps["view_topk_jaccard"],
            "negative_view_topk_jaccard": ns["view_topk_jaccard"],
            "view_direction_agreement": int((mi_margin >= 0) == (esm_margin >= 0)),
        })
    return out_pos, out_neg, pd.DataFrame(rows)


def natural_neighbor_diagnostic(
    prepared: RetrievalPrepared,
    y_train: np.ndarray,
    train_global_rows: np.ndarray,
    query_global_rows: np.ndarray,
    n_neighbors: int = LOCAL_CONTEXT_N,
) -> pd.DataFrame:
    """Class composition of fused-rank nearest neighbors without forced balance."""
    yt = np.asarray(y_train, np.int8)
    mi_t = prepared.mi_train.astype(np.float32, copy=False)
    mi_q = prepared.mi_query.astype(np.float32, copy=False)
    t2 = np.sum(mi_t * mi_t, axis=1, dtype=np.float64)
    q2 = np.sum(mi_q * mi_q, axis=1, dtype=np.float64)
    d2 = q2[:, None] + t2[None, :] - 2.0 * np.asarray(mi_q @ mi_t.T, np.float64)
    np.maximum(d2, 0.0, out=d2)
    md = np.sqrt(d2)
    es = np.asarray(prepared.esm_query @ prepared.esm_train.T, np.float64)
    rows = []
    for j, qrow in enumerate(map(int, query_global_rows)):
        rm = _rank01(md[j], False)
        re = _rank01(es[j], True)
        fused = 0.5 * rm + 0.5 * re
        order = np.lexsort((np.asarray(train_global_rows, int), fused))[:n_neighbors]
        yy = yt[order]
        rows.append({
            "query_row_index": qrow,
            "natural_n": int(n_neighbors),
            "natural_positive_count": int(np.sum(yy == 1)),
            "natural_negative_count": int(np.sum(yy == 0)),
            "natural_positive_fraction": float(np.mean(yy == 1)),
        })
    return pd.DataFrame(rows)


def deterministic_random_balanced(
    y_train: np.ndarray,
    query_global_rows: np.ndarray,
    seed: int,
    fold: int,
    inner_tag: int,
    k: int = LOCAL_K_PER_CLASS,
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_train, np.int8)
    pos = np.flatnonzero(yt == 1)
    neg = np.flatnonzero(yt == 0)
    op = np.empty((len(query_global_rows), k), np.int32)
    on = np.empty((len(query_global_rows), k), np.int32)
    for j, q in enumerate(map(int, query_global_rows)):
        rng = np.random.default_rng(stable_seed(20260831, seed, fold, inner_tag, q, 771))
        op[j] = rng.choice(pos, size=k, replace=False)
        on[j] = rng.choice(neg, size=k, replace=False)
    return op, on


def build_contexts(
    mi_train: np.ndarray,
    y_train: np.ndarray,
    mi_query: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    query_global_rows: np.ndarray,
    seed: int,
    fold: int,
    inner_tag: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    xlist: list[np.ndarray] = []
    ylist: list[np.ndarray] = []
    qlist: list[np.ndarray] = []
    for j, qrow in enumerate(map(int, query_global_rows)):
        loc = np.r_[pos_idx[j], neg_idx[j]].astype(int)
        if len(np.unique(loc)) != LOCAL_CONTEXT_N:
            raise RAICError("Local context duplicate row")
        rng = np.random.default_rng(stable_seed(20260831, seed, fold, inner_tag, qrow, 9902))
        perm = rng.permutation(LOCAL_CONTEXT_N)
        xx = np.asarray(mi_train[loc][perm], np.float32)
        yy = np.asarray(y_train[loc][perm], np.int8)
        if int(np.sum(yy == 1)) != LOCAL_K_PER_CLASS or int(np.sum(yy == 0)) != LOCAL_K_PER_CLASS:
            raise RAICError("Balanced context class-count drift")
        xlist.append(xx)
        ylist.append(yy)
        qlist.append(np.asarray(mi_query[j:j + 1], np.float32))
    return xlist, ylist, qlist


def predict_local_batched(
    bio,
    ckpt: Path,
    x_train_list: list[np.ndarray],
    y_train_list: list[np.ndarray],
    x_test_list: list[np.ndarray],
    model_seed: int,
    batch_size: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not (len(x_train_list) == len(y_train_list) == len(x_test_list)) or not x_train_list:
        raise RAICError("Invalid local batch lists")
    bio.seed_all(model_seed)
    model, params = bio.build_tabpfn(ckpt, model_seed)
    fn = getattr(model, "predict_proba_batched", None)
    if fn is None:
        raise RAICError("Installed TabPFN lacks predict_proba_batched; do not silently use a slower scientific route")
    out = []
    for i in range(0, len(x_train_list), batch_size):
        with suppress_known_tabpfn_futurewarning():
            arr = np.asarray(fn(
                x_train_list[i:i + batch_size],
                y_train_list[i:i + batch_size],
                x_test_list[i:i + batch_size],
            ), float)
        if arr.ndim != 3 or arr.shape[1:] != (1, 2):
            raise RAICError(f"Unexpected predict_proba_batched shape: {arr.shape}")
        out.append(arr[:, 0, 1])
    p = np.concatenate(out)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise RAICError("Invalid batched local probabilities")
    return p, {"model_seed": int(model_seed), "batch_size": int(batch_size), "params": {k: str(v) for k, v in params.items()}}


def predict_local_individual(
    bio,
    ckpt: Path,
    x_train_list: list[np.ndarray],
    y_train_list: list[np.ndarray],
    x_test_list: list[np.ndarray],
    model_seed: int,
) -> np.ndarray:
    out = []
    for xx, yy, xq in zip(x_train_list, y_train_list, x_test_list, strict=True):
        bio.seed_all(model_seed)
        m, _ = bio.build_tabpfn(ckpt, model_seed)
        with suppress_known_tabpfn_futurewarning():
            m.fit(xx, yy)
            bio.verify_fitted_tabpfn(m)
            out.append(float(bio.predict_pos(m, xq)[0]))
    return np.asarray(out, float)


def make_meta_features(global_p: np.ndarray, local_p: np.ndarray, stats: pd.DataFrame) -> np.ndarray:
    if len(global_p) != len(local_p) or len(global_p) != len(stats):
        raise RAICError("Meta-feature length mismatch")
    x = np.column_stack([
        logit(global_p),
        logit(local_p),
        stats["mi_support_margin"].to_numpy(float),
        stats["esm_support_margin"].to_numpy(float),
        stats["mi_positive_kth_distance"].to_numpy(float),
        stats["esm_positive_kth_similarity"].to_numpy(float),
        stats["view_direction_agreement"].to_numpy(float),
    ])
    if not np.isfinite(x).all() or x.shape[1] != len(META_FEATURES):
        raise RAICError("Invalid meta-feature matrix")
    return x


def fit_meta_model(x: np.ndarray, y: np.ndarray, seed: int) -> Pipeline:
    y = np.asarray(y, np.int8)
    if set(np.unique(y)) != {0, 1}:
        raise RAICError("Meta-model requires both classes")
    # No class weighting: the meta-model learns on the same full observed
    # development distribution; D1 remains the operating-policy layer.
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=1.0,
            penalty="l2",
            solver="liblinear",
            class_weight=None,
            max_iter=2000,
            random_state=int(seed),
        )),
    ])
    pipe.fit(np.asarray(x, float), y)
    return pipe


def predict_meta(pipe: Pipeline, x: np.ndarray) -> np.ndarray:
    p = np.asarray(pipe.predict_proba(np.asarray(x, float))[:, 1], float)
    if not np.isfinite(p).all():
        raise RAICError("Nonfinite fusion probability")
    return p


def distpfn_binary_official(p_positive: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """
    Exact binary translation of the official DistPFN GitHub recipe:
        P_test_avg = y_prob.mean(axis=0)
        adjusted = (y_prob * P_test_avg) / y_prior_train
        normalize rows
    This is diagnostic only; it does not replace the frozen D1 policy.
    """
    p = np.clip(np.asarray(p_positive, float), 1e-12, 1 - 1e-12)
    probs = np.column_stack([1.0 - p, p])
    test_avg = probs.mean(axis=0)
    yy = np.asarray(y_train, int)
    prior = np.bincount(yy, minlength=2).astype(float) / float(len(yy))
    if np.any(prior <= 0):
        raise RAICError("DistPFN diagnostic requires both training classes")
    adj = probs * test_avg[None, :] / (prior[None, :] + 1e-8)
    adj = adj / adj.sum(axis=1, keepdims=True)
    return np.asarray(adj[:, 1], float)


def normalized_edit_similarity(a: str, b: str) -> float:
    """1 - Levenshtein/max(len(a),len(b)); diagnostic, NOT sequence identity."""
    a = str(a); b = str(b)
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    d = prev[-1]
    return float(1.0 - d / max(len(a), len(b)))


def fold_output_paths(root: Path, seed: int, fold: int) -> dict[str, Path]:
    d = root / RESULT_REL / f"crossfitted/seed_{seed:04d}/fold_{fold:02d}"
    return {
        "dir": d,
        "pred": d / "RAIC_FOLD_PREDICTIONS.csv",
        "neighbors": d / "RAIC_FOLD_RETRIEVAL_DIAGNOSTICS.csv",
        "audit": d / "RAIC_FOLD_AUDIT.json",
    }


def verify_fold_existing(root: Path, seed: int, fold: int, lock_sha: str) -> dict | None:
    p = fold_output_paths(root, seed, fold)
    if not p["audit"].is_file():
        return None
    a = read_json(p["audit"])
    if a.get("status") != "PASS" or a.get("protocol_lock_payload_sha256") != lock_sha:
        raise RAICError(f"Existing RAIC fold audit invalid seed={seed} fold={fold}")
    for rel, wanted in a.get("artifact_sha256", {}).items():
        q = require(root / rel)
        if sha256_file(q) != wanted:
            raise RAICError(f"Existing fold artifact drift: {rel}")
    return a


def _load_technical_amendment(root: Path, lock: dict) -> dict | None:
    p = root / TECH_AMENDMENT_REL
    if not p.is_file():
        return None
    am = read_json(p)
    stored = am.get("amendment_payload_sha256")
    body = dict(am); body.pop("amendment_payload_sha256", None)
    if stored != canonical_hash(body):
        raise RAICError("RAIC technical amendment self-hash failed")
    if am.get("status") != "RAIC_TECHNICAL_AMENDMENT_LOCKED":
        raise RAICError("RAIC technical amendment status drift")
    if am.get("technical_version") != TECHNICAL_AMENDMENT_VERSION:
        raise RAICError("RAIC technical amendment version drift")
    if am.get("parent_protocol_lock_payload_sha256") != lock.get("lock_payload_sha256"):
        raise RAICError("RAIC technical amendment is bound to a different protocol lock")
    if am.get("scientific_change") is not False:
        raise RAICError("RAIC technical amendment incorrectly declares scientific change")
    if am.get("predictive_performance_seen_before_amendment") is not False:
        raise RAICError("RAIC technical amendment chronology guard failed")
    return am


def load_protocol(root: Path) -> dict:
    p = require(root / LOCK_REL, "RAIC protocol lock")
    o = read_json(p)
    stored = o.get("lock_payload_sha256")
    cp = dict(o); cp.pop("lock_payload_sha256", None)
    if stored != canonical_hash(cp):
        raise RAICError("RAIC protocol self-hash failed")
    if o.get("status") != "RAIC_PROTOCOL_LOCKED_DEVELOPMENT_ONLY":
        raise RAICError("RAIC protocol status drift")

    amendment = None
    for rel, wanted in o.get("code_sha256", {}).items():
        actual = sha256_file(require(root / rel))
        if actual == wanted:
            continue
        if amendment is None:
            amendment = _load_technical_amendment(root, o)
        if amendment is None:
            raise RAICError(f"RAIC locked code drift without technical amendment: {rel}")
        spec = amendment.get("code_replacements", {}).get(rel)
        if not isinstance(spec, dict):
            raise RAICError(f"RAIC code drift is not authorized by technical amendment: {rel}")
        if spec.get("locked_sha256") != wanted or spec.get("new_sha256") != actual:
            raise RAICError(f"RAIC technical amendment hash binding failed: {rel}")

    if amendment is None and (root / TECH_AMENDMENT_REL).is_file():
        amendment = _load_technical_amendment(root, o)
    out = dict(o)
    out["technical_amendment_payload_sha256"] = None if amendment is None else amendment["amendment_payload_sha256"]
    out["technical_amendment_version"] = None if amendment is None else amendment["technical_version"]
    return out



def crossfit_meta_predictions(x: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], seed: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Second-level cross-fitting for the R2 fusion score used by D1 thresholding."""
    x = np.asarray(x, float); y = np.asarray(y, np.int8)
    if len(x) != len(y):
        raise RAICError("Meta cross-fit length mismatch")
    out = np.full(len(y), np.nan, float)
    meta = []
    for j, (itl, ivl) in enumerate(splits, 1):
        pipe = fit_meta_model(x[itl], y[itl], stable_seed(seed, j, 6061))
        out[ivl] = predict_meta(pipe, x[ivl])
        lr = pipe.named_steps["lr"]
        sc = pipe.named_steps["scaler"]
        meta.append({
            "meta_fold": int(j),
            "train_n": int(len(itl)),
            "val_n": int(len(ivl)),
            "scaler_mean": np.asarray(sc.mean_, float).tolist(),
            "scaler_scale": np.asarray(sc.scale_, float).tolist(),
            "coef": np.asarray(lr.coef_[0], float).tolist(),
            "intercept": float(lr.intercept_[0]),
        })
    if not np.isfinite(out).all():
        raise RAICError("Meta cross-fit predictions incomplete")
    return out, meta


def meta_model_audit(pipe: Pipeline) -> dict[str, Any]:
    sc = pipe.named_steps["scaler"]
    lr = pipe.named_steps["lr"]
    return {
        "features": list(META_FEATURES),
        "scaler_mean": np.asarray(sc.mean_, float).tolist(),
        "scaler_scale": np.asarray(sc.scale_, float).tolist(),
        "coef": np.asarray(lr.coef_[0], float).tolist(),
        "intercept": float(lr.intercept_[0]),
        "C": 1.0,
        "penalty": "l2",
        "solver": "liblinear",
        "class_weight": None,
    }


def _stats_into_positions(parts: list[pd.DataFrame], n: int) -> pd.DataFrame:
    if not parts:
        raise RAICError("No retrieval-stat parts")
    df = pd.concat(parts, ignore_index=True)
    if "outer_train_position" not in df.columns or len(df) != n:
        raise RAICError("Retrieval-stat position metadata missing")
    if df.outer_train_position.duplicated().any() or set(df.outer_train_position.astype(int)) != set(range(n)):
        raise RAICError("Retrieval-stat OOF coverage failure")
    return df.sort_values("outer_train_position", kind="mergesort").reset_index(drop=True)


def scientific_fold(
    root: Path,
    bio,
    bundle,
    ckpt: Path,
    protocol: dict,
    seed: int,
    fold: int,
    batch_size: int = 64,
    allow_reuse: bool = True,
) -> dict[str, Any]:
    """
    Run one complete leakage-safe outer fold for C-BAL-RAND, R1-BAL and R2.

    R2 stacking is cross-fitted twice:
      1) local evidence is generated OOF inside the outer-training set;
      2) the meta-model is cross-fitted over those OOF meta-features before
         deriving the D1-style R2 threshold.
    """
    lock_sha = protocol["lock_payload_sha256"]
    if int(batch_size) != SCIENTIFIC_BATCH_SIZE:
        raise RAICError(f"Scientific RAIC batch size is frozen at {SCIENTIFIC_BATCH_SIZE}; got {batch_size}")
    paths = fold_output_paths(root, seed, fold)
    if allow_reuse:
        old = verify_fold_existing(root, seed, fold, lock_sha)
        if old is not None:
            return old
    # Fold-atomic resume: files without a PASS audit are incomplete scratch,
    # never scientific evidence. Remove them before deterministic recompute.
    if not paths["audit"].exists():
        for key in ("pred", "neighbors"):
            if paths[key].exists():
                paths[key].unlink()

    tr, va = fold_indices(bundle, seed, fold)
    hist_inner, global_outer, t4_threshold = bio.historical(bundle, root, seed, fold, tr, va)
    splits = inner_splits(bundle, seed, fold, tr)

    nearest_inner = np.full(len(tr), np.nan, float)
    random_inner = np.full(len(tr), np.nan, float)
    stat_parts: list[pd.DataFrame] = []
    inner_records = []

    for j, (itl, ivl) in enumerate(splits, 1):
        tg = tr[itl]; vg = tr[ivl]
        mi_seed = stable_seed(seed, fold, j, 4402)
        prep = prepare_retrieval_views(bio, bundle, tg, vg, mi_seed)
        pos, neg, stats = retrieve_balanced(prep, bundle.y[tg], tg, vg)
        rpos, rneg = deterministic_random_balanced(bundle.y[tg], vg, seed, fold, j)

        x1, y1, q1 = build_contexts(prep.mi_train, bundle.y[tg], prep.mi_query, pos, neg, vg, seed, fold, j)
        xr, yr, qr = build_contexts(prep.mi_train, bundle.y[tg], prep.mi_query, rpos, rneg, vg, seed, fold, 100 + j)
        model_seed = stable_seed(seed, fold, j, 8801)
        joint, fit_joint = predict_local_batched(bio, ckpt, x1 + xr, y1 + yr, q1 + qr, model_seed, batch_size=batch_size)
        p1 = joint[:len(vg)]; pr = joint[len(vg):]
        nearest_inner[ivl] = p1
        random_inner[ivl] = pr
        stats = stats.copy()
        stats["outer_train_position"] = ivl.astype(int)
        stats["inner_fold"] = int(j)
        stat_parts.append(stats)
        inner_records.append({
            "inner_fold": int(j),
            "train_n": int(len(tg)), "val_n": int(len(vg)),
            "mi_seed": int(mi_seed),
            "mi_selected_global": prep.mi_selected_global.astype(int).tolist(),
            "joint_nearest_random_fit": fit_joint,
        })

    if not np.isfinite(nearest_inner).all() or not np.isfinite(random_inner).all():
        raise RAICError("Local inner OOF incomplete")
    if len(hist_inner) != len(tr) or not np.isfinite(hist_inner).all():
        raise RAICError("Historical T4 inner OOF invalid")
    stats_inner = _stats_into_positions(stat_parts, len(tr))

    t_random, tm_random = bio.target_threshold(bundle.y[tr], random_inner, TARGET_PRIOR)
    t_nearest, tm_nearest = bio.target_threshold(bundle.y[tr], nearest_inner, TARGET_PRIOR)

    xmeta_inner = make_meta_features(hist_inner, nearest_inner, stats_inner)
    fusion_inner, meta_cv = crossfit_meta_predictions(xmeta_inner, bundle.y[tr], splits, stable_seed(seed, fold, 6060))
    t_fusion, tm_fusion = bio.target_threshold(bundle.y[tr], fusion_inner, TARGET_PRIOR)
    final_meta = fit_meta_model(xmeta_inner, bundle.y[tr], stable_seed(seed, fold, 6069))

    # Outer held-out fold. All transforms/indexes are re-fit using outer train only.
    mi_seed = stable_seed(seed, fold, 7701)
    prep = prepare_retrieval_views(bio, bundle, tr, va, mi_seed)
    pos, neg, stats_outer = retrieve_balanced(prep, bundle.y[tr], tr, va)
    rpos, rneg = deterministic_random_balanced(bundle.y[tr], va, seed, fold, 99)
    x1, y1, q1 = build_contexts(prep.mi_train, bundle.y[tr], prep.mi_query, pos, neg, va, seed, fold, 99)
    xr, yr, qr = build_contexts(prep.mi_train, bundle.y[tr], prep.mi_query, rpos, rneg, va, seed, fold, 199)
    model_seed = stable_seed(seed, fold, 9901)
    joint, fit_joint = predict_local_batched(bio, ckpt, x1 + xr, y1 + yr, q1 + qr, model_seed, batch_size=batch_size)
    local_outer = joint[:len(va)]; random_outer = joint[len(va):]
    xmeta_outer = make_meta_features(global_outer, local_outer, stats_outer)
    fusion_outer = predict_meta(final_meta, xmeta_outer)
    dist_outer = distpfn_binary_official(global_outer, bundle.y[tr])

    metrics = {
        "T4_D1": bio.metrics(bundle.y[va], global_outer, t4_threshold),
        "C_BALANCED_RANDOM_D1": bio.metrics(bundle.y[va], random_outer, t_random),
        "R1_BALANCED_NEAREST_D1": bio.metrics(bundle.y[va], local_outer, t_nearest),
        "R2_FUSION_D1": bio.metrics(bundle.y[va], fusion_outer, t_fusion),
        # DistPFN is a transductive posterior-adjustment diagnostic. 0.5 is
        # the decision threshold from the official posterior-adjustment form;
        # it is not promoted over the frozen D1 operating policy here.
        "T4_DISTPFN_DIAGNOSTIC": bio.metrics(bundle.y[va], dist_outer, 0.5),
    }

    manifest = bundle.manifest.set_index("row_index")
    pred = pd.DataFrame({
        "seed": int(seed), "outer_fold": int(fold),
        "row_index": va.astype(int),
        "row_id": [str(manifest.loc[int(i), "row_id"]) for i in va],
        "label": bundle.y[va].astype(int),
        "t4_probability": global_outer,
        "t4_d1_threshold": float(t4_threshold),
        "random_balanced_probability": random_outer,
        "random_balanced_d1_threshold": float(t_random),
        "r1_local_probability": local_outer,
        "r1_d1_threshold": float(t_nearest),
        "r2_fusion_probability": fusion_outer,
        "r2_d1_threshold": float(t_fusion),
        "t4_distpfn_probability": dist_outer,
    })
    pred = pd.concat([pred.reset_index(drop=True), stats_outer.reset_index(drop=True)], axis=1)
    for name, pcol, t in [
        ("t4", global_outer, t4_threshold),
        ("random_balanced", random_outer, t_random),
        ("r1", local_outer, t_nearest),
        ("r2", fusion_outer, t_fusion),
        ("distpfn", dist_outer, 0.5),
    ]:
        pred[f"{name}_prediction"] = (np.asarray(pcol) >= float(t)).astype(np.int8)

    # Neighbor provenance is compact: authoritative global row indices are
    # enough because the dataset signature and manifest are hash-bound by the
    # protocol. Expensive sequence-similarity sensitivity is deliberately
    # deferred until the branch earns it.
    nrows = []
    for j, qrow in enumerate(map(int, va)):
        pg = tr[pos[j].astype(int)]; ng = tr[neg[j].astype(int)]
        nrows.append({
            "seed": int(seed), "outer_fold": int(fold), "query_row_index": qrow,
            "query_row_id": str(manifest.loc[qrow, "row_id"]),
            "positive_neighbor_row_indices": "|".join(map(str, map(int, pg))),
            "negative_neighbor_row_indices": "|".join(map(str, map(int, ng))),
        })
    neigh = pd.DataFrame(nrows)

    # Fold outputs are written only after every computation succeeds.
    atomic_csv(paths["pred"], pred)
    atomic_csv(paths["neighbors"], neigh)
    audit = {
        "stage": STAGE, "version": VERSION, "status": "PASS",
        "seed": int(seed), "outer_fold": int(fold),
        "protocol_lock_payload_sha256": lock_sha,
        "technical_amendment_payload_sha256": protocol.get("technical_amendment_payload_sha256"),
        "technical_amendment_version": protocol.get("technical_amendment_version"),
        "scientific_batch_size": int(batch_size),
        "protected_benchmark_accessed": False,
        "train_n": int(len(tr)), "test_n": int(len(va)),
        "train_positive": int(np.sum(bundle.y[tr] == 1)),
        "train_negative": int(np.sum(bundle.y[tr] == 0)),
        "test_positive": int(np.sum(bundle.y[va] == 1)),
        "test_negative": int(np.sum(bundle.y[va] == 0)),
        "thresholds": {
            "T4_D1": float(t4_threshold),
            "C_BALANCED_RANDOM_D1": float(t_random),
            "R1_BALANCED_NEAREST_D1": float(t_nearest),
            "R2_FUSION_D1": float(t_fusion),
        },
        "threshold_metadata": {
            "C_BALANCED_RANDOM_D1": tm_random,
            "R1_BALANCED_NEAREST_D1": tm_nearest,
            "R2_FUSION_D1": tm_fusion,
        },
        "metrics": metrics,
        "outer_retrieval": {
            "mi_seed": int(mi_seed),
            "mi_selected_global": prep.mi_selected_global.astype(int).tolist(),
            "joint_nearest_random_fit": fit_joint,
        },
        "inner_retrieval": inner_records,
        "meta_crossfit": meta_cv,
        "meta_final": meta_model_audit(final_meta),
        "artifact_sha256": {
            str(paths["pred"].relative_to(root)): sha256_file(paths["pred"]),
            str(paths["neighbors"].relative_to(root)): sha256_file(paths["neighbors"]),
        },
    }
    audit["audit_payload_sha256"] = canonical_hash(audit)
    atomic_json(paths["audit"], audit)
    return audit


def flatten_fold_metrics(audit: dict[str, Any]) -> dict[str, Any]:
    row = {"seed": int(audit["seed"]), "outer_fold": int(audit["outer_fold"])}
    for arm, vals in audit["metrics"].items():
        for k, v in vals.items():
            row[f"{arm}__{k}"] = v
    return row


def collect_fold_metrics(root: Path, seeds: Iterable[int]) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        for fold in range(1, 6):
            p = fold_output_paths(root, int(seed), fold)["audit"]
            rows.append(flatten_fold_metrics(read_json(require(p, "RAIC fold audit"))))
    return pd.DataFrame(rows).sort_values(["seed", "outer_fold"]).reset_index(drop=True)


def seed101_gate_decision(df: pd.DataFrame) -> dict[str, Any]:
    if set(df.seed.astype(int)) != {101} or len(df) != 5:
        raise RAICError("Seed-101 gate requires exactly five seed-101 folds")
    d_mcc_rel = df["R1_BALANCED_NEAREST_D1__target_mcc"] - df["C_BALANCED_RANDOM_D1__target_mcc"]
    d_ap_rel = df["R1_BALANCED_NEAREST_D1__auprc"] - df["C_BALANCED_RANDOM_D1__auprc"]
    d_mcc_fus = df["R2_FUSION_D1__target_mcc"] - df["T4_D1__target_mcc"]
    d_ap_fus = df["R2_FUSION_D1__auprc"] - df["T4_D1__auprc"]
    vals = {
        "mean_delta_target_mcc_R1_minus_RANDOM": float(d_mcc_rel.mean()),
        "mean_delta_auprc_R1_minus_RANDOM": float(d_ap_rel.mean()),
        "mean_delta_target_mcc_R2_minus_T4": float(d_mcc_fus.mean()),
        "mean_delta_auprc_R2_minus_T4": float(d_ap_fus.mean()),
        "fold_wins_R1_target_mcc_vs_RANDOM": int(np.sum(d_mcc_rel > 0)),
        "fold_wins_R2_target_mcc_vs_T4": int(np.sum(d_mcc_fus > 0)),
    }
    passed = bool(
        vals["mean_delta_target_mcc_R1_minus_RANDOM"] > 0
        and vals["mean_delta_auprc_R1_minus_RANDOM"] > 0
        and vals["mean_delta_target_mcc_R2_minus_T4"] > 0
        and vals["mean_delta_auprc_R2_minus_T4"] >= -0.002
    )
    vals["pass"] = passed
    vals["decision"] = "PROCEED_TO_REMAINING_SEEDS" if passed else "STOP_RAIC_AFTER_SEED101_NEGATIVE_GATE"
    vals["rule"] = SEED101_GATE_RULE
    return vals

def pure_self_test() -> None:
    # Rank fusion deterministic / class balance.
    md = np.array([0.1, 0.4, 0.2, 0.3])
    es = np.array([0.5, 0.2, 0.9, 0.1])
    cand = np.arange(4)
    glob = np.array([10, 11, 12, 13])
    top, st = _top_by_fused_rank(md, es, cand, glob, 2)
    if len(top) != 2 or not np.isfinite(list(st.values())).all():
        raise RAICError("Rank-fusion self-test failed")

    p = np.array([0.1, 0.9, 0.2, 0.8])
    y = np.array([0, 1, 0, 1])
    d = distpfn_binary_official(p, y)
    if d.shape != p.shape or not np.isfinite(d).all():
        raise RAICError("DistPFN self-test failed")

    if not math.isclose(normalized_edit_similarity("ACD", "ACD"), 1.0):
        raise RAICError("Edit-similarity self-test failed")
    print("ATTEMPT5 RAIC COMMON SELF-TEST: PASS")


if __name__ == "__main__":
    pure_self_test()
