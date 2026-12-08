#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B2 Nested XGBoost Funnel v1.0

Leakage-safe nested XGBoost screen on B-PRIMARY DEVELOPMENT ONLY.

Core contract
-------------
* 7,121 development peptides only (341 positive + 6,780 negative).
* Never loads/parses the protected 85+85 test.
* Exact frozen BioCore implementation is imported from code/05_stage0_1_physchem_baselines.py.
* RichRep raw cache is Stage 4B1 v1.1 (841 dimensions).
* NaN -> 0 explicitly; +/-Inf hard fail.
* RichRep variance filter, StandardScaler, and MI ranking are fit on the current training partition only.
* BioHybrid always keeps all 13 BioCore features and appends train-only selected RichRep.
* True 3-seed x 5-outer x 3-inner nested CV.
* Repeated 1:5 undersampling uses 3 deterministic classifier-only draws during screening.
* Threshold comes from inner OOF predictions only.
* Durable atomic candidate/procedure checkpoints; rerun same command to resume.

This is a development screen, not a protected-test evaluation and not a SOTA claim.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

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

try:
    from xgboost import XGBClassifier
    import xgboost
except ImportError as exc:
    raise SystemExit("ERROR: xgboost is required in the trusted fedssp_gpu environment.") from exc

ROOT = Path.home() / "BioB3P_Trust"
LOCK_PATH = ROOT / "locks" / "stage4b2_xgb_v1" / "STAGE4B2_XGB_EXECUTION_LOCK_v1.0.json"
BASELINE_CODE = ROOT / "code" / "05_stage0_1_physchem_baselines.py"
MODEL_PROTOCOL = ROOT / "protocols" / "MODEL_SELECTION_PROTOCOL_v1.0.yaml"
BIOCORE_SPEC = ROOT / "protocols" / "BIOCORE_FEATURE_SPEC_v1.0.yaml"

CACHE_DIR = ROOT / "cache" / "stage4b1_richrep_v1_1"
RICHREP_NPY = CACHE_DIR / "RICHREP_841_RAW_FLOAT64.npy"
MANIFEST_CSV = CACHE_DIR / "B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
FEATURE_NAMES_JSON = CACHE_DIR / "RICHREP_841_FEATURE_NAMES.json"
STAGE4B1_REPORT = ROOT / "audits" / "stage4b1_richrep_v1_1" / "STAGE4B1_INTEGRITY_REPORT.json"
STAGE4B1_SHA = ROOT / "audits" / "stage4b1_richrep_v1_1" / "SHA256SUMS.txt"

RESULT_ROOT = ROOT / "results" / "stage4b2_xgb_v1"
AUDIT_ROOT = ROOT / "audits" / "stage4b2_xgb_v1"
FIG_ROOT = ROOT / "figures" / "stage4b2_xgb_v1"
SMOKE_RESULT_ROOT = ROOT / "results" / "stage4b2_xgb_v1_smoke"
SMOKE_AUDIT_ROOT = ROOT / "audits" / "stage4b2_xgb_v1_smoke"

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_RICHREP_DIM = 841
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_BASELINE_SHA256 = "1c3ad1aeef1ccca27480a177273b6fae9b96279cb24c20620683c9cf15484f8e"

SEEDS = [101, 202, 303]
N_OUTER = 5
N_INNER = 3
K_GRID = [100, 300, 500, 700]
MAX_K = max(K_GRID)
THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)
PROCEDURES = ["nested_BioCore", "nested_RichRep", "nested_BioHybrid", "nested_GLOBAL"]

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

XGB_PROFILES = {
    "XGB_A_BASELINE": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 1.0,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
    "XGB_B_REGULARIZED": {
        "n_estimators": 500,
        "max_depth": 3,
        "learning_rate": 0.02,
        "min_child_weight": 2.0,
        "subsample": 0.90,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.0,
        "reg_lambda": 5.0,
    },
}

# --------------------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(payload)


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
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


def hms(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    seconds = int(round(seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def stable_seed(*parts: int) -> int:
    text = "|".join(str(int(x)) for x in parts)
    value = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    return int(value % 2_000_000_000 + 1)


def load_lock() -> dict:
    require(LOCK_PATH, "Stage 4B2 execution lock")
    lock = json.loads(LOCK_PATH.read_text())
    recorded = lock.get("execution_lock_sha256")
    temp = dict(lock)
    temp.pop("execution_lock_sha256", None)
    observed = canonical_json_hash(temp)
    if recorded != observed:
        raise RuntimeError(f"Execution lock self-hash mismatch: {recorded} != {observed}")
    if lock.get("status") != "LOCKED_BEFORE_RICHREP_XGBOOST_RESULTS":
        raise RuntimeError("Stage 4B2 execution lock status is not valid")
    return lock


def parse_sha256s(path: Path) -> Dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        out[rel.strip()] = digest
    return out


def dataset_signature(manifest: pd.DataFrame) -> str:
    lines = [
        f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}"
        for r in manifest.itertuples(index=False)
    ]
    return sha256_text("\n".join(lines) + "\n")

# --------------------------------------------------------------------------------------
# Metrics / threshold
# --------------------------------------------------------------------------------------

def choose_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best = None
    for t in THRESHOLD_GRID:
        pred = (prob >= t).astype(np.int8)
        mcc = float(matthews_corrcoef(y_true, pred))
        # higher MCC; closer to .5; then lower threshold
        key = (mcc, -abs(float(t) - 0.5), -float(t))
        if best is None or key > best[0]:
            best = (key, float(t))
    return float(best[1])


def metric_dict(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def metric_dict_from_labels(y_true: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }

# --------------------------------------------------------------------------------------
# Preflight / frozen BioCore
# --------------------------------------------------------------------------------------

def import_biocore_module():
    spec = importlib.util.spec_from_file_location("biob3p_locked_biocore", BASELINE_CODE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import locked BioCore implementation")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_preflight(audit_root: Path, n_jobs: int):
    print("PREFLIGHT: validating execution lock, Stage 4B1 artifacts, dataset order, and BioCore authority...", flush=True)
    lock = load_lock()
    for p, label in [
        (BASELINE_CODE, "locked BioCore code"),
        (MODEL_PROTOCOL, "model-selection protocol"),
        (BIOCORE_SPEC, "BioCore specification"),
        (RICHREP_NPY, "Stage 4B1 RichRep matrix"),
        (MANIFEST_CSV, "Stage 4B1 manifest"),
        (FEATURE_NAMES_JSON, "Stage 4B1 feature names"),
        (STAGE4B1_REPORT, "Stage 4B1 report"),
        (STAGE4B1_SHA, "Stage 4B1 SHA256SUMS"),
    ]:
        require(p, label)

    runner_sha = sha256_file(Path(__file__).resolve())
    locked_runner_sha = lock["input_locks"].get("stage4b2_runner_script_sha256")
    if runner_sha != locked_runner_sha:
        raise RuntimeError(
            f"Stage 4B2 runner script changed after execution lock: {runner_sha} != {locked_runner_sha}"
        )
    if sha256_file(BASELINE_CODE) != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Locked BioCore implementation SHA256 mismatch")
    if sha256_file(BASELINE_CODE) != lock["input_locks"]["biocore_implementation_sha256"]:
        raise RuntimeError("BioCore code no longer matches Stage 4B2 execution lock")
    if sha256_file(MODEL_PROTOCOL) != lock["input_locks"]["model_selection_protocol_sha256"]:
        raise RuntimeError("Model-selection protocol changed after Stage 4B2 lock")
    if sha256_file(BIOCORE_SPEC) != lock["input_locks"]["biocore_spec_sha256"]:
        raise RuntimeError("BioCore spec changed after Stage 4B2 lock")

    stage4b1 = json.loads(STAGE4B1_REPORT.read_text())
    if stage4b1.get("status") != "PASS":
        raise RuntimeError("Stage 4B1 report is not PASS")
    if stage4b1["dataset"]["dataset_signature_sha256"] != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError("Stage 4B1 dataset signature changed")
    if stage4b1["isolation"].get("protected_test_loaded_by_this_script") is not False:
        raise RuntimeError("Stage 4B1 protected-test isolation not confirmed")

    expected_sha = parse_sha256s(STAGE4B1_SHA)
    verify_paths = [RICHREP_NPY, MANIFEST_CSV, FEATURE_NAMES_JSON]
    artifact_hashes = {}
    for p in verify_paths:
        rel = str(p.relative_to(ROOT))
        obs = sha256_file(p)
        exp = expected_sha.get(rel)
        if exp is None:
            raise RuntimeError(f"No Stage 4B1 SHA256 lock entry for {rel}")
        if obs != exp:
            raise RuntimeError(f"Stage 4B1 artifact hash mismatch for {rel}: {obs} != {exp}")
        artifact_hashes[rel] = obs

    manifest = pd.read_csv(MANIFEST_CSV)
    required_cols = {
        "row_index", "row_id", "label", "canonical_sequence", "sequence_sha256", "source_split", "length"
    }
    if not required_cols.issubset(manifest.columns):
        raise RuntimeError(f"Manifest missing columns: {sorted(required_cols - set(manifest.columns))}")
    if len(manifest) != EXPECTED_ROWS:
        raise RuntimeError(f"Manifest rows {len(manifest)} != {EXPECTED_ROWS}")
    if manifest.row_index.tolist() != list(range(EXPECTED_ROWS)):
        raise RuntimeError("Manifest row_index is not contiguous/in-order")
    if manifest.row_id.duplicated().any() or manifest.sequence_sha256.duplicated().any():
        raise RuntimeError("Manifest unexpectedly contains duplicate row IDs or sequence hashes")
    y = manifest.label.to_numpy(dtype=np.int8)
    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise RuntimeError("Manifest class counts mismatch")
    if set(manifest.source_split.astype(str)) != {"B-PRIMARY-development"}:
        raise RuntimeError("Manifest contains a non-development source_split")
    sig = dataset_signature(manifest)
    if sig != EXPECTED_DATASET_SIGNATURE:
        raise RuntimeError(f"Dataset signature mismatch: {sig}")

    names_obj = json.loads(FEATURE_NAMES_JSON.read_text())
    rich_names = list(names_obj["feature_names"])
    if len(rich_names) != EXPECTED_RICHREP_DIM or len(set(rich_names)) != EXPECTED_RICHREP_DIM:
        raise RuntimeError("RichRep feature-name dimension/uniqueness mismatch")

    X_rich = np.load(RICHREP_NPY, mmap_mode="r")
    if X_rich.shape != (EXPECTED_ROWS, EXPECTED_RICHREP_DIM):
        raise RuntimeError(f"RichRep matrix shape {X_rich.shape} != {(EXPECTED_ROWS, EXPECTED_RICHREP_DIM)}")
    # Stage 4B1 contract: NaNs are allowed/audited; +/-Inf is not.
    if np.isinf(np.asarray(X_rich)).any():
        raise RuntimeError("RichRep cache contains +/-Inf")
    observed_nan = int(np.isnan(np.asarray(X_rich)).sum())
    if observed_nan != int(lock["input_locks"]["richrep_raw_nan_values"]):
        raise RuntimeError(f"RichRep raw NaN count changed: {observed_nan}")

    if not np.all(manifest.canonical_sequence.str.len().to_numpy() == manifest.length.to_numpy()):
        raise RuntimeError("Manifest sequence length column mismatch")
    seq_sha_check = [sha256_text(str(s)) for s in manifest.canonical_sequence]
    if seq_sha_check != manifest.sequence_sha256.astype(str).tolist():
        raise RuntimeError("Manifest sequence SHA256 mismatch")

    bio_mod = import_biocore_module()
    if list(bio_mod.FEATURE_GROUPS["physchem_full"]) != BIOCORE_NAMES:
        raise RuntimeError("Locked BioCore feature list does not match Stage 4B2 expectation")
    X_bio = np.asarray(
        [[bio_mod.compute_features(seq)[name] for name in BIOCORE_NAMES] for seq in manifest.canonical_sequence],
        dtype=np.float64,
    )
    if X_bio.shape != (EXPECTED_ROWS, 13) or not np.isfinite(X_bio).all():
        raise RuntimeError("Computed BioCore matrix is not 7121x13 finite")

    preflight = {
        "status": "PASS",
        "stage": "4B2",
        "version": "1.0",
        "time_local": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "dataset_signature_sha256": sig,
        "rows": EXPECTED_ROWS,
        "positive": EXPECTED_POS,
        "negative": EXPECTED_NEG,
        "richrep_shape": list(X_rich.shape),
        "richrep_raw_nan_values": observed_nan,
        "richrep_raw_inf_values": 0,
        "biocore_shape": list(X_bio.shape),
        "biocore_source_sha256": sha256_file(BASELINE_CODE),
        "stage4b2_runner_script_sha256": runner_sha,
        "artifact_hashes": artifact_hashes,
        "protected_test_loaded": False,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "xgboost": xgboost.__version__,
            "platform": platform.platform(),
            "n_jobs": n_jobs,
        },
    }
    atomic_json(audit_root / "STAGE4B2_PREFLIGHT.json", preflight)
    print("PREFLIGHT: PASS")
    print(f"  rows              : {EXPECTED_ROWS} ({EXPECTED_POS} pos + {EXPECTED_NEG} neg)")
    print(f"  RichRep           : {X_rich.shape}, raw NaN={observed_nan}, Inf=0")
    print(f"  BioCore           : {X_bio.shape}, exact source SHA PASS")
    print(f"  dataset signature : {sig}")
    print(f"  XGBoost           : {xgboost.__version__}")
    print(f"  n_jobs            : {n_jobs}")
    print("  protected test    : NOT LOADED")
    return lock, manifest, np.asarray(X_rich), X_bio, rich_names, y

# --------------------------------------------------------------------------------------
# Candidate space / transforms
# --------------------------------------------------------------------------------------

def enumerate_candidates(smoke: bool = False) -> List[dict]:
    candidates = []
    profiles = ["XGB_A_BASELINE"] if smoke else list(XGB_PROFILES)
    k_values = [100] if smoke else K_GRID
    imbalances = ["weighted_full", "undersample_1_to_5"]

    for profile in profiles:
        for imb in imbalances:
            candidates.append({
                "representation": "BioCore", "k": None, "profile": profile, "imbalance": imb
            })
    for rep in ["RichRep", "BioHybrid"]:
        for k in k_values:
            for profile in profiles:
                for imb in imbalances:
                    candidates.append({
                        "representation": rep, "k": int(k), "profile": profile, "imbalance": imb
                    })
    for c in candidates:
        ktxt = "NA" if c["k"] is None else str(c["k"])
        c["candidate_id"] = f"{c['representation']}__K{ktxt}__{c['profile']}__{c['imbalance']}"
    if not smoke and len(candidates) != 36:
        raise AssertionError(f"Expected 36 candidates, got {len(candidates)}")
    if smoke and len(candidates) != 6:
        raise AssertionError(f"Expected 6 smoke candidates, got {len(candidates)}")
    return candidates


def candidate_feature_count(c: dict) -> int:
    if c["representation"] == "BioCore":
        return 13
    if c["representation"] == "RichRep":
        return int(c["k"])
    return 13 + int(c["k"])


def candidate_complexity(c: dict) -> Tuple[int, int, int, str]:
    p = XGB_PROFILES[c["profile"]]
    draws = 1 if c["imbalance"] == "weighted_full" else 3
    model_cost = int(p["n_estimators"] * p["max_depth"] * draws)
    return (candidate_feature_count(c), model_cost, draws, c["candidate_id"])


def candidate_rank_key(result: dict) -> tuple:
    c = result["candidate"]
    comp = candidate_complexity(c)
    return (
        float(result["inner_metrics"]["mcc"]),
        float(result["inner_metrics"]["auprc"]),
        -comp[0], -comp[1], -comp[2],
        # lexical ID is applied explicitly by sorted() when exact numerical tie occurs
    )


def fit_rich_view(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_val_raw: np.ndarray,
    rich_names: Sequence[str],
    mi_seed: int,
    max_k: int,
) -> dict:
    if np.isinf(X_train_raw).any() or np.isinf(X_val_raw).any():
        raise RuntimeError("+/-Inf reached RichRep preprocessing")

    imputer = SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)
    Xtr = imputer.fit_transform(X_train_raw)
    Xva = imputer.transform(X_val_raw)
    if np.isnan(Xtr).any() or np.isnan(Xva).any() or np.isinf(Xtr).any() or np.isinf(Xva).any():
        raise RuntimeError("Non-finite values remain after explicit RichRep NaN->0 transform")

    var = VarianceThreshold(threshold=0.0)
    Xtr = var.fit_transform(Xtr)
    Xva = var.transform(Xva)
    kept_idx = np.flatnonzero(var.get_support())
    if Xtr.shape[1] < max_k:
        raise RuntimeError(
            f"Variance filtering left {Xtr.shape[1]} RichRep features, fewer than required K={max_k}. "
            "Stop and review; do not silently reduce K."
        )

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xva = scaler.transform(Xva)

    mi = mutual_info_classif(Xtr, y_train, random_state=mi_seed)
    if not np.isfinite(mi).all():
        raise RuntimeError("mutual_info_classif returned non-finite scores")
    # Descending MI, exact tie -> lower original feature index.
    order_local = np.lexsort((kept_idx, -mi))
    top_local = order_local[:max_k]
    top_original = kept_idx[top_local]

    return {
        "train_top": np.asarray(Xtr[:, top_local], dtype=np.float32),
        "val_top": np.asarray(Xva[:, top_local], dtype=np.float32),
        "top_original_indices": top_original.astype(int),
        "top_feature_names": [str(rich_names[i]) for i in top_original],
        "variance_kept_count": int(len(kept_idx)),
    }


def make_view(rep: str, k: Optional[int], bio_train, bio_val, rich_view: Optional[dict]):
    if rep == "BioCore":
        return np.asarray(bio_train, dtype=np.float32), np.asarray(bio_val, dtype=np.float32)
    if rich_view is None or k is None:
        raise RuntimeError("RichRep view/K missing")
    rtr = rich_view["train_top"][:, :k]
    rva = rich_view["val_top"][:, :k]
    if rep == "RichRep":
        return rtr, rva
    if rep == "BioHybrid":
        return (
            np.hstack([np.asarray(bio_train, dtype=np.float32), rtr]),
            np.hstack([np.asarray(bio_val, dtype=np.float32), rva]),
        )
    raise ValueError(rep)

# --------------------------------------------------------------------------------------
# XGBoost fitting / imbalance
# --------------------------------------------------------------------------------------

def undersample_indices(y_train: np.ndarray, seed: int) -> np.ndarray:
    pos = np.flatnonzero(y_train == 1)
    neg = np.flatnonzero(y_train == 0)
    target_neg = min(len(neg), 5 * len(pos))
    rng = np.random.default_rng(seed)
    chosen_neg = np.sort(rng.choice(neg, size=target_neg, replace=False))
    idx = np.concatenate([pos, chosen_neg])
    rng.shuffle(idx)
    return idx.astype(int)


def make_xgb(profile_name: str, y_train: np.ndarray, imbalance: str, seed: int, n_jobs: int, tiny=False):
    params = dict(XGB_PROFILES[profile_name])
    if tiny:
        params["n_estimators"] = 5
        params["max_depth"] = min(2, int(params["max_depth"]))
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    if n_pos == 0 or n_neg == 0:
        raise RuntimeError("Single-class XGBoost training partition")
    spw = (n_neg / n_pos) if imbalance == "weighted_full" else 1.0
    return XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=float(spw),
        random_state=int(seed),
        n_jobs=int(n_jobs),
        verbosity=0,
    )


def fit_predict_candidate_on_split(
    candidate: dict,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    base_seed: int,
    draw_seed_base: int,
    n_jobs: int,
    tiny: bool = False,
) -> np.ndarray:
    if candidate["imbalance"] == "weighted_full":
        model = make_xgb(candidate["profile"], ytr, "weighted_full", base_seed, n_jobs, tiny=tiny)
        model.fit(Xtr, ytr)
        return model.predict_proba(Xva)[:, 1].astype(float)

    probs = []
    for draw in range(3):
        ds = stable_seed(draw_seed_base, draw + 1)
        idx = undersample_indices(ytr, ds)
        model_seed = stable_seed(base_seed, draw + 1)
        model = make_xgb(candidate["profile"], ytr[idx], "undersample_1_to_5", model_seed, n_jobs, tiny=tiny)
        model.fit(Xtr[idx], ytr[idx])
        probs.append(model.predict_proba(Xva)[:, 1].astype(float))
    return np.mean(np.vstack(probs), axis=0)

# --------------------------------------------------------------------------------------
# Inner candidate evaluation / checkpoints
# --------------------------------------------------------------------------------------

def candidate_ckpt_path(result_root: Path, seed: int, fold: int, candidate_id: str) -> Path:
    return result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}" / "inner" / f"{candidate_id}.json"


def procedure_paths(result_root: Path, seed: int, fold: int, procedure: str):
    base = result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}" / "outer"
    return base / f"{procedure}.json", base / f"{procedure}.npz"


def fold_done_path(result_root: Path, seed: int, fold: int) -> Path:
    return result_root / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}" / "FOLD_COMPLETE.json"


def valid_json_ckpt(path: Path, execution_lock_sha: str, outer_train_hash: str) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text())
        if obj.get("execution_lock_sha256") != execution_lock_sha:
            return None
        if obj.get("outer_train_hash") != outer_train_hash:
            return None
        if obj.get("status") != "PASS":
            return None
        return obj
    except Exception:
        return None


def precompute_inner_views(
    outer_train_idx: np.ndarray,
    seed: int,
    fold: int,
    X_rich: np.ndarray,
    X_bio: np.ndarray,
    y: np.ndarray,
    rich_names: Sequence[str],
    max_k: int,
):
    y_outer = y[outer_train_idx]
    inner = StratifiedKFold(
        n_splits=N_INNER,
        shuffle=True,
        random_state=seed + fold * 10000 + 17,
    )
    views = []
    print("  PRECOMPUTE: fitting train-only RichRep preprocessing/MI once per inner split...", flush=True)
    for inner_fold, (tr_local, va_local) in enumerate(inner.split(np.zeros(len(y_outer)), y_outer), start=1):
        tr_global = outer_train_idx[tr_local]
        va_global = outer_train_idx[va_local]
        rich = fit_rich_view(
            X_rich[tr_global], y[tr_global], X_rich[va_global], rich_names,
            mi_seed=stable_seed(seed, fold, inner_fold, 4402), max_k=max_k,
        )
        views.append({
            "inner_fold": inner_fold,
            "tr_local": tr_local.astype(int),
            "va_local": va_local.astype(int),
            "y_train": y[tr_global],
            "y_val": y[va_global],
            "bio_train": X_bio[tr_global],
            "bio_val": X_bio[va_global],
            "rich": rich,
        })
        print(
            f"    inner {inner_fold}/{N_INNER}: train={len(tr_global)} val={len(va_global)} "
            f"variance-kept={rich['variance_kept_count']} MI-top={max_k}", flush=True
        )
    return views


def evaluate_candidate_inner(
    candidate: dict,
    views: List[dict],
    y_outer: np.ndarray,
    seed: int,
    fold: int,
    n_jobs: int,
    tiny: bool = False,
) -> dict:
    oof = np.full(len(y_outer), np.nan, dtype=float)
    t0 = time.time()
    for view in views:
        inner_fold = int(view["inner_fold"])
        Xtr, Xva = make_view(
            candidate["representation"], candidate["k"],
            view["bio_train"], view["bio_val"], view["rich"],
        )
        prob = fit_predict_candidate_on_split(
            candidate,
            Xtr, view["y_train"], Xva,
            base_seed=stable_seed(seed, fold, inner_fold, list(XGB_PROFILES).index(candidate["profile"]) + 1, 5501),
            draw_seed_base=stable_seed(seed, fold, inner_fold, 6601),
            n_jobs=n_jobs,
            tiny=tiny,
        )
        oof[view["va_local"]] = prob
    if np.isnan(oof).any() or np.isinf(oof).any():
        raise RuntimeError(f"Candidate {candidate['candidate_id']} produced non-finite inner OOF probabilities")
    threshold = choose_threshold(y_outer, oof)
    metrics = metric_dict(y_outer, oof, threshold)
    return {
        "candidate": candidate,
        "inner_metrics": metrics,
        "threshold": threshold,
        "feature_count": candidate_feature_count(candidate),
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def choose_best(results: List[dict]) -> dict:
    if not results:
        raise RuntimeError("No candidate results available")
    # Sort lexical ID first so exact numerical/complexity ties are deterministic.
    ordered = sorted(results, key=lambda r: r["candidate"]["candidate_id"])
    best = max(ordered, key=candidate_rank_key)
    return best

# --------------------------------------------------------------------------------------
# Outer evaluation
# --------------------------------------------------------------------------------------

def fit_outer_rich_view(outer_tr, outer_va, seed, fold, X_rich, y, rich_names, max_k):
    print("  PRECOMPUTE: fitting outer-training-only RichRep preprocessing/MI for outer evaluation...", flush=True)
    return fit_rich_view(
        X_rich[outer_tr], y[outer_tr], X_rich[outer_va], rich_names,
        mi_seed=stable_seed(seed, fold, 7701), max_k=max_k,
    )


def evaluate_outer_procedure(
    selected: dict,
    procedure: str,
    outer_tr: np.ndarray,
    outer_va: np.ndarray,
    outer_rich_view: dict,
    X_bio: np.ndarray,
    y: np.ndarray,
    seed: int,
    fold: int,
    n_jobs: int,
    tiny: bool = False,
):
    c = selected["candidate"]
    Xtr, Xva = make_view(
        c["representation"], c["k"], X_bio[outer_tr], X_bio[outer_va], outer_rich_view
    )
    prob = fit_predict_candidate_on_split(
        c, Xtr, y[outer_tr], Xva,
        base_seed=stable_seed(seed, fold, list(XGB_PROFILES).index(c["profile"]) + 1, 8801),
        draw_seed_base=stable_seed(seed, fold, 9901),
        n_jobs=n_jobs,
        tiny=tiny,
    )
    threshold = float(selected["threshold"])
    metrics = metric_dict(y[outer_va], prob, threshold)
    k = c["k"] or 0
    selected_rich_names = outer_rich_view["top_feature_names"][:k] if k else []
    return {
        "procedure": procedure,
        "selected_candidate": c,
        "selected_inner_metrics": selected["inner_metrics"],
        "threshold": threshold,
        "outer_metrics": metrics,
        "selected_richrep_feature_names": selected_rich_names,
        "selected_richrep_feature_names_sha256": sha256_text("\n".join(selected_rich_names) + ("\n" if selected_rich_names else "")),
        "variance_kept_count_outer_train": int(outer_rich_view["variance_kept_count"]),
        "probability": prob,
    }

# --------------------------------------------------------------------------------------
# One outer fold with resume
# --------------------------------------------------------------------------------------

def run_outer_fold(
    result_root: Path,
    audit_root: Path,
    execution_lock_sha: str,
    candidates: List[dict],
    seed: int,
    fold: int,
    outer_tr: np.ndarray,
    outer_va: np.ndarray,
    X_rich: np.ndarray,
    X_bio: np.ndarray,
    y: np.ndarray,
    rich_names: Sequence[str],
    n_jobs: int,
    progress_state: dict,
    smoke: bool = False,
):
    outer_train_hash = sha256_text("\n".join(map(str, outer_tr.tolist())) + "\n")
    done = valid_json_ckpt(fold_done_path(result_root, seed, fold), execution_lock_sha, outer_train_hash)
    if done is not None:
        print(f"SKIP seed={seed} fold={fold}: validated FOLD_COMPLETE checkpoint", flush=True)
        progress_state["completed"] += len(candidates) + len(PROCEDURES)
        return

    print("\n" + "=" * 110)
    print(f"OUTER seed={seed} fold={fold}/{N_OUTER} | train={len(outer_tr)} val={len(outer_va)}")
    print("=" * 110, flush=True)
    y_outer = y[outer_tr]
    max_k = 100 if smoke else MAX_K

    # Check which candidate checkpoints are already durable.
    candidate_results = []
    missing_candidates = []
    for c in candidates:
        p = candidate_ckpt_path(result_root, seed, fold, c["candidate_id"])
        obj = valid_json_ckpt(p, execution_lock_sha, outer_train_hash)
        if obj is None:
            missing_candidates.append(c)
        else:
            candidate_results.append(obj["result"])
            progress_state["completed"] += 1

    views = None
    if missing_candidates:
        views = precompute_inner_views(outer_tr, seed, fold, X_rich, X_bio, y, rich_names, max_k)

    for c in missing_candidates:
        task_start = time.time()
        result = evaluate_candidate_inner(c, views, y_outer, seed, fold, n_jobs, tiny=False)
        obj = {
            "status": "PASS",
            "stage": "4B2",
            "execution_lock_sha256": execution_lock_sha,
            "seed": seed,
            "outer_fold": fold,
            "outer_train_hash": outer_train_hash,
            "candidate_id": c["candidate_id"],
            "result": result,
        }
        atomic_json(candidate_ckpt_path(result_root, seed, fold, c["candidate_id"]), obj)
        candidate_results.append(result)
        progress_state["completed"] += 1
        progress_state["durations"].append(time.time() - task_start)
        elapsed = time.time() - progress_state["start"]
        remain = progress_state["total"] - progress_state["completed"]
        avg = float(np.mean(progress_state["durations"][-50:])) if progress_state["durations"] else float("nan")
        eta = remain * avg if np.isfinite(avg) else float("nan")
        print(
            f"CANDIDATE SAVED | {progress_state['completed']:04d}/{progress_state['total']:04d} "
            f"({100*progress_state['completed']/progress_state['total']:6.2f}%) | "
            f"seed={seed} fold={fold} | {c['candidate_id']} | "
            f"inner MCC={result['inner_metrics']['mcc']:.4f} AUPRC={result['inner_metrics']['auprc']:.4f} | "
            f"elapsed {hms(elapsed)} | ETA {hms(eta)}",
            flush=True,
        )

    if len(candidate_results) != len(candidates):
        raise RuntimeError("Candidate checkpoint count mismatch inside outer fold")

    # Select within each prespecified representation family + global using INNER results only.
    by_rep = defaultdict(list)
    for r in candidate_results:
        by_rep[r["candidate"]["representation"]].append(r)
    selected = {
        "nested_BioCore": choose_best(by_rep["BioCore"]),
        "nested_RichRep": choose_best(by_rep["RichRep"]),
        "nested_BioHybrid": choose_best(by_rep["BioHybrid"]),
        "nested_GLOBAL": choose_best(candidate_results),
    }

    # Outer Rich preprocessing is fit once on outer-training only, and reused across procedures.
    # Even BioCore-only procedure does not use it, but full/smoke both test the same code path.
    outer_rich = fit_outer_rich_view(outer_tr, outer_va, seed, fold, X_rich, y, rich_names, max_k)

    for procedure in PROCEDURES:
        json_path, npz_path = procedure_paths(result_root, seed, fold, procedure)
        existing = valid_json_ckpt(json_path, execution_lock_sha, outer_train_hash)
        if existing is not None and npz_path.is_file():
            progress_state["completed"] += 1
            print(f"OUTER SKIP | seed={seed} fold={fold} {procedure}: checkpoint exists", flush=True)
            continue

        task_start = time.time()
        out = evaluate_outer_procedure(
            selected[procedure], procedure, outer_tr, outer_va, outer_rich,
            X_bio, y, seed, fold, n_jobs, tiny=False,
        )
        prob = out.pop("probability")
        meta = {
            "status": "PASS",
            "stage": "4B2",
            "execution_lock_sha256": execution_lock_sha,
            "seed": seed,
            "outer_fold": fold,
            "outer_train_hash": outer_train_hash,
            "outer_train_rows": int(len(outer_tr)),
            "outer_val_rows": int(len(outer_va)),
            **out,
        }
        atomic_npz(npz_path, outer_val_indices=outer_va.astype(np.int32), probability=prob.astype(np.float64))
        meta["prediction_npz_sha256"] = sha256_file(npz_path)
        atomic_json(json_path, meta)
        progress_state["completed"] += 1
        progress_state["durations"].append(time.time() - task_start)
        elapsed = time.time() - progress_state["start"]
        remain = progress_state["total"] - progress_state["completed"]
        avg = float(np.mean(progress_state["durations"][-50:])) if progress_state["durations"] else float("nan")
        eta = remain * avg if np.isfinite(avg) else float("nan")
        m = meta["outer_metrics"]
        print(
            f"OUTER SAVED | {progress_state['completed']:04d}/{progress_state['total']:04d} "
            f"({100*progress_state['completed']/progress_state['total']:6.2f}%) | "
            f"seed={seed} fold={fold} {procedure} -> {meta['selected_candidate']['candidate_id']} | "
            f"MCC={m['mcc']:.4f} AUPRC={m['auprc']:.4f} AUROC={m['auroc']:.4f} | "
            f"elapsed {hms(elapsed)} | ETA {hms(eta)}",
            flush=True,
        )

    fold_done = {
        "status": "PASS",
        "execution_lock_sha256": execution_lock_sha,
        "seed": seed,
        "outer_fold": fold,
        "outer_train_hash": outer_train_hash,
        "candidate_count": len(candidates),
        "procedures": PROCEDURES,
        "completed_local": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_json(fold_done_path(result_root, seed, fold), fold_done)
    print(f"FOLD CHECKPOINT SAVED | seed={seed} fold={fold}", flush=True)

# --------------------------------------------------------------------------------------
# Aggregation / publication-ready outputs
# --------------------------------------------------------------------------------------

def aggregate_full_results(result_root: Path, audit_root: Path, fig_root: Path, lock: dict, manifest: pd.DataFrame, y: np.ndarray, candidates: List[dict]):
    inner_rows = []
    metric_rows = []
    pred_rows = []

    for seed in SEEDS:
        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        for fold, (outer_tr, outer_va) in enumerate(outer.split(np.zeros(len(y)), y), start=1):
            outer_train_hash = sha256_text("\n".join(map(str, outer_tr.tolist())) + "\n")
            done = valid_json_ckpt(fold_done_path(result_root, seed, fold), lock["execution_lock_sha256"], outer_train_hash)
            if done is None:
                raise RuntimeError(f"Cannot aggregate: seed={seed} fold={fold} is not complete")

            for c in candidates:
                obj = valid_json_ckpt(
                    candidate_ckpt_path(result_root, seed, fold, c["candidate_id"]),
                    lock["execution_lock_sha256"], outer_train_hash,
                )
                if obj is None:
                    raise RuntimeError(f"Missing candidate checkpoint {seed}/{fold}/{c['candidate_id']}")
                r = obj["result"]
                row = {
                    "seed": seed, "outer_fold": fold, **r["candidate"],
                    "feature_count": r["feature_count"],
                    "inner_threshold": r["threshold"],
                    "elapsed_seconds": r["elapsed_seconds"],
                }
                row.update({f"inner_{k}": v for k, v in r["inner_metrics"].items()})
                inner_rows.append(row)

            for procedure in PROCEDURES:
                jp, npz = procedure_paths(result_root, seed, fold, procedure)
                obj = valid_json_ckpt(jp, lock["execution_lock_sha256"], outer_train_hash)
                if obj is None or not npz.is_file():
                    raise RuntimeError(f"Missing outer procedure checkpoint {seed}/{fold}/{procedure}")
                if sha256_file(npz) != obj["prediction_npz_sha256"]:
                    raise RuntimeError(f"Prediction NPZ hash mismatch {npz}")
                with np.load(npz, allow_pickle=False) as z:
                    idx = z["outer_val_indices"].astype(int)
                    prob = z["probability"].astype(float)
                if not np.array_equal(idx, outer_va):
                    raise RuntimeError(f"Outer validation index mismatch for {seed}/{fold}/{procedure}")
                if not np.isfinite(prob).all():
                    raise RuntimeError("Non-finite outer probabilities")
                c = obj["selected_candidate"]
                mr = {
                    "procedure": procedure,
                    "seed": seed,
                    "outer_fold": fold,
                    "selected_candidate_id": c["candidate_id"],
                    "selected_representation": c["representation"],
                    "selected_k": c["k"],
                    "selected_profile": c["profile"],
                    "selected_imbalance": c["imbalance"],
                    "feature_count": candidate_feature_count(c),
                    "threshold": obj["threshold"],
                }
                mr.update(obj["outer_metrics"])
                metric_rows.append(mr)
                pred_label = (prob >= float(obj["threshold"])).astype(np.int8)
                for local, gi in enumerate(idx):
                    m = manifest.iloc[int(gi)]
                    pred_rows.append({
                        "procedure": procedure,
                        "seed": seed,
                        "outer_fold": fold,
                        "row_index": int(gi),
                        "row_id": m.row_id,
                        "sequence_sha256": m.sequence_sha256,
                        "true_label": int(y[gi]),
                        "probability": float(prob[local]),
                        "threshold": float(obj["threshold"]),
                        "predicted_label": int(pred_label[local]),
                    })

    inner_df = pd.DataFrame(inner_rows)
    metrics_df = pd.DataFrame(metric_rows)
    pred_df = pd.DataFrame(pred_rows)

    # Integrity: every procedure/seed must have one OOF probability for every development row.
    for procedure in PROCEDURES:
        for seed in SEEDS:
            sub = pred_df[(pred_df.procedure == procedure) & (pred_df.seed == seed)]
            if len(sub) != EXPECTED_ROWS or sub.row_index.nunique() != EXPECTED_ROWS:
                raise RuntimeError(f"OOF coverage failure: {procedure}, seed={seed}, rows={len(sub)}")
            if sorted(sub.row_index.tolist()) != list(range(EXPECTED_ROWS)):
                raise RuntimeError(f"OOF row-index coverage failure: {procedure}, seed={seed}")

    result_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)
    fig_root.mkdir(parents=True, exist_ok=True)
    inner_path = result_root / "STAGE4B2_INNER_CANDIDATE_SCORES.csv"
    metrics_path = result_root / "STAGE4B2_NESTED_OUTER_METRICS.csv"
    pred_path = result_root / "STAGE4B2_NESTED_OOF_PREDICTIONS.csv"
    inner_df.to_csv(inner_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    pred_df.to_csv(pred_path, index=False)

    metric_cols = ["mcc", "auprc", "auroc", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]
    summary_rows = []
    for procedure, sub in metrics_df.groupby("procedure", sort=False):
        row = {"procedure": procedure, "outer_fold_evaluations": len(sub)}
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_sd"] = float(sub[col].std(ddof=1))
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = result_root / "TABLE_STAGE4B2_NESTED_SUMMARY.csv"
    summary_df.to_csv(summary_csv, index=False)

    selection = (
        metrics_df.groupby(["procedure", "selected_candidate_id"], dropna=False)
        .size().reset_index(name="outer_folds_selected")
        .sort_values(["procedure", "outer_folds_selected", "selected_candidate_id"], ascending=[True, False, True])
    )
    selection_csv = result_root / "TABLE_STAGE4B2_SELECTION_FREQUENCY.csv"
    selection.to_csv(selection_csv, index=False)

    # Candidate inner-score stability table (development selection diagnostics; not outer performance).
    candidate_summary = (
        inner_df.groupby(["candidate_id", "representation", "k", "profile", "imbalance"], dropna=False)
        .agg(
            inner_mcc_mean=("inner_mcc", "mean"), inner_mcc_sd=("inner_mcc", "std"),
            inner_auprc_mean=("inner_auprc", "mean"), inner_auprc_sd=("inner_auprc", "std"),
            outer_training_contexts=("inner_mcc", "size"),
        ).reset_index()
        .sort_values(["inner_mcc_mean", "inner_auprc_mean"], ascending=False)
    )
    candidate_summary_csv = result_root / "TABLE_STAGE4B2_CANDIDATE_INNER_STABILITY.csv"
    candidate_summary.to_csv(candidate_summary_csv, index=False)

    # Pooled OOF metrics per seed respect fold-specific thresholds for thresholded metrics.
    pooled_rows = []
    for procedure in PROCEDURES:
        for seed in SEEDS:
            sub = pred_df[(pred_df.procedure == procedure) & (pred_df.seed == seed)].sort_values("row_index")
            md = metric_dict_from_labels(
                sub.true_label.to_numpy(dtype=int),
                sub.probability.to_numpy(dtype=float),
                sub.predicted_label.to_numpy(dtype=int),
            )
            pooled_rows.append({"procedure": procedure, "seed": seed, **md})
    pooled_df = pd.DataFrame(pooled_rows)
    pooled_csv = result_root / "STAGE4B2_POOLED_OOF_METRICS_BY_SEED.csv"
    pooled_df.to_csv(pooled_csv, index=False)

    summary_json_obj = {
        "status": "PASS",
        "stage": "4B2",
        "version": "1.0",
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "development_only": True,
        "protected_test_loaded": False,
        "candidate_space_per_outer_fold": len(candidates),
        "outer_evaluations_per_procedure": 15,
        "procedures": PROCEDURES,
        "nested_outer_summary": summary_rows,
        "notes": [
            "Outer results estimate prespecified nested procedures; inner folds alone choose K/profile/imbalance/threshold for each outer fold.",
            "No protected-test sample was loaded.",
            "Do not claim SOTA from these development results.",
            "Exact TabPFN survivor decision should be reviewed/frozen after this Stage 4B2 evidence is audited.",
        ],
    }
    summary_json = result_root / "STAGE4B2_SUMMARY.json"
    atomic_json(summary_json, summary_json_obj)

    # Q1-ready raster + vector figures, one metric per figure, 600 dpi and bold readable text.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric, ylabel in [("mcc", "MCC"), ("auprc", "AUPRC"), ("auroc", "AUROC")]:
            fig, ax = plt.subplots(figsize=(8.0, 5.2))
            order = PROCEDURES
            means = [float(metrics_df.loc[metrics_df.procedure == p, metric].mean()) for p in order]
            sds = [float(metrics_df.loc[metrics_df.procedure == p, metric].std(ddof=1)) for p in order]
            labels = [p.replace("nested_", "") for p in order]
            x = np.arange(len(order))
            ax.errorbar(x, means, yerr=sds, fmt="o", capsize=5, linewidth=1.8, markersize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=18, ha="right", fontweight="bold", fontsize=11)
            ax.set_ylabel(ylabel, fontweight="bold", fontsize=13)
            ax.set_xlabel("Nested development procedure", fontweight="bold", fontsize=13)
            ax.tick_params(axis="y", labelsize=11)
            for tick in ax.get_yticklabels():
                tick.set_fontweight("bold")
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            stem = fig_root / f"FIG_STAGE4B2_{metric.upper()}_NESTED"
            fig.savefig(str(stem) + ".png", dpi=600, bbox_inches="tight")
            fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
            plt.close(fig)
    except Exception as exc:
        # Figure failure must not invalidate computational results; record it explicitly.
        atomic_json(audit_root / "FIGURE_GENERATION_WARNING.json", {
            "status": "WARNING", "error": f"{type(exc).__name__}: {exc}"
        })

    output_paths = [inner_path, metrics_path, pred_path, summary_csv, selection_csv, candidate_summary_csv, pooled_csv, summary_json]
    sha_path = audit_root / "SHA256SUMS.txt"
    lines = [f"{sha256_file(p)}  {p.relative_to(ROOT)}" for p in output_paths]
    sha_path.write_text("\n".join(lines) + "\n")

    integrity = {
        "status": "PASS",
        "stage": "4B2",
        "version": "1.0",
        "completed_local": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
        "development_rows": EXPECTED_ROWS,
        "candidate_inner_records": int(len(inner_df)),
        "expected_candidate_inner_records": 36 * 15,
        "outer_metric_records": int(len(metrics_df)),
        "expected_outer_metric_records": 4 * 15,
        "oof_prediction_records": int(len(pred_df)),
        "expected_oof_prediction_records": 4 * 3 * EXPECTED_ROWS,
        "protected_test_loaded": False,
        "resume_contract": "atomic candidate/procedure checkpoints; completed folds skipped on identical rerun",
        "artifacts": [str(p.relative_to(ROOT)) for p in output_paths],
        "sha256s": str(sha_path.relative_to(ROOT)),
    }
    if integrity["candidate_inner_records"] != integrity["expected_candidate_inner_records"]:
        raise RuntimeError("Final candidate-inner record count mismatch")
    if integrity["outer_metric_records"] != integrity["expected_outer_metric_records"]:
        raise RuntimeError("Final outer-metric record count mismatch")
    if integrity["oof_prediction_records"] != integrity["expected_oof_prediction_records"]:
        raise RuntimeError("Final OOF record count mismatch")
    atomic_json(audit_root / "STAGE4B2_INTEGRITY_REPORT.json", integrity)
    return summary_df, selection, integrity

# --------------------------------------------------------------------------------------
# Self-test / smoke
# --------------------------------------------------------------------------------------

def self_test(n_jobs: int):
    print("=" * 90)
    print("Stage 4B2 helper self-test")
    print("=" * 90)
    rng = np.random.default_rng(123)
    n = 120
    y = np.array([1] * 20 + [0] * 100, dtype=np.int8)
    rng.shuffle(y)
    Xr = rng.normal(size=(n, 30))
    Xr[3, 2] = np.nan
    Xr[:, 29] = 1.0  # constant -> variance filter
    Xb = rng.normal(size=(n, 13))
    tr = np.arange(0, 90)
    va = np.arange(90, 120)
    view = fit_rich_view(Xr[tr], y[tr], Xr[va], [f"r{i}" for i in range(30)], 101, 10)
    if view["train_top"].shape != (90, 10):
        raise RuntimeError("self-test RichRep transform shape failure")
    idx = undersample_indices(y[tr], 44)
    if int(np.sum(y[tr][idx] == 0)) > 5 * int(np.sum(y[tr][idx] == 1)):
        raise RuntimeError("self-test undersampling failure")
    c = {"representation": "BioHybrid", "k": 10, "profile": "XGB_A_BASELINE", "imbalance": "undersample_1_to_5", "candidate_id": "selftest"}
    Xtr, Xva = make_view("BioHybrid", 10, Xb[tr], Xb[va], view)
    p = fit_predict_candidate_on_split(c, Xtr, y[tr], Xva, 1234, 5678, max(1, min(n_jobs, 2)), tiny=True)
    if p.shape != (30,) or not np.isfinite(p).all():
        raise RuntimeError("self-test XGBoost prediction failure")
    t = choose_threshold(y[va], p)
    md = metric_dict(y[va], p, t)
    print(f"SELF-TEST: PASS | prob shape={p.shape} threshold={t:.3f} MCC={md['mcc']:.4f}")


def run_smoke(lock, manifest, X_rich, X_bio, rich_names, y, n_jobs):
    candidates = enumerate_candidates(smoke=True)
    seed = 101
    outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
    outer_tr, outer_va = next(iter(outer.split(np.zeros(len(y)), y)))
    total = len(candidates) + len(PROCEDURES)
    progress = {"start": time.time(), "completed": 0, "total": total, "durations": []}
    run_outer_fold(
        SMOKE_RESULT_ROOT, SMOKE_AUDIT_ROOT, lock["execution_lock_sha256"],
        candidates, seed, 1, outer_tr, outer_va, X_rich, X_bio, y, rich_names,
        n_jobs, progress, smoke=True,
    )
    atomic_json(SMOKE_AUDIT_ROOT / "STAGE4B2_SMOKE_REPORT.json", {
        "status": "PASS",
        "execution_lock_sha256": lock["execution_lock_sha256"],
        "candidate_count": len(candidates),
        "outer_seed": seed,
        "outer_fold": 1,
        "protected_test_loaded": False,
        "note": "Diagnostic only; smoke results are not part of Stage 4B2 scientific results.",
    })
    print("STAGE 4B2 SMOKE TEST: PASS")

# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true", help="validate all locked inputs, then stop")
    parser.add_argument("--self-test", action="store_true", help="run synthetic helper self-test, then stop")
    parser.add_argument("--smoke-test", action="store_true", help="run one diagnostic outer fold with six candidates")
    parser.add_argument("--n-jobs", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.n_jobs < 1:
        raise SystemExit("--n-jobs must be >=1")

    print("=" * 110)
    print("BioB3P-Trust — Stage 4B2 Nested XGBoost Funnel v1.0")
    print("=" * 110)
    print("B-PRIMARY DEVELOPMENT ONLY | true nested CV | raw RichRep + frozen BioCore")
    print("No global homology filtering | No peptide deletion for Moran/Geary NaN | Protected test NOT loaded")
    print("Atomic checkpoints + automatic resume on identical rerun")
    print()

    try:
        if args.self_test:
            self_test(args.n_jobs)
            return

        audit_root = SMOKE_AUDIT_ROOT if args.smoke_test else AUDIT_ROOT
        lock, manifest, X_rich, X_bio, rich_names, y = run_preflight(audit_root, args.n_jobs)
        if args.preflight_only:
            print("STAGE 4B2 PREFLIGHT: PASS")
            return
        if args.smoke_test:
            run_smoke(lock, manifest, X_rich, X_bio, rich_names, y, args.n_jobs)
            return

        candidates = enumerate_candidates(smoke=False)
        total_tasks = len(candidates) * len(SEEDS) * N_OUTER + len(PROCEDURES) * len(SEEDS) * N_OUTER
        progress = {"start": time.time(), "completed": 0, "total": total_tasks, "durations": []}
        print(f"FULL SCREEN: candidates/outer fold={len(candidates)}, outer folds={len(SEEDS)*N_OUTER}, durable tasks={total_tasks}")
        print("If interrupted, rerun this exact command. Completed validated checkpoints will be skipped.")

        for seed in SEEDS:
            outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
            for fold, (outer_tr, outer_va) in enumerate(outer.split(np.zeros(len(y)), y), start=1):
                run_outer_fold(
                    RESULT_ROOT, AUDIT_ROOT, lock["execution_lock_sha256"], candidates,
                    seed, fold, outer_tr.astype(int), outer_va.astype(int),
                    X_rich, X_bio, y, rich_names, args.n_jobs, progress, smoke=False,
                )

        summary_df, selection_df, integrity = aggregate_full_results(
            RESULT_ROOT, AUDIT_ROOT, FIG_ROOT, lock, manifest, y, candidates
        )
        print("\n" + "=" * 110)
        print("STAGE 4B2 NESTED XGBOOST FUNNEL: PASS")
        print("=" * 110)
        print(summary_df.to_string(index=False))
        print()
        print(f"Results   : {RESULT_ROOT}")
        print(f"Audits    : {AUDIT_ROOT}")
        print(f"Figures   : {FIG_ROOT} (600-dpi PNG + vector PDF when figure generation succeeds)")
        print(f"Integrity : {AUDIT_ROOT / 'STAGE4B2_INTEGRITY_REPORT.json'}")
        print("Protected test loaded by this script: False")
        print("NEXT: audit Stage 4B2 evidence and freeze only the top 1-2 survivors before TabPFN.")

    except KeyboardInterrupt:
        print("\n" + "=" * 110)
        print("STAGE 4B2: PAUSED SAFELY")
        print("Completed candidate/procedure checkpoints are durable.")
        print("Rerun the identical command to resume. The currently interrupted candidate may be recomputed.")
        print("=" * 110)
        raise SystemExit(130)
    except Exception as exc:
        AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
        failure = {
            "status": "FAIL",
            "time_local": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "protected_test_loaded": False,
        }
        atomic_json(AUDIT_ROOT / "STAGE4B2_FAILURE.json", failure)
        print("\nSTAGE 4B2: FAIL")
        print(f"Reason: {type(exc).__name__}: {exc}")
        print(f"Failure record: {AUDIT_ROOT / 'STAGE4B2_FAILURE.json'}")
        raise


if __name__ == "__main__":
    main()
