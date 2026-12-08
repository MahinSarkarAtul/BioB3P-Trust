#!/usr/bin/env python3
from __future__ import annotations

"""BioB3P-Trust XAI v1.1.2 — post-lock runtime-lineage technical layer.

This module DOES NOT change the locked XAI estimands, cohorts, feature groups,
faithfulness definitions, statistics, threshold, calibration, or predictor.
It repairs only the executable reconstruction lineage for PRIMARY cross-fitted
XAI by reproducing the historical T4 runtime that generated the authoritative
OOF probabilities (TabPFN distribution 7.1.1, V2.6 checkpoint, historical
MI/model seeds, and original training-row order).

The original v1.1 common module remains immutable and hash-bound by the parent
protocol lock. This module imports and reuses its scientific definitions.
"""

import gc
import hashlib
import importlib.metadata as md
import importlib.util
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import attempt5_xai_common_v1_1 as P
from attempt5_xai_common_v1_1 import *  # noqa: F401,F403 — intentionally inherit frozen science

VERSION = "1.1.2"
AMEND_REL = Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.2.json")
HIST_LOCK_REL = Path("locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json")
HIST_RUNNER29_REL = Path("code/29_stage4b3c_nested_tabpfn26_v1.py")
HIST_RUNNER32_REL = Path("code/32_stage4b3d_t4_5seed_confirm_v1.py")
EXPECTED_PARENT_PROTOCOL_PAYLOAD = "04577f41f24cbef70754641fdfb008917070bc9d7b9865bb3ce9fe26d71654a9"
EXPECTED_HIST_TABPFN = "7.1.1"
EXPECTED_HIST_SOFTWARE = {
    "python": "3.10.19",
    "numpy": "1.26.4",
    "pandas": "2.3.3",
    "scipy": "1.15.2",
    "scikit_learn": "1.7.2",
    "torch": "2.7.0+cu128",
    "cuda_runtime": "12.8",
    "tabpfn_distribution": "7.1.1",
}
HIST_MI_TAG = 5201
HIST_MODEL_TAG = 9101
HIST_N_ESTIMATORS = 8
HIST_FIDELITY_LOCK_TOL = float(P.BASELINE_PROB_TOL)  # preserve v1.1 precommitted 0.005 gate
HIST_FIDELITY_EXACT_GRADE_TOL = 1e-4  # descriptive quality flag only; NOT a new promotion gate


def _import_project_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise XAIError(f"Cannot import project module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def historical_index_hash(idx: np.ndarray) -> str:
    """Exact Stage4B3C/D index-hash convention (int64 raw bytes)."""
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def historical_stable_seed(*parts: int) -> int:
    text = "|".join(str(int(x)) for x in parts)
    v = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    return int(v % 2_000_000_000 + 1)


def historical_final_paths(root: Path, seed: int, fold: int) -> tuple[Path, Path]:
    stage = "stage4b3c_tabpfn26_v1" if int(seed) in HISTORICAL_SEEDS else "stage4b3d_t4_5seed_v1"
    base = root / f"results/{stage}/checkpoints/seed_{int(seed):04d}/fold_{int(fold):02d}"
    return require(base / "T4.json", "historical T4 final JSON"), require(base / "T4.npz", "historical T4 final NPZ")


def load_historical_lock(root: Path) -> dict:
    o = read_json(require(root / HIST_LOCK_REL, "historical Stage4B3D T4 lock"))
    stored = o.get("execution_lock_sha256")
    body = dict(o)
    body.pop("execution_lock_sha256", None)
    if stored != canonical_hash(body):
        raise XAIError("Historical Stage4B3D T4 lock self-hash invalid")
    sw = o.get("software", {})
    tp = o.get("tabpfn", {})
    for k, v in EXPECTED_HIST_SOFTWARE.items():
        if str(sw.get(k)) != str(v):
            raise XAIError(f"Historical software lineage drift for {k}: {sw.get(k)!r} != {v!r}")
    expected_tab = {
        "package_version": "7.1.1",
        "model_version": "v2.6",
        "scientific_device": "cuda",
        "scientific_n_estimators": 8,
        "scientific_fit_mode": "low_memory",
        "scientific_memory_saving_mode": True,
        "scientific_inference_precision": "auto",
        "ignore_pretraining_limits": False,
        "balance_probabilities": False,
        "average_before_softmax": False,
        "validation_prediction_batching": "FORBIDDEN",
        "checkpoint_sha256": EXPECTED_V26_SHA,
    }
    for k, v in expected_tab.items():
        if tp.get(k) != v:
            raise XAIError(f"Historical T4 TabPFN lock drift for {k}: {tp.get(k)!r} != {v!r}")
    return o


def verify_amendment(root: Path) -> dict:
    a = read_json(require(root / AMEND_REL, "XAI v1.1.2 technical amendment"))
    verify_self_hash(a, "amendment_payload_sha256")
    if a.get("status") != "XAI_RUNTIME_LINEAGE_TECHNICAL_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS":
        raise XAIError("XAI v1.1.2 technical amendment status drift")
    if a.get("parent_protocol_lock_payload_sha256") != EXPECTED_PARENT_PROTOCOL_PAYLOAD:
        raise XAIError("XAI v1.1.2 parent protocol payload drift")
    for rel, wanted in a.get("code_sha256", {}).items():
        got = sha256_file(require(root / rel, rel))
        if got != wanted:
            raise XAIError(f"XAI v1.1.2 amended code drift: {rel}\nlocked={wanted}\ncurrent={got}")
    for rel, wanted in a.get("lineage_sha256", {}).items():
        got = sha256_file(require(root / rel, rel))
        if got != wanted:
            raise XAIError(f"XAI v1.1.2 lineage artifact drift: {rel}\nlocked={wanted}\ncurrent={got}")
    return a


def load_protocol(root: Path) -> dict:
    parent = P.load_protocol(root)
    if parent.get("lock_payload_sha256") != EXPECTED_PARENT_PROTOCOL_PAYLOAD:
        raise XAIError("Unexpected parent XAI v1.1 protocol lock payload")
    amendment = verify_amendment(root)
    out = dict(parent)
    out["technical_amendment_v1_1_2"] = amendment
    return out


def historical_runtime_versions() -> dict[str, Any]:
    import torch
    import sklearn
    import scipy
    import pandas
    out = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
        "tabpfn_distribution": md.version("tabpfn"),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for k, expected in EXPECTED_HIST_SOFTWARE.items():
        if str(out.get(k)) != str(expected):
            raise XAIError(f"Historical XAI runtime mismatch {k}: observed={out.get(k)!r} expected={expected!r}")
    if not out["cuda_available"]:
        raise XAIError("Historical T4 XAI reconstruction requires CUDA, matching the frozen T4 runner")
    return out


def load_bio(root: Path):
    """Load frozen data with current helper, but enforce HISTORICAL TabPFN runtime separately."""
    bio = _import_project_module(root / BIO_COMMON_REL, "attempt5_biofusion_common_v1_2_for_xai_hist")
    bundle = bio.load_data(root, True)
    env = historical_runtime_versions()
    ck = bio.find_v26_checkpoint()
    if sha256_file(ck) != EXPECTED_V26_SHA:
        raise XAIError("Frozen TabPFN V2.6 checkpoint drift")
    load_historical_lock(root)
    return bio, bundle, env, ck


def historical_fusion_view(bio, bundle, tr: np.ndarray, va: np.ndarray, seed: int, fold: int):
    xtr_raw = np.asarray(bundle.X_fusion[tr])
    xva_raw = np.asarray(bundle.X_fusion[va])
    ytr = np.asarray(bundle.y[tr], np.int8)
    imp = SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)
    xtr = imp.fit_transform(xtr_raw)
    xva = imp.transform(xva_raw)
    if not np.isfinite(xtr).all() or not np.isfinite(xva).all():
        raise XAIError("Non-finite values remain after historical NaN->0")
    var = VarianceThreshold(threshold=0.0)
    xtr = var.fit_transform(xtr)
    xva = var.transform(xva)
    kept = np.flatnonzero(var.get_support())
    if xtr.shape[1] < 700:
        raise XAIError("Historical variance filter left fewer than 700 features")
    scaler = StandardScaler()
    xtr = scaler.fit_transform(xtr)
    xva = scaler.transform(xva)
    mi_seed = historical_stable_seed(seed, fold, HIST_MI_TAG)
    mi = mutual_info_classif(xtr, ytr, random_state=int(mi_seed))
    if not np.isfinite(mi).all():
        raise XAIError("Historical mutual_info_classif produced non-finite values")
    order_local = np.lexsort((kept, -mi))
    top_local = order_local[:700]
    top_original = kept[top_local].astype(int)
    names = [str(bundle.fusion_names[i]) for i in top_original]
    return bio.View(
        np.asarray(xtr[:, top_local], dtype=np.float32),
        np.asarray(xva[:, top_local], dtype=np.float32),
        top_original,
        names,
        int(len(kept)),
    ), int(mi_seed)


def historical_make_tabpfn(ckpt: Path, model_seed: int, hist_lock: dict):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    if md.version("tabpfn") != EXPECTED_HIST_TABPFN:
        raise XAIError(f"Historical T4 reconstruction requires tabpfn=={EXPECTED_HIST_TABPFN}")
    tp = hist_lock["tabpfn"]
    if sha256_file(ckpt) != tp["checkpoint_sha256"]:
        raise XAIError("Historical T4 checkpoint SHA drift")
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_6,
        model_path=Path(ckpt),
        device="cuda",
        n_estimators=int(tp["scientific_n_estimators"]),
        random_state=int(model_seed),
        fit_mode=tp["scientific_fit_mode"],
        memory_saving_mode=bool(tp["scientific_memory_saving_mode"]),
        inference_precision=tp["scientific_inference_precision"],
        ignore_pretraining_limits=bool(tp["ignore_pretraining_limits"]),
        balance_probabilities=bool(tp["balance_probabilities"]),
        average_before_softmax=bool(tp["average_before_softmax"]),
        n_preprocessing_jobs=1,
    )
    return model


def _load_historical_final(root: Path, seed: int, fold: int, tr: np.ndarray, va: np.ndarray, hist_lock: dict) -> dict:
    js, npz = historical_final_paths(root, seed, fold)
    obj = read_json(js)
    if obj.get("status") != "PASS" or obj.get("branch", {}).get("id") != "T4":
        raise XAIError(f"Historical T4 final metadata invalid seed={seed} fold={fold}")
    expected_exec = (
        "8d059d6fcc75aaddcb451d42581fdb2b43bfb137f276793ecd700afaf5db8324"
        if int(seed) in HISTORICAL_SEEDS
        else hist_lock["execution_lock_sha256"]
    )
    if obj.get("execution_lock_sha256") != expected_exec:
        raise XAIError(f"Historical T4 final execution lock mismatch seed={seed} fold={fold}")
    if obj.get("outer_train_hash") != historical_index_hash(tr) or obj.get("outer_val_hash") != historical_index_hash(va):
        raise XAIError(f"Historical T4 final split hash mismatch seed={seed} fold={fold}")
    model_seed = historical_stable_seed(seed, fold, HIST_MODEL_TAG)
    if int(obj.get("model_seed", -1)) != int(model_seed):
        raise XAIError(f"Historical T4 outer model seed mismatch seed={seed} fold={fold}")
    with np.load(npz, allow_pickle=False) as z:
        va_saved = np.asarray(z["outer_val_indices"], np.int64)
        p_saved = np.asarray(z["outer_probabilities"], float)
        selected_saved = np.asarray(z["selected_source_indices"], np.int64)
        pred_saved = np.asarray(z["outer_pred_labels"], np.int8)
    if not np.array_equal(va_saved, np.asarray(va, np.int64)):
        raise XAIError(f"Historical T4 final outer validation indices drift seed={seed} fold={fold}")
    if p_saved.shape != (len(va),) or selected_saved.shape != (700,) or pred_saved.shape != (len(va),):
        raise XAIError(f"Historical T4 final NPZ shape drift seed={seed} fold={fold}")
    if not np.isfinite(p_saved).all():
        raise XAIError(f"Historical T4 final probabilities non-finite seed={seed} fold={fold}")
    return {"json": obj, "prob": p_saved, "selected": selected_saved, "pred": pred_saved, "model_seed": int(model_seed)}


def reconstruct_fold_model(bio, bundle, ck, root: Path, seed: int, fold: int, tr: np.ndarray, outer_va: np.ndarray, explain_rows: np.ndarray):
    """Recreate the EXACT historical T4 outer-fold execution contract.

    Key corrections relative to failed v1.1 canary:
      * TabPFN distribution 7.1.1, not current 8.4.0;
      * MI seed stable_seed(seed, fold, 5201), not deployment tag 7701;
      * model seed stable_seed(seed, fold, 9101), not deployment tag 9901;
      * no training-row permutation (historical full-distribution runner kept order).
    """
    outer_va = np.asarray(outer_va, dtype=int)
    explain_rows = np.asarray(explain_rows, dtype=int)
    tr = np.asarray(tr, dtype=int)
    if not set(map(int, explain_rows)).issubset(set(map(int, outer_va))):
        raise XAIError(f"XAI rows escape outer validation fold seed={seed} fold={fold}")

    protocol = load_protocol(root)
    amendment = protocol["technical_amendment_v1_1_2"]
    hist_lock = load_historical_lock(root)
    historical_runtime_versions()

    full_view, mi_seed = historical_fusion_view(bio, bundle, tr, outer_va, seed, fold)
    saved = _load_historical_final(root, seed, fold, tr, outer_va, hist_lock)
    if not np.array_equal(np.asarray(full_view.selected, np.int64), saved["selected"]):
        n = int(np.sum(np.asarray(full_view.selected, np.int64) != saved["selected"]))
        raise XAIError(f"Historical MI700 reconstruction drift seed={seed} fold={fold}: {n}/700 selected positions differ")

    ref_full = authoritative_t4_prob(bundle, seed, fold, outer_va, require_full_fold=True)
    saved_delta = np.abs(saved["prob"] - ref_full)
    if float(saved_delta.max()) > 1e-12:
        raise XAIError(f"Saved historical T4 NPZ disagrees with authoritative OOF CSV seed={seed} fold={fold}: {saved_delta.max():.6g}")

    model_seed = saved["model_seed"]
    model = historical_make_tabpfn(ck, model_seed, hist_lock)
    try:
        model.fit(full_view.train, np.asarray(bundle.y[tr], np.int8))  # historical row order: NO permutation
        p_full = np.asarray(model.predict_proba(full_view.val)[:, 1], dtype=float)  # intact full outer fold
    except Exception:
        del model
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        raise

    if p_full.shape != ref_full.shape or not np.isfinite(p_full).all():
        raise XAIError(f"Historical T4 reconstruction probabilities invalid seed={seed} fold={fold}")
    delta = np.abs(p_full - ref_full)
    threshold, threshold_hex = exact_d1_threshold(bio, bundle, root, seed, fold, tr)
    hard_ref = (ref_full >= threshold).astype(np.int8)
    hard_rebuilt = (p_full >= threshold).astype(np.int8)
    if float(delta.max()) > HIST_FIDELITY_LOCK_TOL:
        del model
        raise XAIError(
            f"Historical T4 reproduction drift seed={seed} fold={fold}: "
            f"max|delta p|={delta.max():.6g} > locked tolerance {HIST_FIDELITY_LOCK_TOL}"
        )
    if not np.array_equal(hard_ref, hard_rebuilt):
        mismatch = int(np.sum(hard_ref != hard_rebuilt))
        del model
        raise XAIError(f"Historical D1 hard decisions not reproduced seed={seed} fold={fold}: {mismatch}/{len(outer_va)}")

    pos = {int(r): i for i, r in enumerate(outer_va)}
    ix = np.asarray([pos[int(r)] for r in explain_rows], dtype=int)
    view = bio.View(full_view.train, full_view.val[ix], full_view.selected, full_view.names, full_view.kept)
    p = p_full[ix]
    ref = ref_full[ix]
    fidelity_grade = "EXACT_GRADE" if float(delta.max()) <= HIST_FIDELITY_EXACT_GRADE_TOL else "LOCKED_TOLERANCE_PASS"
    return view, model, p, ref, threshold, threshold_hex, {
        "runtime_lineage": "historical_stage4b3c_d_tabpfn_7.1.1",
        "technical_amendment_payload_sha256": amendment["amendment_payload_sha256"],
        "tabpfn_distribution": md.version("tabpfn"),
        "checkpoint_sha256": sha256_file(ck),
        "mi_seed": int(mi_seed),
        "model_seed": int(model_seed),
        "training_row_policy": "historical_full_distribution_original_order_no_permutation",
        "full_outer_fold_reproduction_n": int(len(outer_va)),
        "explained_rows_n": int(len(explain_rows)),
        "selected_MI700_exact_match_to_saved_final": True,
        "saved_final_vs_authoritative_max_abs_delta": float(saved_delta.max()),
        "max_abs_probability_delta": float(delta.max()),
        "mean_abs_probability_delta": float(delta.mean()),
        "hard_decision_agreement_n": int(len(outer_va)),
        "fidelity_grade": fidelity_grade,
        "locked_probability_tolerance": float(HIST_FIDELITY_LOCK_TOL),
        "exact_grade_descriptive_tolerance": float(HIST_FIDELITY_EXACT_GRADE_TOL),
    }


def self_test():
    P.self_test()
    assert historical_stable_seed(101, 1, 1, 7101) == 146016422
    assert historical_stable_seed(101, 1, 2, 7101) == 1892330009
    assert historical_stable_seed(101, 1, 3, 7101) == 636719379
    assert historical_stable_seed(101, 1, 9101) == 1677832841
    assert historical_stable_seed(101, 1, 5201) == 1626889661
    assert HIST_FIDELITY_LOCK_TOL == 0.005
    print("ATTEMPT5 XAI v1.1.2 RUNTIME-LINEAGE COMMON SELF-TEST: PASS")
    print("Historical TabPFN distribution       : 7.1.1")
    print("Historical MI/model tags             : 5201 / 9101")
    print("Historical full-training row policy  : original order / no permutation")
    print("Scientific XAI definitions changed   : FALSE")


if __name__ == "__main__":
    self_test()
