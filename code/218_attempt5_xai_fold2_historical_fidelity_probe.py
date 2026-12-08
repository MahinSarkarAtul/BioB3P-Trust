#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import attempt5_xai_common_v1_1_10 as C

VERSION = "218.1"
SEED = 101
FOLD = 2


def sha_arr(x):
    a = np.ascontiguousarray(np.asarray(x))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(b"|")
    h.update(",".join(map(str, a.shape)).encode())
    h.update(b"|")
    h.update(a.tobytes())
    return h.hexdigest()


def safe_import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    old = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old
        raise
    return mod


def model_snapshot(m):
    keys = [
        "model_path", "device", "n_estimators", "random_state", "fit_mode",
        "memory_saving_mode", "inference_precision", "ignore_pretraining_limits",
        "balance_probabilities", "average_before_softmax", "n_preprocessing_jobs",
        "softmax_temperature", "auto_scale_n_estimators",
    ]
    return {k: str(getattr(m, k, "UNAVAILABLE")) for k in keys}


def cleanup(model=None):
    try:
        if model is not None:
            del model
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home()/"BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    # Bind to the exact current pre-protected lineage and read-only technical evidence.
    C.load_literature_protocol_lock(root)
    C.load_streamline_amendment(root)
    C.assert_primary_before_protected(root)
    C.load_verified_preflight(root)
    C.verify_historical_reproduction_diagnostics(root)

    runner_path = root / C.HIST_RUNNER32_REL
    if C.sha256_file(runner_path) != C.EXPECTED_RUNNER32_SHA:
        raise C.XAIError("Original Stage4B3D runner32 hash drift")

    R = safe_import(runner_path, "stage4b3d_original_for_218")
    lock = R.load_execution_lock(root, runner_path)
    manifest, y, fused, names = R.load_data(root, lock)

    bio, bundle, env, ckpt = C.load_bio_historical(root)

    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, va = list(outer.split(np.zeros(len(y)), y))[FOLD - 1]
    tr = np.asarray(tr, int)
    va = np.asarray(va, int)

    original_view = R.build_outer_view(tr, va, SEED, FOLD, fused, y, names)
    current_view, current_mi_seed = C.historical_fusion_view(bio, bundle, tr, va, SEED, FOLD)

    orig_train = np.asarray(original_view["train"], np.float32)
    orig_val = np.asarray(original_view["val"], np.float32)
    curr_train = np.asarray(current_view.train, np.float32)
    curr_val = np.asarray(current_view.val, np.float32)

    orig_selected = np.asarray(original_view["top_original"], np.int64)
    curr_selected = np.asarray(current_view.selected, np.int64)
    selected_equal = np.array_equal(orig_selected, curr_selected)
    train_equal = np.array_equal(orig_train, curr_train)
    val_equal = np.array_equal(orig_val, curr_val)

    model_seed = R.stable_seed(SEED, FOLD, 9101)
    xai_model_seed = C.historical_stable_seed(SEED, FOLD, C.HIST_MODEL_TAG)
    if model_seed != xai_model_seed:
        raise C.XAIError("Original runner vs XAI model seed differs")

    m_orig_probe = R.make_tabpfn(lock, model_seed)
    m_xai_probe = C.historical_make_tabpfn(ckpt, model_seed, C.load_historical_lock(root))
    snap_orig = model_snapshot(m_orig_probe)
    snap_xai = model_snapshot(m_xai_probe)
    cleanup(m_orig_probe); cleanup(m_xai_probe)
    constructor_equal = snap_orig == snap_xai

    print("=" * 120)
    print(f"ATTEMPT5 XAI FOLD-2 HISTORICAL FIDELITY PROBE {VERSION}")
    print("Purpose                         : determine whether fold2 >0.005 is original-runner/runtime behavior or XAI wrapper behavior")
    print("Scientific XAI values           : NOT READ / NOT GENERATED")
    print("Protected benchmark             : NOT ACCESSED")
    print("Predictor/threshold/calibration : UNCHANGED")
    print(f"seed/fold                       : {SEED}/{FOLD}")
    print(f"Original vs XAI MI700 indices   : {'EXACT' if selected_equal else 'DIFFER'}")
    print(f"Original vs XAI train arrays    : {'BYTE-IDENTICAL' if train_equal else 'DIFFER'}")
    print(f"Original vs XAI val arrays      : {'BYTE-IDENTICAL' if val_equal else 'DIFFER'}")
    print(f"Constructor snapshots equal     : {constructor_equal}")
    print(flush=True)

    print("[1/2] Running exact original hash-locked Stage4B3D fit_predict for seed101/fold2...", flush=True)
    p_orig, peak_mb = R.fit_predict(lock, orig_train, y[tr], orig_val, model_seed)
    p_orig = np.asarray(p_orig, float)
    cleanup()

    print("[2/2] Running current XAI historical reconstruction for the same fold...", flush=True)
    m_xai = C.historical_make_tabpfn(ckpt, model_seed, C.load_historical_lock(root))
    try:
        m_xai.fit(curr_train, np.asarray(bundle.y[tr], np.int8))
        p_xai = C.predict_intact(m_xai, curr_val)
    finally:
        cleanup(m_xai)
    p_xai = np.asarray(p_xai, float)

    ref = C.authoritative_t4_prob(bundle, SEED, FOLD, va, require_full_fold=True)
    threshold, threshold_hex, _ = C.exact_d1_threshold(bundle, root, SEED, FOLD, tr)

    d_orig = np.abs(p_orig - ref)
    d_xai = np.abs(p_xai - ref)
    d_ox = np.abs(p_orig - p_xai)
    hard_ref = (ref >= threshold)
    hard_orig = (p_orig >= threshold)
    hard_xai = (p_xai >= threshold)

    orig_d1_mismatch = int(np.sum(hard_orig != hard_ref))
    xai_d1_mismatch = int(np.sum(hard_xai != hard_ref))
    ox_d1_mismatch = int(np.sum(hard_orig != hard_xai))

    parent_tol = float(C.HIST_FIDELITY_LOCK_TOL)
    original_pass = float(d_orig.max()) <= parent_tol
    xai_pass = float(d_xai.max()) <= parent_tol

    if not (selected_equal and train_equal and val_equal and constructor_equal):
        classification = "INPUT_OR_CONSTRUCTOR_MISMATCH"
        next_rule = "Correct input/constructor mismatch. Do not relax the 0.005 gate."
    elif float(d_ox.max()) <= 1e-12 and not original_pass:
        classification = "ORIGINAL_RUNNER_SAME_FOLD2_OFFSET_TODAY"
        next_rule = (
            "The exact original runner and XAI reconstruction agree today, but both exceed the frozen 0.005 probability ceiling. "
            "Do not resume primary XAI and do not raise the ceiling ad hoc. Next step is an all-25-fold technical fidelity census using runtime metadata only."
        )
    elif original_pass and not xai_pass:
        classification = "XAI_RECONSTRUCTION_PATH_MISMATCH"
        next_rule = "Fix the XAI reconstruction path; retain the frozen 0.005 gate."
    elif original_pass and xai_pass:
        classification = "TRANSIENT_OR_NONREPRODUCED_FAILURE"
        next_rule = "The fold now satisfies the frozen gate in both paths; investigate the failed run state before resuming."
    else:
        classification = "ORIGINAL_AND_XAI_DIFFER_TODAY"
        next_rule = "Additional runtime-state diagnosis is required; do not resume primary XAI."

    report = {
        "version": VERSION,
        "status": "DIAGNOSTIC_COMPLETE",
        "seed": SEED,
        "fold": FOLD,
        "classification": classification,
        "next_rule": next_rule,
        "runner32_sha256": C.sha256_file(runner_path),
        "model_seed": int(model_seed),
        "mi_seed": int(current_mi_seed),
        "input_equivalence": {
            "selected_indices_exact": bool(selected_equal),
            "train_array_exact": bool(train_equal),
            "val_array_exact": bool(val_equal),
            "original_train_sha256": sha_arr(orig_train),
            "xai_train_sha256": sha_arr(curr_train),
            "original_val_sha256": sha_arr(orig_val),
            "xai_val_sha256": sha_arr(curr_val),
        },
        "constructor_equal": bool(constructor_equal),
        "parent_probability_ceiling": parent_tol,
        "original_runner_vs_authoritative": {
            "max_abs_delta": float(d_orig.max()),
            "mean_abs_delta": float(d_orig.mean()),
            "parent_ceiling_pass": bool(original_pass),
            "d1_hard_mismatch_count": orig_d1_mismatch,
            "peak_cuda_mb": float(peak_mb),
        },
        "xai_reconstruction_vs_authoritative": {
            "max_abs_delta": float(d_xai.max()),
            "mean_abs_delta": float(d_xai.mean()),
            "parent_ceiling_pass": bool(xai_pass),
            "d1_hard_mismatch_count": xai_d1_mismatch,
        },
        "original_vs_xai_today": {
            "max_abs_delta": float(d_ox.max()),
            "mean_abs_delta": float(d_ox.mean()),
            "d1_hard_mismatch_count": ox_d1_mismatch,
        },
        "threshold_hex": threshold_hex,
        "runtime": {
            "python": platform.python_version(),
            "pythonpath": os.environ.get("PYTHONPATH"),
            "historical_environment": env,
        },
        "scientific_xai_values_read": False,
        "scientific_xai_outputs_written": False,
        "protected_benchmark_accessed": False,
        "predictor_changed": False,
        "threshold_changed": False,
        "calibration_changed": False,
    }
    report["payload_sha256"] = C.canonical_hash(report)

    out = root / "audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FOLD2_HISTORICAL_FIDELITY_PROBE_v218.1.json"
    C.atomic_json(out, report)

    print("=" * 120)
    print("ATTEMPT5 XAI FOLD-2 HISTORICAL FIDELITY PROBE: COMPLETE")
    print("Classification                    :", classification)
    print("Original runner max|Δp|           :", f"{float(d_orig.max()):.12g}")
    print("XAI reconstruction max|Δp|        :", f"{float(d_xai.max()):.12g}")
    print("Original vs XAI today max|Δp|     :", f"{float(d_ox.max()):.12g}")
    print("Frozen <=0.005 original / XAI     :", original_pass, "/", xai_pass)
    print("D1 mismatch original / XAI        :", orig_d1_mismatch, "/", xai_d1_mismatch)
    print("Original vs XAI D1 mismatch       :", ox_d1_mismatch)
    print("Scientific XAI values read        : FALSE")
    print("Protected benchmark accessed      : FALSE")
    print("Next rule                         :", next_rule)
    print(out)
    print("payload_sha256:", report["payload_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
