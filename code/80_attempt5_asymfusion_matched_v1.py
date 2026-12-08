#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from attempt5_asymfusion_common_v1 import *

STOP_REQUESTED = False


def request_stop(signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(
        f"\n[SAFE STOP REQUESTED] signal={signum}. Current tiny fold calculation will finish, "
        "its atomic result will be written, then execution will stop.",
        flush=True,
    )


def load_lock(root: Path) -> dict:
    p = require_file(root, LOCK_REL, "fusion scientific lock")
    d = verify_canonical_lock(p)
    if d.get("status") != "LOCKED_BEFORE_FUSION_RESULTS":
        raise FusionError("Unexpected fusion lock status")
    if d.get("runtime_versions_at_lock") != current_core_versions():
        raise FusionError("Core runtime package versions differ from the scientific lock")
    for rel, wanted in d.get("code_sha256", {}).items():
        p2 = root / rel
        if not p2.is_file() or sha256_file(p2) != wanted:
            raise FusionError(f"Fusion code drift after lock: {p2}")
    return d


def load_preflight(root: Path, lock: dict) -> dict:
    p = require_file(root, AUDIT_REL / "ATTEMPT5_ASYMFUSION_PREFLIGHT_AUDIT.json", "fusion preflight audit")
    d = read_json(p)
    if d.get("status") != "PASS" or d.get("folds_verified") != 15:
        raise FusionError("Fusion preflight is not PASS")
    if d.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise FusionError("Fusion preflight lock mismatch")
    if d.get("protected_benchmark_accessed") is not False:
        raise FusionError("Fusion preflight provenance guard failed")
    return d


def fold_paths(root: Path, seed: int, fold: int) -> Tuple[Path, Path]:
    d = root / RESULT_REL / "folds" / f"seed_{seed:04d}" / f"fold_{fold:02d}"
    return d / "FOLD_FINAL.npz", d / "FOLD_FINAL.json"


def fold_fingerprint(lock: dict, seed: int, fold: int, tr: np.ndarray, va: np.ndarray) -> str:
    return canonical_hash({
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "seed": seed,
        "outer_fold": fold,
        "outer_train_index_sha256": index_hash(tr),
        "outer_val_index_sha256": index_hash(va),
        "F1_SPEC": F1_SPEC,
        "F2_SPEC": F2_SPEC,
        "PROMOTION_GATE": PROMOTION_GATE,
    })


def load_fold_if_valid(root: Path, lock: dict, seed: int, fold: int, tr: np.ndarray, va: np.ndarray, y: np.ndarray):
    npz, js = fold_paths(root, seed, fold)
    if not npz.exists() and not js.exists():
        return None
    if not npz.is_file() or not js.is_file():
        raise FusionError(f"Incomplete fold result pair seed={seed} fold={fold}")
    meta = read_json(js)
    fp = fold_fingerprint(lock, seed, fold, tr, va)
    if meta.get("status") != "PASS" or meta.get("fingerprint") != fp:
        raise FusionError(f"Stale/incompatible fold result seed={seed} fold={fold}")
    if meta.get("npz_sha256") != sha256_file(npz):
        raise FusionError(f"Fold NPZ hash mismatch seed={seed} fold={fold}")
    with np.load(npz, allow_pickle=False) as z:
        rid = np.asarray(z["row_index"], dtype=np.int64)
        yy = np.asarray(z["label"], dtype=np.int8)
        p0 = np.asarray(z["F0_probability"], dtype=float)
        p1 = np.asarray(z["F1_probability"], dtype=float)
        p2 = np.asarray(z["F2_probability"], dtype=float)
    if not np.array_equal(rid, va) or not np.array_equal(yy, y[va]):
        raise FusionError(f"Fold row/label mismatch seed={seed} fold={fold}")
    for p in (p0, p1, p2):
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise FusionError(f"Invalid cached fold probability seed={seed} fold={fold}")
    return meta


def load_all_inputs(root: Path):
    manifest = load_manifest(root)
    y = manifest.label.to_numpy(np.int8)
    splits = make_outer_splits(y)
    t4 = pd.read_csv(root / T4_OOF_REL)
    t4 = t4[t4.seed.astype(int).isin(SEEDS)].copy()
    e2 = pd.read_csv(root / E2_OUTER_REL)
    e2 = e2[(e2.backbone.astype(str) == "E2_150") & e2.seed.astype(int).isin(SEEDS)].copy()
    d1 = pd.read_csv(root / D1_PAIRED_REL)
    recon = pd.read_csv(root / RECON_TABLE_REL)
    return manifest, y, splits, t4, e2, d1, recon


def aligned_outer_prob(df: pd.DataFrame, seed_col: str, fold_col: str, seed: int, fold: int, va: np.ndarray, prob_col: str) -> np.ndarray:
    g = df[
        (df[seed_col].astype(int) == seed)
        & (df[fold_col].astype(int) == fold)
    ]
    if len(g) != len(va) or set(g.row_index.astype(int)) != set(map(int, va)):
        raise FusionError(f"Outer alignment failure seed={seed} fold={fold} {prob_col}")
    by = g.set_index(g.row_index.astype(int))
    p = np.asarray([float(by.loc[int(i), prob_col]) for i in va], dtype=float)
    if not np.isfinite(p).all():
        raise FusionError("Non-finite outer probabilities")
    return p


def run_fold(
    root: Path,
    lock: dict,
    seed: int,
    fold: int,
    tr: np.ndarray,
    va: np.ndarray,
    y: np.ndarray,
    t4_df: pd.DataFrame,
    e2_df: pd.DataFrame,
    d1_df: pd.DataFrame,
    recon_table: pd.DataFrame,
) -> dict:
    cached = load_fold_if_valid(root, lock, seed, fold, tr, va, y)
    if cached is not None:
        print(f"REUSE seed={seed} fold={fold} | F2 gamma={float(cached['fusion_parameters']['gamma']):.4f}", flush=True)
        return cached

    # T4 inner OOF, already hash-bound by the scientific lock.
    state = t4_state_path(root, seed, fold)
    bound = lock["t4_state_sha256"][f"seed_{seed:04d}_fold_{fold:02d}"]
    verify_hash(state, bound["sha256"], "T4 state")
    with np.load(state, allow_pickle=False) as z:
        t4_inner = np.asarray(z["inner_oof"], dtype=float)
        done = np.asarray(z["inner_done"], dtype=np.int8)
    if t4_inner.shape != (len(tr),) or done.shape != (3,) or not np.all(done == 1):
        raise FusionError("T4 inner state invalid")

    # E2 reconstructed inner OOF.
    e2_npz, e2_js = recon_final_paths(root, seed, fold)
    e2_bound = lock["e2_reconstruction_final_sha256"][f"seed_{seed:04d}_fold_{fold:02d}"]
    verify_hash(e2_npz, e2_bound["npz_sha256"], "E2 reconstructed inner")
    with np.load(e2_npz, allow_pickle=False) as z:
        rid = np.asarray(z["row_index"], dtype=np.int64)
        yy = np.asarray(z["y"], dtype=np.int8)
        e2_inner = np.asarray(z["probability"], dtype=float)
    if not np.array_equal(rid, tr) or not np.array_equal(yy, y[tr]):
        raise FusionError("E2 inner row/label mismatch")

    # Frozen fold thresholds.
    d1_g = d1_df[
        (d1_df.seed.astype(int) == seed)
        & (d1_df.outer_fold.astype(int) == fold)
    ]
    if len(d1_g) != 1:
        raise FusionError("Missing D1 fold row")
    t4_threshold = float(d1_g.iloc[0]["D1_threshold"])
    rederived_t4, _ = target_choose_threshold(y[tr], t4_inner, TARGET_PRIOR)
    if not math.isclose(rederived_t4, t4_threshold, rel_tol=0.0, abs_tol=1e-12):
        raise FusionError("D1 threshold failed exact rederivation")

    e2_threshold = stage5a_native_threshold_from_row(recon_table, seed, fold)

    # Pair training-side expert OOF and fit the one allowed F2 parameter.
    params = fit_fusion_parameters(
        y[tr], t4_inner, e2_inner, t4_threshold, e2_threshold
    )
    f1_inner = params.pop("f1_inner_prob")
    f2_inner = params.pop("f2_inner_prob")
    f1_threshold, f1_thr_meta = target_choose_threshold(y[tr], f1_inner, TARGET_PRIOR)
    f2_threshold, f2_thr_meta = target_choose_threshold(y[tr], f2_inner, TARGET_PRIOR)

    # Untouched outer probabilities.
    t4_outer = aligned_outer_prob(t4_df, "seed", "outer_fold", seed, fold, va, "probability")
    e2_outer = aligned_outer_prob(e2_df, "seed", "fold", seed, fold, va, "prob")

    # Verify E2 outer fold carries the same immutable native threshold.
    eg = e2_df[
        (e2_df.seed.astype(int) == seed)
        & (e2_df.fold.astype(int) == fold)
    ]
    vals = np.unique(eg.threshold.to_numpy(float))
    if len(vals) != 1 or not math.isclose(float(vals[0]), e2_threshold, rel_tol=0.0, abs_tol=1e-12):
        raise FusionError("E2 outer native threshold mismatch")

    f1_outer, f2_outer = apply_fusions(t4_outer, e2_outer, params)

    metrics = {
        "F0_T4_D1": metric_record(y[va], t4_outer, t4_threshold),
        "F1_EQUAL_MARGIN": metric_record(y[va], f1_outer, f1_threshold),
        "F2_ASYM_NEGCONF": metric_record(y[va], f2_outer, f2_threshold),
    }

    fp = fold_fingerprint(lock, seed, fold, tr, va)
    npz, js = fold_paths(root, seed, fold)
    atomic_npz(
        npz,
        row_index=np.asarray(va, dtype=np.int64),
        label=np.asarray(y[va], dtype=np.int8),
        F0_probability=np.asarray(t4_outer, dtype=np.float64),
        F1_probability=np.asarray(f1_outer, dtype=np.float64),
        F2_probability=np.asarray(f2_outer, dtype=np.float64),
    )
    meta = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "fingerprint": fp,
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "seed": seed,
        "outer_fold": fold,
        "outer_train_rows": int(len(tr)),
        "outer_val_rows": int(len(va)),
        "fusion_parameters": params,
        "thresholds": {
            "F0_T4_D1": t4_threshold,
            "F1_EQUAL_MARGIN": float(f1_threshold),
            "F2_ASYM_NEGCONF": float(f2_threshold),
        },
        "inner_threshold_diagnostics": {
            "F1": f1_thr_meta,
            "F2": f2_thr_meta,
        },
        "outer_metrics": metrics,
        "npz_sha256": sha256_file(npz),
        "protected_benchmark_accessed": False,
        "new_base_model_training_performed": False,
        "F1_promotable": False,
        "F2_promotable": True,
    }
    atomic_json(js, meta)
    return meta


def aggregate(root: Path, lock: dict, manifest: pd.DataFrame, y: np.ndarray) -> dict:
    fold_rows = []
    oof_rows = []
    param_rows = []

    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            tr, va = make_outer_splits(y)[(seed, fold)]
            npz, js = fold_paths(root, seed, fold)
            meta = load_fold_if_valid(root, lock, seed, fold, tr, va, y)
            if meta is None:
                raise FusionError(f"Missing finalized fold seed={seed} fold={fold}")
            with np.load(npz, allow_pickle=False) as z:
                rid = np.asarray(z["row_index"], dtype=np.int64)
                yy = np.asarray(z["label"], dtype=np.int8)
                probs = {
                    "F0_T4_D1": np.asarray(z["F0_probability"], dtype=float),
                    "F1_EQUAL_MARGIN": np.asarray(z["F1_probability"], dtype=float),
                    "F2_ASYM_NEGCONF": np.asarray(z["F2_probability"], dtype=float),
                }

            for branch in BRANCHES:
                m = meta["outer_metrics"][branch]
                row = {"seed": seed, "outer_fold": fold, "branch": branch}
                row.update(m)
                fold_rows.append(row)
                th = float(meta["thresholds"][branch])
                pred = (probs[branch] >= th).astype(np.int8)
                for j, gi in enumerate(rid):
                    oof_rows.append({
                        "seed": seed,
                        "outer_fold": fold,
                        "row_index": int(gi),
                        "row_id": str(manifest.iloc[int(gi)].row_id),
                        "label": int(yy[j]),
                        "branch": branch,
                        "probability": float(probs[branch][j]),
                        "threshold": th,
                        "pred_label": int(pred[j]),
                    })

            p = meta["fusion_parameters"]
            param_rows.append({
                "seed": seed,
                "outer_fold": fold,
                "t4_threshold": float(p["t4_threshold"]),
                "e2_threshold": float(p["e2_threshold"]),
                "scale_t4_margin": float(p["scale_t4_margin"]),
                "scale_e2_margin": float(p["scale_e2_margin"]),
                "gamma": float(p["gamma"]),
                "balanced_logloss": float(p["balanced_logloss"]),
                "optimizer_success": bool(p["optimizer_success"]),
                "optimizer_message": str(p["optimizer_message"]),
                "F1_threshold": float(meta["thresholds"]["F1_EQUAL_MARGIN"]),
                "F2_threshold": float(meta["thresholds"]["F2_ASYM_NEGCONF"]),
            })

    fold_df = pd.DataFrame(fold_rows).sort_values(["branch", "seed", "outer_fold"]).reset_index(drop=True)
    oof_df = pd.DataFrame(oof_rows).sort_values(["branch", "seed", "row_index"]).reset_index(drop=True)
    param_df = pd.DataFrame(param_rows).sort_values(["seed", "outer_fold"]).reset_index(drop=True)

    for branch in BRANCHES:
        g = oof_df[oof_df.branch == branch]
        if len(g) != EXPECTED_ROWS * len(SEEDS) or g.duplicated(["seed", "row_index"]).any():
            raise FusionError(f"OOF coverage failure {branch}")
        for seed in SEEDS:
            s = g[g.seed == seed]
            if len(s) != EXPECTED_ROWS or not np.array_equal(np.sort(s.row_index.to_numpy(int)), np.arange(EXPECTED_ROWS)):
                raise FusionError(f"OOF row universe failure {branch} seed={seed}")

    summaries = pd.DataFrame([summarize_branch(fold_df, b) for b in BRANCHES])
    decision = promotion_decision(fold_df)
    boot = clustered_bootstrap_target_mcc_delta(
        oof_df,
        replicates=int(BOOTSTRAP_SPEC["replicates"]),
        seed=int(BOOTSTRAP_SPEC["random_seed"]),
    )

    # Seed table.
    seed_rows = []
    for seed in SEEDS:
        for branch in BRANCHES:
            g = fold_df[(fold_df.seed == seed) & (fold_df.branch == branch)]
            row = {"seed": seed, "branch": branch, "folds": len(g)}
            for m in ["target_mcc", "auroc", "auprc", "target_auprc", "sensitivity", "specificity", "balanced_accuracy"]:
                row[f"{m}_mean"] = float(g[m].mean())
            seed_rows.append(row)
    seed_df = pd.DataFrame(seed_rows)

    out = root / RESULT_REL
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "fold": out / "TABLE_ASYMFUSION_PAIRED_OUTER.csv",
        "oof": out / "ASYMFUSION_OOF_PREDICTIONS.csv",
        "params": out / "TABLE_ASYMFUSION_F2_PARAMETERS.csv",
        "summary": out / "TABLE_ASYMFUSION_BRANCH_SUMMARY.csv",
        "seed": out / "TABLE_ASYMFUSION_BY_SEED.csv",
    }
    atomic_csv(paths["fold"], fold_df)
    atomic_csv(paths["oof"], oof_df)
    atomic_csv(paths["params"], param_df)
    atomic_csv(paths["summary"], summaries)
    atomic_csv(paths["seed"], seed_df)

    audit = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "decision": decision["decision"],
        "promotion_gate_passed": bool(decision["passed"]),
        "promotion": decision,
        "bootstrap_primary_delta": boot,
        "outer_evaluations_per_branch": 15,
        "matched_oof_records_per_branch": EXPECTED_ROWS * len(SEEDS),
        "selected_promotable_branch": PROMOTABLE_BRANCH,
        "F1_promotable": False,
        "protected_benchmark_accessed": False,
        "new_base_model_training_performed": False,
        "fusion_parameter_fitting_performed": True,
        "fusion_threshold_fitting_performed": True,
        "output_sha256": {k: sha256_file(p) for k, p in paths.items()},
        "lock_payload_sha256": lock["lock_payload_sha256"],
    }
    audit_root = root / AUDIT_REL
    audit_root.mkdir(parents=True, exist_ok=True)
    atomic_json(audit_root / "ATTEMPT5_ASYMFUSION_AUDIT_SUMMARY.json", audit)
    return audit


def self_test() -> int:
    self_test_core()
    print("ATTEMPT5 ASYMMETRIC FUSION RUNNER SELF-TEST: PASS")
    print("F1 fixed equal-margin transform : PASS")
    print("F2 bounded gamma fit            : PASS")
    print("F2 one-sided negative role      : PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    root = args.root.expanduser().resolve()
    lock = load_lock(root)
    _ = load_preflight(root, lock)
    manifest, y, splits, t4_df, e2_df, d1_df, recon_table = load_all_inputs(root)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    print("=" * 112)
    print("ATTEMPT-5 T4-ANCHORED ASYMMETRIC SEQUENCE FUSION — MATCHED 3-SEED CHALLENGE")
    print("=" * 112)
    print("F0 : T4 + promoted D1 reference")
    print("F1 : fixed equal-margin sanity baseline (NON-PROMOTABLE)")
    print("F2 : T4 anchor - gamma × E2_150 negative-confirmation evidence")
    print("Gamma fit            : class-balanced log loss, [0,1], inner OOF only")
    print("Fusion threshold     : target-prior MCC, inner OOF only")
    print("Outer evaluations    : 15")
    print("Protected benchmark  : NOT ACCESSED")
    print()

    done = 0
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            tr, va = splits[(seed, fold)]
            meta = run_fold(root, lock, seed, fold, tr, va, y, t4_df, e2_df, d1_df, recon_table)
            done += 1
            m0 = float(meta["outer_metrics"]["F0_T4_D1"]["target_mcc"])
            m2 = float(meta["outer_metrics"]["F2_ASYM_NEGCONF"]["target_mcc"])
            gamma = float(meta["fusion_parameters"]["gamma"])
            print(
                f"[{done:02d}/15] seed={seed} fold={fold} "
                f"F0={m0:.4f} F2={m2:.4f} Δ={m2-m0:+.4f} gamma={gamma:.4f}",
                flush=True,
            )
            if STOP_REQUESTED:
                print("SAFE STOP COMPLETE. Re-run the identical command to reuse finalized folds.", flush=True)
                return 130

    audit = aggregate(root, lock, manifest, y)
    p = audit["promotion"]
    print()
    print("=" * 112)
    print("ATTEMPT5 T4-ANCHORED ASYMMETRIC FUSION: COMPLETE")
    print("=" * 112)
    print(f"Mean F2-F0 target-MCC delta : {p['mean_delta_target_mcc']:+.6f}")
    print(f"Fold wins                  : {p['fold_wins']}/15")
    print(f"Seed wins                  : {p['seed_wins']}/3")
    print(f"Mean AUROC delta            : {p['mean_delta_auroc']:+.6f}")
    print(f"Mean target-AUPRC delta     : {p['mean_delta_target_auprc']:+.6f}")
    print(f"Mean sensitivity delta      : {p['mean_delta_sensitivity']:+.6f}")
    ci = audit["bootstrap_primary_delta"]["ci95"]
    print(f"Cluster-bootstrap ΔMCC CI95 : [{ci[0]:+.6f}, {ci[1]:+.6f}]")
    print("Decision                    :", audit["decision"])
    print("Protected benchmark         : NOT ACCESSED")
    print("F1 promotion                : FORBIDDEN BY LOCK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FusionError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        raise SystemExit(2)
