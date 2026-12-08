#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import signal
import sys
import time
import importlib.util
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import attempt5_xai_common_v1_1_10 as C

VERSION = "219.1"  # checkpoint identity retained for exact reuse
SUMMARY_REV = "219.1.1"  # hotfix only for mutable partial-summary handling
SEEDS = [101, 202, 303, 404, 505]
FOLDS = [1, 2, 3, 4, 5]
STOP_REQUESTED = False


def _sig_handler(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\n[SAFE STOP REQUESTED] Current historical-fit fold will finish and commit, then census will exit. Rerun the SAME command to resume.", flush=True)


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


def cleanup():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def checkpoint_path(outdir: Path, seed: int, fold: int) -> Path:
    return outdir / f"seed{seed}_fold{fold}.json"


def verified_checkpoint(path: Path, seed: int, fold: int, runner_sha: str):
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text())
    except Exception as e:
        raise C.XAIError(f"Unreadable census checkpoint {path}: {e}")
    stored = obj.get("payload_sha256")
    tmp = dict(obj)
    tmp.pop("payload_sha256", None)
    if stored != C.canonical_hash(tmp):
        raise C.XAIError(f"Census checkpoint self-hash mismatch: {path}")
    if obj.get("version") != VERSION or int(obj.get("seed", -1)) != seed or int(obj.get("fold", -1)) != fold:
        raise C.XAIError(f"Census checkpoint identity mismatch: {path}")
    if obj.get("runner32_sha256") != runner_sha:
        raise C.XAIError(f"Census checkpoint runner hash mismatch: {path}")
    return obj


def percentile(x, q):
    return float(np.percentile(np.asarray(x, float), q))


def write_summary(outdir: Path, rows: list[dict], parent_tol: float):
    rows = sorted(rows, key=lambda r: (int(r["seed"]), int(r["fold"])))
    csv_path = outdir / f"ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v{SUMMARY_REV}.csv"
    fields = [
        "seed", "fold", "n_val", "max_abs_delta", "mean_abs_delta", "median_abs_delta",
        "p95_abs_delta", "p99_abs_delta", "parent_ceiling", "parent_ceiling_pass",
        "d1_hard_mismatch_count", "d1_hard_mismatch_rate", "runtime_seconds", "peak_cuda_mb",
    ]
    tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    os.replace(tmp, csv_path)

    complete = len(rows) == 25
    max_vals = np.asarray([r["max_abs_delta"] for r in rows], float) if rows else np.asarray([], float)
    mismatch_total = int(sum(int(r["d1_hard_mismatch_count"]) for r in rows))
    n_total = int(sum(int(r["n_val"]) for r in rows))
    passes = int(sum(bool(r["parent_ceiling_pass"]) for r in rows))
    worst = max(rows, key=lambda r: float(r["max_abs_delta"])) if rows else None

    if not complete:
        classification = "INCOMPLETE_RESUMABLE_CENSUS"
        next_rule = "Resume the exact same command until all 25 technical fidelity folds are committed."
    elif mismatch_total != 0:
        classification = "D1_DECISION_FIDELITY_FAILURE"
        next_rule = "Do not resume intervention XAI. Historical reconstruction changes frozen D1 decisions on at least one fold."
    elif passes == 25:
        classification = "ALL25_WITHIN_FROZEN_0P005_AND_D1_EXACT"
        next_rule = "Historical reconstruction satisfies the frozen probability ceiling and exact D1 decisions on all 25 folds."
    else:
        classification = "ORIGINAL_RUNNER_RUNTIME_PROBABILITY_DRIFT_WITH_D1_EXACT"
        next_rule = (
            "Exact original runner exceeds the historical 0.005 probability ceiling on one or more folds, while all D1 decisions remain exact. "
            "Do not change the ceiling ad hoc. Use this complete original-runner census for one final technical fidelity decision before resuming XAI."
        )

    summary = {
        "version": VERSION,
        "status": "COMPLETE" if complete else "PARTIAL",
        "classification": classification,
        "next_rule": next_rule,
        "folds_committed": len(rows),
        "folds_planned": 25,
        "parent_probability_ceiling": float(parent_tol),
        "folds_passing_parent_ceiling": passes,
        "folds_exceeding_parent_ceiling": len(rows) - passes,
        "d1_hard_mismatch_total": mismatch_total,
        "d1_hard_mismatch_rate_over_all_validation_predictions": float(mismatch_total / n_total) if n_total else None,
        "max_of_fold_max_abs_delta": float(max_vals.max()) if len(max_vals) else None,
        "median_of_fold_max_abs_delta": float(np.median(max_vals)) if len(max_vals) else None,
        "p95_of_fold_max_abs_delta": percentile(max_vals, 95) if len(max_vals) else None,
        "worst_fold": {"seed": int(worst["seed"]), "fold": int(worst["fold"]), "max_abs_delta": float(worst["max_abs_delta"])} if worst else None,
        "scientific_xai_values_read": False,
        "scientific_xai_outputs_written": False,
        "protected_benchmark_accessed": False,
        "predictor_changed": False,
        "threshold_changed": False,
        "calibration_changed": False,
        "csv_path": str(csv_path),
    }
    summary["summary_revision"] = SUMMARY_REV
    summary["payload_sha256"] = C.canonical_hash(summary)

    # Partial progress is intentionally mutable and atomically replaced after each committed fold.
    # The final 25-fold summary remains immutable/fail-closed via C.atomic_json.
    if complete:
        json_path = outdir / f"ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v{SUMMARY_REV}.json"
        C.atomic_json(json_path, summary)
    else:
        json_path = outdir / f"ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v{SUMMARY_REV}_PARTIAL.json"
        tmp_json = json_path.with_suffix(json_path.suffix + ".tmp")
        tmp_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_json, json_path)
    return summary, csv_path, json_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home()/"BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    # Bind to the exact current pre-protected lineage.
    C.load_literature_protocol_lock(root)
    C.load_streamline_amendment(root)
    C.assert_primary_before_protected(root)
    C.load_verified_preflight(root)
    C.verify_historical_reproduction_diagnostics(root)

    probe_path = root / "audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FOLD2_HISTORICAL_FIDELITY_PROBE_v218.1.json"
    if not probe_path.exists():
        raise C.XAIError("Required fold2 fidelity probe v218.1 is absent")
    probe = json.loads(probe_path.read_text())
    stored_probe_hash = probe.get("payload_sha256")
    probe_tmp = dict(probe); probe_tmp.pop("payload_sha256", None)
    if stored_probe_hash != C.canonical_hash(probe_tmp):
        raise C.XAIError("Fold2 fidelity probe v218.1 self-hash mismatch")
    if probe.get("classification") != "ORIGINAL_RUNNER_SAME_FOLD2_OFFSET_TODAY":
        raise C.XAIError("Fold2 fidelity probe classification is not the required original-runner offset state")

    runner_path = root / C.HIST_RUNNER32_REL
    runner_sha = C.sha256_file(runner_path)
    if runner_sha != C.EXPECTED_RUNNER32_SHA:
        raise C.XAIError("Original Stage4B3D runner32 hash drift")

    R = safe_import(runner_path, "stage4b3d_original_for_219")
    lock = R.load_execution_lock(root, runner_path)
    manifest, y, fused, names = R.load_data(root, lock)
    bio, bundle, env, ckpt = C.load_bio_historical(root)
    if len(y) != len(bundle.y):
        raise C.XAIError("Original runner and historical bundle label length mismatch")

    outdir = root / "audits/attempt5_xai_faithfulness_v1_1/historical_fidelity_census_v219"
    outdir.mkdir(parents=True, exist_ok=True)
    parent_tol = float(C.HIST_FIDELITY_LOCK_TOL)

    print("=" * 120)
    print(f"ATTEMPT5 XAI ALL-25 HISTORICAL FIDELITY CENSUS {VERSION}")
    print("Purpose                         : one bounded technical census of exact original-runner fidelity across 25 folds")
    print("Scientific XAI values           : NOT READ / NOT GENERATED")
    print("Protected benchmark             : NOT ACCESSED")
    print("Predictor/threshold/calibration : UNCHANGED")
    print("Historical runner               : exact hash-locked Stage4B3D only")
    print("Ctrl+C                          : finish current fold -> atomic commit -> safe exit")
    print("Resume                          : rerun this exact command; verified folds are reused")
    print("=" * 120, flush=True)

    all_rows = []
    completed = 0
    for seed in SEEDS:
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(outer.split(np.zeros(len(y)), y))
        for fold in FOLDS:
            cp = checkpoint_path(outdir, seed, fold)
            existing = verified_checkpoint(cp, seed, fold, runner_sha)
            if existing is not None:
                completed += 1
                all_rows.append(existing["metrics"])
                print(f"REUSE [{completed:02d}/25] seed={seed} fold={fold} | max|Δp|={existing['metrics']['max_abs_delta']:.12g} | D1 mismatch={existing['metrics']['d1_hard_mismatch_count']}", flush=True)
                if STOP_REQUESTED:
                    summary, csv_path, json_path = write_summary(outdir, all_rows, parent_tol)
                    print("SAFE STOP COMPLETE. No committed census fold was lost.")
                    print("Resume: rerun the EXACT SAME census command.")
                    return 130
                continue

            tr, va = splits[fold - 1]
            tr = np.asarray(tr, int); va = np.asarray(va, int)
            view = R.build_outer_view(tr, va, seed, fold, fused, y, names)
            xtr = np.asarray(view["train"], np.float32)
            xva = np.asarray(view["val"], np.float32)
            model_seed = R.stable_seed(seed, fold, 9101)

            print(f"RUN   [{completed+1:02d}/25] seed={seed} fold={fold} | train={len(tr)} val={len(va)}", flush=True)
            t0 = time.time()
            p_orig, peak_mb = R.fit_predict(lock, xtr, y[tr], xva, model_seed)
            elapsed = time.time() - t0
            p_orig = np.asarray(p_orig, float)
            cleanup()

            ref = C.authoritative_t4_prob(bundle, seed, fold, va, require_full_fold=True)
            threshold, threshold_hex, _ = C.exact_d1_threshold(bundle, root, seed, fold, tr)
            d = np.abs(p_orig - ref)
            hard_ref = (ref >= threshold)
            hard_orig = (p_orig >= threshold)
            mismatch = int(np.sum(hard_orig != hard_ref))
            metrics = {
                "seed": int(seed), "fold": int(fold), "n_val": int(len(va)),
                "max_abs_delta": float(d.max()), "mean_abs_delta": float(d.mean()),
                "median_abs_delta": float(np.median(d)), "p95_abs_delta": percentile(d,95), "p99_abs_delta": percentile(d,99),
                "parent_ceiling": float(parent_tol), "parent_ceiling_pass": bool(float(d.max()) <= parent_tol),
                "d1_hard_mismatch_count": mismatch, "d1_hard_mismatch_rate": float(mismatch / len(va)),
                "runtime_seconds": float(elapsed), "peak_cuda_mb": float(peak_mb),
            }
            obj = {
                "version": VERSION, "status": "FOLD_COMPLETE", "seed": int(seed), "fold": int(fold),
                "runner32_sha256": runner_sha, "model_seed": int(model_seed), "threshold_hex": threshold_hex,
                "metrics": metrics,
                "scientific_xai_values_read": False, "scientific_xai_outputs_written": False,
                "protected_benchmark_accessed": False, "predictor_changed": False, "threshold_changed": False, "calibration_changed": False,
                "runtime": {"python": platform.python_version(), "historical_environment": env},
            }
            obj["payload_sha256"] = C.canonical_hash(obj)
            C.atomic_json(cp, obj)
            completed += 1
            all_rows.append(metrics)
            print(f"PASS  [{completed:02d}/25] seed={seed} fold={fold} | max|Δp|={metrics['max_abs_delta']:.12g} | <=0.005={metrics['parent_ceiling_pass']} | D1 mismatch={mismatch} | {elapsed/60:.1f} min", flush=True)

            summary, csv_path, json_path = write_summary(outdir, all_rows, parent_tol)
            if STOP_REQUESTED:
                print("=" * 120)
                print("SAFE STOP COMPLETE. Current fold committed and summary updated.")
                print("Resume: rerun the EXACT SAME census command.")
                print(json_path)
                return 130

    summary, csv_path, json_path = write_summary(outdir, all_rows, parent_tol)
    print("=" * 120)
    print("ATTEMPT5 XAI ALL-25 HISTORICAL FIDELITY CENSUS: COMPLETE")
    print("Classification                    :", summary["classification"])
    print("Folds <=0.005                     :", f"{summary['folds_passing_parent_ceiling']}/25")
    print("Folds >0.005                      :", f"{summary['folds_exceeding_parent_ceiling']}/25")
    print("D1 hard mismatches total          :", summary["d1_hard_mismatch_total"])
    print("Worst fold                        :", summary["worst_fold"])
    print("Max of fold max|Δp|               :", summary["max_of_fold_max_abs_delta"])
    print("Scientific XAI values read        : FALSE")
    print("Protected benchmark accessed      : FALSE")
    print("Next rule                         :", summary["next_rule"])
    print(csv_path)
    print(json_path)
    print("payload_sha256:", summary["payload_sha256"])
    print("=" * 120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
