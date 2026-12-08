#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import attempt5_xai_common_v1_1_6_1 as C
import attempt5_xai_methods_v1_1_6_1 as M

STOP = False


def _signal(signum, frame):
    global STOP
    STOP = True
    print("\n[SAFE PAUSE REQUESTED] Current outer-fold XAI will finish and save atomically, then stop.", flush=True)


def _cohorts(root: Path):
    primary = pd.read_csv(C.require(root / C.PRIMARY_COHORT_REL))
    donor = pd.read_csv(C.require(root / C.DONOR_COHORT_REL))
    shap = pd.read_csv(C.require(root / C.SHAPLEY_COHORT_REL))
    return (
        set(primary.row_index.astype(int)),
        set(donor.row_index.astype(int)),
        set(shap.row_index.astype(int)),
    )


def _fold_rows(va, primary_set):
    rows = np.asarray(sorted(set(map(int, va)) & primary_set), dtype=int)
    if len(rows) == 0:
        raise C.XAIError("Outer fold contains no frozen primary-XAI rows")
    return rows


def _fold_fingerprint(amend, preflight, canary, seed, fold, tr, va, rows):
    return C.canonical_hash({
        "amendment_payload_sha256": amend["amendment_payload_sha256"],
        "preflight_payload_sha256": preflight["preflight_payload_sha256"],
        "canary_payload_sha256": canary["canary_payload_sha256"],
        "seed": int(seed), "fold": int(fold),
        "outer_train_hash": C.historical_index_hash(tr),
        "outer_val_hash": C.historical_index_hash(va),
        "xai_rows_sha256": C.historical_index_hash(rows),
    })


def _reuse_fold(root, seed, fold, expected_fp):
    out = C.primary_fold_output_paths(root, seed, fold)
    if not out["audit"].exists():
        # A partial output set is never silently reused.
        partial = [p for p in out.values() if p.exists()]
        if partial:
            raise C.XAIError("Partial primary-XAI fold output exists without PASS audit:\n" + "\n".join(map(str, partial)))
        return None
    aud = C.read_json(out["audit"])
    C.verify_self_hash(aud, "fold_audit_payload_sha256")
    if aud.get("status") != "PASS" or aud.get("fingerprint") != expected_fp:
        raise C.XAIError(f"Incompatible completed primary-XAI fold audit: {out['audit']}")
    for rel, wanted in aud.get("artifacts", {}).items():
        if C.sha256_file(C.require(root / rel, rel)) != wanted:
            raise C.XAIError(f"Completed primary-XAI fold artifact drift: {rel}")
    return aud


def _context_positions(rows, bundle, max_n=8):
    pos = [int(r) for r in rows if int(bundle.y[int(r)]) == 1]
    neg = [int(r) for r in rows if int(bundle.y[int(r)]) == 0]
    chosen = []
    if pos: chosen.append(pos[0])
    if neg: chosen.append(neg[0])
    for r in rows:
        r = int(r)
        if r not in chosen:
            chosen.append(r)
        if len(chosen) >= max_n:
            break
    return chosen


def run_fold(root, bio, bundle, ckpt, amend, preflight, canary, primary_set, donor_set, shap_set, seed, fold, tr, va):
    rows = _fold_rows(va, primary_set)
    fp = _fold_fingerprint(amend, preflight, canary, seed, fold, tr, va, rows)
    old = _reuse_fold(root, seed, fold, fp)
    if old is not None:
        print(f"REUSE seed={seed} fold={fold}: validated PASS ({old['xai_rows']} XAI rows)", flush=True)
        return old, True

    start = time.time()
    print("\n" + "=" * 120)
    print(f"PRIMARY XAI seed={seed} fold={fold}/5 | train={len(tr)} val={len(va)} xai_rows={len(rows)}", flush=True)
    print("=" * 120)

    full_view, model, p_full, ref_full, threshold, threshold_hex, fitmeta = C.fit_historical_fold_model(
        bio, bundle, ckpt, root, seed, fold, tr, va
    )
    if fitmeta["max_abs_probability_delta"] > C.HIST_PRIMARY_REQUIRED_TOL:
        raise C.XAIError("Historical reproduction contract unexpectedly not satisfied")

    va_pos = {int(r): i for i, r in enumerate(map(int, va))}
    loc = np.asarray([va_pos[int(r)] for r in rows], dtype=int)
    probe_rows = _context_positions(rows, bundle)
    probe_loc = [va_pos[r] for r in probe_rows]
    context = C.query_context_invariance_gate(model, full_view.val, p_full, full_view.selected, probe_loc)

    # Compact primary-XAI view is permitted only after this fold-specific context gate.
    compact_baseline = C.predict_intact(model, full_view.val[loc])
    baseline_delta = float(np.max(np.abs(compact_baseline - p_full[loc])))
    if baseline_delta > C.QUERY_CONTEXT_TOL:
        raise C.XAIError(f"Fold compact baseline context drift {baseline_delta:.6g} > {C.QUERY_CONTEXT_TOL}")

    view = bio.View(full_view.train, full_view.val[loc], full_view.selected, full_view.names, full_view.kept)
    base = p_full[loc]

    attrib = M.centered_attributions(bundle, model, view, base, threshold, threshold_hex, rows, seed, fold)
    superdf = M.exact_supergroups(bundle, model, view, base, threshold, threshold_hex, rows, seed, fold)
    faith = M.centered_faithfulness(model, view, base, threshold, rows, attrib, seed, fold)
    donor = M.donor_single_group(model, view, base, threshold, rows, donor_set, seed, fold, tr)
    donor_faith = M.donor_faithfulness(model, view, base, threshold, rows, donor_set, attrib, seed, fold, tr)
    shap = M.permutation_shapley(bundle, model, view, base, threshold, rows, shap_set, seed, fold)

    nd = len(set(map(int, rows)) & donor_set)
    ns = len(set(map(int, rows)) & shap_set)
    expected = {
        "family": len(rows) * 12,
        "supergroup": len(rows) * 2,
        "faithfulness": len(rows) * (3 + C.RANDOM_REPS) * 13,
        "donor_single": nd * C.DONOR_REPS * 12,
        "donor_faithfulness": nd * C.DONOR_REPS * 3 * 13,
        "shapley": ns * 12,
    }
    observed = {
        "family": len(attrib), "supergroup": len(superdf), "faithfulness": len(faith),
        "donor_single": len(donor), "donor_faithfulness": len(donor_faith), "shapley": len(shap),
    }
    if expected != observed:
        raise C.XAIError(f"Primary-XAI fold cardinality drift expected={expected} observed={observed}")

    out = C.primary_fold_output_paths(root, seed, fold)
    C.atomic_csv(out["attrib"], attrib)
    C.atomic_csv(out["super"], superdf)
    C.atomic_csv(out["faith"], faith)
    C.atomic_csv(out["donor"], donor)
    C.atomic_csv(out["donor_faith"], donor_faith)
    C.atomic_csv(out["shap"], shap)
    arts = {str(p.relative_to(root)): C.sha256_file(p) for k, p in out.items() if k != "audit"}

    aud = {
        "stage": C.P.STAGE, "version": C.VERSION, "status": "PASS",
        "fingerprint": fp,
        "protocol_lock_payload_sha256": C.EXPECTED_PARENT_PROTOCOL_PAYLOAD,
        "amendment_payload_sha256": amend["amendment_payload_sha256"],
        "preflight_payload_sha256": preflight["preflight_payload_sha256"],
        "canary_payload_sha256": canary["canary_payload_sha256"],
        "seed": int(seed), "outer_fold": int(fold), "xai_rows": int(len(rows)),
        "xai_row_indices_sha256": C.historical_index_hash(rows),
        "historical_model_fidelity": fitmeta,
        "fold_query_context_invariance": context,
        "compact_baseline_max_abs_delta": baseline_delta,
        "threshold_full_precision": float(threshold), "threshold_hex": str(threshold_hex),
        "method_cardinality_expected": expected, "method_cardinality_observed": observed,
        "artifacts": arts,
        "scientific_xai_definitions_changed": False,
        "predictive_model_changed": False, "threshold_changed": False, "calibration_changed": False,
        "protected_benchmark_accessed": False,
        "reconstruction_role": "recreate frozen historical held-out T4 solely for prespecified perturbation XAI",
        "elapsed_seconds": float(time.time() - start),
    }
    aud["fold_audit_payload_sha256"] = C.canonical_hash(aud)
    C.atomic_json(out["audit"], aud)

    try:
        del model
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return aud, False


def self_test():
    M.self_test()
    assert C.HIST_PRIMARY_REQUIRED_TOL <= C.HIST_FIDELITY_LOCK_TOL
    print("ATTEMPT5 XAI v1.1.6.1 PRIMARY CROSSFITTED RUNNER SELF-TEST: PASS")
    print("Per-fold historical reproduction  : <= 0.005 + exact D1 decisions")
    print("Per-fold query-context gate       : required")
    print("Protected route                   : absent")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=C.ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(); return 0

    root = args.root.expanduser().resolve()
    amend = C.verify_consolidated_amendment(root)
    preflight = C.load_verified_preflight(root)
    canary = C.load_verified_canary(root)
    bio, bundle, env, ckpt = C.load_bio_historical(root)
    primary_set, donor_set, shap_set = _cohorts(root)
    signal.signal(signal.SIGINT, _signal); signal.signal(signal.SIGTERM, _signal)

    tasks = []
    for seed in C.SEEDS:
        outer = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(outer.split(np.zeros(len(bundle.y)), bundle.y), 1):
            tasks.append((seed, fold, np.asarray(tr, int), np.asarray(va, int)))

    start = time.time(); new = 0; reused = 0
    for i, (seed, fold, tr, va) in enumerate(tasks, 1):
        aud, was_reused = run_fold(root, bio, bundle, ckpt, amend, preflight, canary, primary_set, donor_set, shap_set, seed, fold, tr, va)
        reused += int(was_reused); new += int(not was_reused)
        elapsed = time.time() - start
        print(f"PASS [{i:02d}/25] seed={seed} fold={fold} | new={new} reuse={reused} | elapsed={elapsed/60:.1f} min", flush=True)
        if STOP:
            print("SAFE PAUSE COMPLETE. Rerun the exact same command to resume from validated fold outputs.")
            return 130

    print("=" * 120)
    print("ATTEMPT5 XAI v1.1.6.1 PRIMARY CROSSFITTED EXECUTION: PASS")
    print("Outer-fold models              : 25/25")
    print("Unique primary peptides        : 682")
    print("Held-out explanation instances : 3,410")
    print("Historical <=0.005 + exact D1  : required in every fold")
    print("Fold query-context validity    : required in every fold")
    print("Protected benchmark accessed   : FALSE")
    print("Next: python code/201_attempt5_xai_primary_analyze_q1_v1_1_6_1.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
