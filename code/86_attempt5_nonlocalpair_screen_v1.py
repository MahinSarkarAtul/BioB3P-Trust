#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
from pathlib import Path

from attempt5_nonlocalpair_common_v1 import *

STOP_REQUESTED = False
SIGNAL_COUNT = 0


class SafePause(Exception):
    pass


def request_stop(signum, _frame):
    global STOP_REQUESTED, SIGNAL_COUNT
    SIGNAL_COUNT += 1
    if SIGNAL_COUNT == 1:
        STOP_REQUESTED = True
        print(
            f"\n[SAFE STOP REQUESTED] signal={signum}. Current TabPFN fit will finish, "
            "atomic state will be saved, then execution will stop.",
            flush=True,
        )
    else:
        print("\n[EMERGENCY SECOND SIGNAL] Earlier atomic checkpoints remain valid.", flush=True)
        raise KeyboardInterrupt


def pause_check():
    if STOP_REQUESTED:
        raise SafePause


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--outer-folds", default="1,2,3,4,5")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    lock = load_stage_lock(root)
    verify_parent_sources(root)
    base = bio.load_data(root, True)
    stage = load_cache(root, base)
    parent = verify_biofusion_parent(root)
    if parent != lock["parent_biofusion"]:
        raise GateError("BioFusion parent binding drift")
    env = bio.check_env()
    if env != lock["environment"]["runtime"]:
        raise GateError("Runtime differs from NonLocalPair scientific lock")
    ckpt = Path(lock["environment"]["checkpoint_path"]).expanduser().resolve()
    if sha256_file(ckpt) != lock["environment"]["checkpoint_sha256"]:
        raise GateError("TabPFN V2.6 checkpoint hash drift")

    seeds = parse_int_csv(args.seeds)
    folds = parse_int_csv(args.outer_folds)
    if not set(seeds).issubset(SCREEN_SEEDS):
        raise ValueError("Screen runner accepts only seeds 101,202,303")
    if not set(folds).issubset({1, 2, 3, 4, 5}):
        raise ValueError("Invalid outer-fold subset")

    print("=" * 108)
    print("ATTEMPT-5 NONLOCALPAIR FINAL PERFORMANCE GATE — SCREEN")
    print("=" * 108)
    print("G0  : matched BioFusion M0 reference (reused; no retraining)")
    print("HIST: immutable historical T4+D1 reference")
    print("G1  : Fusion2121 + CKSAAP(k=1,2,3) -> train-only MI700 -> TabPFN V2.6")
    print("G2  : Fusion2121 + CKSAAP(k=1,2,3) + ASDC400 -> train-only MI700 -> TabPFN V2.6")
    print(f"Environment: TabPFN {env['versions']['tabpfn']}")
    print("Screen seeds: 101,202,303")
    print("Protected benchmark: NOT ACCESSED")
    print("Pause/resume: ENABLED")
    print("Preflight: PASS")

    if args.preflight_only:
        print("ATTEMPT5 NONLOCALPAIR SCREEN PREFLIGHT: PASS")
        return 0

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    splits = make_outer_splits(base.y, seeds)
    total = len(seeds) * len(folds) * len(BRANCHES)
    done = 0
    try:
        for seed in seeds:
            for fold in folds:
                tr, va = splits[(seed, fold)]
                for branch in BRANCHES:
                    meta, reused = evaluate_candidate_fold(
                        root, lock, stage, ckpt, "screen", branch,
                        seed, fold, tr, va, pause_check
                    )
                    done += 1
                    gm = meta["metrics"][PRIMARY_REFERENCE]["target_mcc"]
                    cm = meta["metrics"][branch]["target_mcc"]
                    hist = meta["metrics"][HIST_REFERENCE]["target_mcc"]
                    print(
                        f"[{done:02d}/{total:02d}] {'REUSE' if reused else 'PASS'} "
                        f"seed={seed} fold={fold} {branch} | "
                        f"HIST={hist:.4f} G0={gm:.4f} CAND={cm:.4f} "
                        f"ΔvsG0={cm-gm:+.4f}",
                        flush=True,
                    )
                    pause_check()
    except SafePause:
        print("\nSAFE PAUSE COMPLETE")
        print("Resume with the exact same command.")
        return 130

    if set(seeds) != set(SCREEN_SEEDS) or set(folds) != {1, 2, 3, 4, 5}:
        print("Execution subset complete; no scientific screen decision until all 15 folds.")
        return 0

    fold_df, pred, seed_df, freq = collect_phase(
        root, lock, stage, "screen", SCREEN_SEEDS, list(BRANCHES)
    )

    result_dir = root / RESULT_REL
    atomic_csv(result_dir / "TABLE_NONLOCALPAIR_SCREEN_PAIRED_OUTER.csv", fold_df)
    atomic_csv(result_dir / "NONLOCALPAIR_SCREEN_OOF_PREDICTIONS.csv", pred)
    atomic_csv(result_dir / "TABLE_NONLOCALPAIR_SCREEN_SEED_SUMMARY.csv", seed_df)
    atomic_csv(result_dir / "TABLE_NONLOCALPAIR_SCREEN_FEATURE_STABILITY.csv", freq)

    gates = {}
    eligible = []
    for cand in BRANCHES:
        gates[cand] = {}
        for ref in (PRIMARY_REFERENCE, HIST_REFERENCE):
            gates[cand][ref] = gate_from_fold_table(fold_df, seed_df, cand, ref, True)
        if all(gates[cand][r]["pass"] for r in (PRIMARY_REFERENCE, HIST_REFERENCE)):
            eligible.append(cand)

    if not eligible:
        winner = None
        decision = "DO_NOT_PROMOTE_NONLOCALPAIR"
    elif len(eligible) == 1:
        winner = eligible[0]
        decision = f"PROMOTE_{winner}_TO_404_505_CONFIRMATION"
    else:
        # Predeclared winner rule: larger mean target-MCC delta versus matched G0.
        scores = {
            c: gates[c][PRIMARY_REFERENCE]["mean_target_mcc_delta"]
            for c in eligible
        }
        if abs(scores[eligible[0]] - scores[eligible[1]]) <= 1e-12:
            winner = "G1_CKSAAP123"
        else:
            winner = max(eligible, key=lambda c: scores[c])
        decision = f"PROMOTE_{winner}_TO_404_505_CONFIRMATION"

    audit = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "phase": "screen",
        "fold_evaluations_per_candidate": 15,
        "seed_evaluations": 3,
        "candidates": list(BRANCHES),
        "gates": gates,
        "eligible_candidates": eligible,
        "selected_confirmation_candidate": winner,
        "decision": decision,
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "protected_benchmark_accessed": False,
        "manual_override": False,
    }
    atomic_json(root / SCREEN_AUDIT_REL, audit)

    print("\nATTEMPT5 NONLOCALPAIR SCREEN: PASS")
    for cand in BRANCHES:
        g = gates[cand][PRIMARY_REFERENCE]
        h = gates[cand][HIST_REFERENCE]
        print(
            f"{cand}: Δtarget-MCC vs G0={g['mean_target_mcc_delta']:+.6f}, "
            f"wins={g['fold_wins']}/15, seeds={g['seed_wins']}/3, "
            f"pass_vs_G0={g['pass']}, pass_vs_HIST={h['pass']}"
        )
    print(f"Decision: {decision}")
    if winner is None:
        print("HARD STOP: performance-development candidate search closes; do not run script 87.")
    else:
        print(f"Confirmation candidate: {winner}")
        print("Next: run script 87 exactly; no change to features, K, seeds, or gate.")
    print("Protected benchmark: NOT ACCESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
