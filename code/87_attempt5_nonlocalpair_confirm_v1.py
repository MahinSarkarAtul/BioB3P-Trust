#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
from pathlib import Path

import pandas as pd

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
    ap.add_argument("--seeds", default="404,505")
    ap.add_argument("--outer-folds", default="1,2,3,4,5")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    lock = load_stage_lock(root)
    screen = read_json(root / SCREEN_AUDIT_REL)
    if screen.get("status") != "PASS" or screen.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise GateError("Screen audit is missing, failed, or bound to another scientific lock")
    winner = screen.get("selected_confirmation_candidate")
    if winner not in BRANCHES:
        raise GateError(
            "Screen did not promote a confirmation candidate. "
            "Do not run confirmation or search additional descriptor families."
        )
    expected_decision = f"PROMOTE_{winner}_TO_404_505_CONFIRMATION"
    if screen.get("decision") != expected_decision:
        raise GateError("Screen winner/decision mismatch")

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
    if not set(seeds).issubset(CONFIRM_SEEDS):
        raise ValueError("Confirmation accepts only seeds 404,505")
    if not set(folds).issubset({1, 2, 3, 4, 5}):
        raise ValueError("Invalid outer-fold subset")

    print("=" * 108)
    print("ATTEMPT-5 NONLOCALPAIR FINAL PERFORMANCE GATE — 404/505 CONFIRMATION")
    print("=" * 108)
    print(f"Frozen screen winner : {winner}")
    print("G0 matched reference : reused from BioFusion M0")
    print("HIST reference       : immutable T4+D1")
    print("Confirmation seeds   : 404,505")
    print("Other screen branch  : NOT RUN on confirmation seeds")
    print("Protected benchmark  : NOT ACCESSED")
    print("Pause/resume          : ENABLED")
    print("Preflight             : PASS")

    if args.preflight_only:
        print("ATTEMPT5 NONLOCALPAIR CONFIRMATION PREFLIGHT: PASS")
        return 0

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    splits = make_outer_splits(base.y, seeds)
    total = len(seeds) * len(folds)
    done = 0
    try:
        for seed in seeds:
            for fold in folds:
                tr, va = splits[(seed, fold)]
                meta, reused = evaluate_candidate_fold(
                    root, lock, stage, ckpt, "confirm", winner,
                    seed, fold, tr, va, pause_check
                )
                done += 1
                gm = meta["metrics"][PRIMARY_REFERENCE]["target_mcc"]
                cm = meta["metrics"][winner]["target_mcc"]
                hist = meta["metrics"][HIST_REFERENCE]["target_mcc"]
                print(
                    f"[{done:02d}/{total:02d}] {'REUSE' if reused else 'PASS'} "
                    f"seed={seed} fold={fold} {winner} | "
                    f"HIST={hist:.4f} G0={gm:.4f} CAND={cm:.4f} "
                    f"ΔvsG0={cm-gm:+.4f}",
                    flush=True,
                )
                pause_check()
    except SafePause:
        print("\nSAFE PAUSE COMPLETE")
        print("Resume with the exact same command.")
        return 130

    if set(seeds) != set(CONFIRM_SEEDS) or set(folds) != {1, 2, 3, 4, 5}:
        print("Execution subset complete; no final decision until all 10 confirmation folds.")
        return 0

    screen_fold, screen_pred, _, screen_freq = collect_phase(
        root, lock, stage, "screen", SCREEN_SEEDS, [winner]
    )
    conf_fold, conf_pred, _, conf_freq = collect_phase(
        root, lock, stage, "confirm", CONFIRM_SEEDS, [winner]
    )

    fold_df = (
        pd.concat([screen_fold, conf_fold], ignore_index=True)
        .sort_values(["seed", "outer_fold"])
        .reset_index(drop=True)
    )
    pred = (
        pd.concat([screen_pred, conf_pred], ignore_index=True)
        .sort_values(["seed", "row_index"])
        .reset_index(drop=True)
    )
    if len(fold_df) != 25 or len(pred) != EXPECTED_ROWS * 5:
        raise GateError("Final 5-seed aggregate cardinality failure")
    if pred.duplicated(["seed", "row_index"]).any():
        raise GateError("Final 5-seed OOF duplicate seed-row predictions")

    seed_df = seed_summary_from_predictions(
        pred, [HIST_REFERENCE, PRIMARY_REFERENCE, winner]
    )
    freq = pd.concat([screen_freq, conf_freq], ignore_index=True)
    freq = (
        freq.groupby(["branch", "feature_name", "family"], as_index=False)["selected_folds"]
        .sum()
        .sort_values(["branch", "selected_folds", "feature_name"], ascending=[True, False, True])
        .reset_index(drop=True)
    )

    g0_gate = gate_from_fold_table(
        fold_df, seed_df, winner, PRIMARY_REFERENCE, False
    )
    hist_gate = gate_from_fold_table(
        fold_df, seed_df, winner, HIST_REFERENCE, False
    )
    passed = bool(g0_gate["pass"] and hist_gate["pass"])
    decision = (
        f"PROMOTE_{winner}_AS_FINAL_DEVELOPMENT_ANCHOR"
        if passed else
        "DO_NOT_PROMOTE_NONLOCALPAIR"
    )

    result_dir = root / RESULT_REL
    atomic_csv(result_dir / "TABLE_NONLOCALPAIR_FINAL_5SEED_PAIRED_OUTER.csv", fold_df)
    atomic_csv(result_dir / "NONLOCALPAIR_FINAL_5SEED_OOF_PREDICTIONS.csv", pred)
    atomic_csv(result_dir / "TABLE_NONLOCALPAIR_FINAL_5SEED_SEED_SUMMARY.csv", seed_df)
    atomic_csv(result_dir / "TABLE_NONLOCALPAIR_FINAL_FEATURE_STABILITY.csv", freq)

    audit = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "phase": "confirmation",
        "screen_selected_candidate": winner,
        "fold_evaluations": 25,
        "seed_evaluations": 5,
        "gate_vs_G0_MATCHED_T4": g0_gate,
        "gate_vs_HIST_T4_D1": hist_gate,
        "decision": decision,
        "final_development_anchor": winner if passed else HIST_REFERENCE,
        "claim_boundary": (
            "If promoted, candidate becomes the development anchor only after this 5-seed "
            "confirmation. Protected 85+85 predictive evaluation remains unopened."
        ),
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "protected_benchmark_accessed": False,
        "manual_override": False,
    }
    atomic_json(root / CONFIRM_AUDIT_REL, audit)

    print("\nATTEMPT5 NONLOCALPAIR 5-SEED CONFIRMATION: PASS")
    print(
        f"{winner} vs G0: Δtarget-MCC={g0_gate['mean_target_mcc_delta']:+.6f}, "
        f"wins={g0_gate['fold_wins']}/25, seeds={g0_gate['seed_wins']}/5, "
        f"pass={g0_gate['pass']}"
    )
    print(
        f"{winner} vs HIST: Δtarget-MCC={hist_gate['mean_target_mcc_delta']:+.6f}, "
        f"wins={hist_gate['fold_wins']}/25, seeds={hist_gate['seed_wins']}/5, "
        f"pass={hist_gate['pass']}"
    )
    print(f"Decision: {decision}")
    print("Protected benchmark: NOT ACCESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
