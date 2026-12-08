#!/usr/bin/env python3
"""
BioB3P-Trust — Attempt-5 BioView formal closure hotfix v1.1.0.

Why this hotfix exists
----------------------
The first closure helper incorrectly hard-coded an unverified historical
lock_payload_sha256. The authoritative rule is the SAME rule used by the
original Phase-2 lock/runner: recompute the canonical hash of the lock body
after removing lock_payload_sha256 and require equality to the stored value.

This script:
- never changes the original BioView scientific lock;
- never changes completed BioView fold outputs;
- never converts the incomplete phase into a 25-fold PASS;
- records the observed 870,000-iteration SAGA terminal failure only as
  OPERATOR ATTESTATION;
- proves the predeclared >=15/25 fold-win promotion gate became unreachable;
- allows a technically hardened runner only when a technical-hardening JSON
  explicitly contains the current runner SHA256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


STAGE = "ATTEMPT5_BIOVIEW_EXPERT_REPRESENTATION"
VERSION = "1.0.0"
STATUS = "LOCKED_BEFORE_BIOVIEW_RESULTS"


class ClosureError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(obj: dict) -> str:
    raw = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = df.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)


def object_contains_string(obj, target: str) -> bool:
    if isinstance(obj, str):
        return obj == target or target in obj
    if isinstance(obj, dict):
        return any(object_contains_string(k, target) or object_contains_string(v, target)
                   for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(object_contains_string(v, target) for v in obj)
    return False


def validate_scientific_lock(lock_path: Path) -> tuple[dict, str]:
    if not lock_path.is_file():
        raise FileNotFoundError(lock_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    if lock.get("stage") != STAGE:
        raise ClosureError(f"Unexpected BioView stage: {lock.get('stage')!r}")
    if lock.get("version") != VERSION:
        raise ClosureError(f"Unexpected BioView version: {lock.get('version')!r}")
    if lock.get("status") != STATUS:
        raise ClosureError(f"Unexpected BioView lock status: {lock.get('status')!r}")

    stored = lock.get("lock_payload_sha256")
    body = dict(lock)
    body.pop("lock_payload_sha256", None)
    recalculated = canonical_hash(body)

    if not isinstance(stored, str) or len(stored) != 64:
        raise ClosureError("BioView lock has no valid stored lock_payload_sha256")
    if stored != recalculated:
        raise ClosureError(
            "BioView scientific lock SELF-INTEGRITY FAILED: "
            f"stored={stored}, recalculated={recalculated}"
        )

    if not isinstance(lock.get("runner_sha256"), str) or len(lock["runner_sha256"]) != 64:
        raise ClosureError("Scientific lock does not bind a valid original runner SHA256")

    return lock, recalculated


def validate_runner_lineage(root: Path, lock: dict) -> dict:
    runner = root / "code/51_attempt5_bioview_expert_repr_v1.py"
    if not runner.is_file():
        raise FileNotFoundError(runner)

    current_sha = sha256_file(runner)
    original_sha = str(lock["runner_sha256"])
    matches_original = current_sha == original_sha

    lock_dir = root / "locks/attempt5_bioview_expert_repr_v1"
    candidates = [
        lock_dir / "ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json",
        lock_dir / "ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.1.json",
    ]
    technical = []
    current_sha_bound_by_amendment = False

    for p in candidates:
        if not p.is_file():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        contains = object_contains_string(obj, current_sha)
        technical.append({
            "path": str(p.relative_to(root)),
            "sha256": sha256_file(p),
            "contains_current_runner_sha256": bool(contains),
        })
        current_sha_bound_by_amendment = current_sha_bound_by_amendment or contains

    if not matches_original and not current_sha_bound_by_amendment:
        raise ClosureError(
            "Current BioView runner differs from the original scientific lock, "
            "and no discovered technical-hardening JSON explicitly binds the current runner SHA256. "
            f"original={original_sha}, current={current_sha}"
        )

    return {
        "runner_path": str(runner.relative_to(root)),
        "original_scientific_lock_runner_sha256": original_sha,
        "current_runner_sha256": current_sha,
        "current_runner_matches_original_scientific_lock": matches_original,
        "technical_hardening_artifacts": technical,
        "current_runner_bound_by_technical_amendment": current_sha_bound_by_amendment,
    }


def collect_completed_folds(root: Path) -> pd.DataFrame:
    result = root / "results/attempt5_bioview_expert_repr_v1"
    if not result.is_dir():
        raise FileNotFoundError(result)

    rows = []
    for p in sorted(result.rglob("FOLD_FINAL.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if obj.get("status") != "PASS":
            continue

        seed = int(obj["seed"])
        fold = int(obj["outer_fold"])
        rec = {
            "seed": seed,
            "outer_fold": fold,
            "fold_final_path": str(p.relative_to(root)),
            "fold_final_sha256": sha256_file(p),
        }

        metrics = obj.get("metrics", {})
        for branch in ["P0", "P1", "P2"]:
            if branch not in metrics:
                raise ClosureError(f"Completed fold {seed}/{fold} lacks metrics[{branch}]")
            for key in [
                "target_mcc", "auroc", "target_auprc",
                "sensitivity", "specificity", "threshold"
            ]:
                rec[f"{branch}_{key}"] = float(metrics[branch][key])

        rows.append(rec)

    if not rows:
        raise ClosureError("No completed PASS folds found")

    df = pd.DataFrame(rows).sort_values(["seed", "outer_fold"]).reset_index(drop=True)
    if df.duplicated(["seed", "outer_fold"]).any():
        raise ClosureError("Duplicate completed seed/fold records")

    return df


def make_figure(df: pd.DataFrame, pathstem: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 15,
        "axes.labelweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(11, 6.4))
    x = np.arange(1, len(df) + 1)
    for branch, label in [
        ("P0", "T4 + D1 (P0)"),
        ("P1", "BioView expert (P1)"),
        ("P2", "Fusion (P2)"),
    ]:
        ax.plot(x, df[f"{branch}_target_mcc"], marker="o", linewidth=2, label=label)

    ax.set_title(f"Attempt-5 BioView Closure — {len(df)} Valid Completed Folds")
    ax.set_xlabel("Completed matched outer-fold evaluation")
    ax.set_ylabel("Target-prior MCC (π = 0.50)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        label.set_fontweight("bold")

    pathstem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(pathstem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(pathstem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(pathstem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument(
        "--confirm-nonconvergence-870000",
        action="store_true",
        help="Explicit operator attestation of the already-observed 870000-iteration fail-closed terminal event.",
    )
    args = ap.parse_args()

    if not args.confirm_nonconvergence_870000:
        raise SystemExit(
            "Refusing to create closure without explicit operator attestation. "
            "Use --confirm-nonconvergence-870000 only if that terminal event was actually observed."
        )

    root = args.root.expanduser().resolve()
    lock_path = (
        root
        / "locks/attempt5_bioview_expert_repr_v1/"
          "ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"
    )

    lock, recalculated_lock_hash = validate_scientific_lock(lock_path)
    lineage = validate_runner_lineage(root, lock)
    df = collect_completed_folds(root)

    # The predeclared consistency gate was P2 target-MCC wins >=15/25.
    wins = int((df["P2_target_mcc"] > df["P0_target_mcc"]).sum())
    completed = int(len(df))
    remaining = 25 - completed
    max_possible_final_wins = wins + remaining

    if completed > 25:
        raise ClosureError(f"Impossible completed fold count: {completed}")
    if max_possible_final_wins >= 15:
        raise ClosureError(
            "The original predeclared 15/25 fold-win promotion gate is still mathematically reachable: "
            f"completed={completed}, current_wins={wins}, remaining={remaining}, "
            f"max_possible={max_possible_final_wins}"
        )

    out = root / "audits/attempt5_bioview_closure_v1_1"
    report = root / "reports/attempt5_bioview_closure_v1_1"
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)

    atomic_csv(out / "TABLE_BIOVIEW_COMPLETED_FOLDS.csv", df)

    closure = {
        "stage": STAGE,
        "phase_version": VERSION,
        "closure_version": "1.1.0",
        "status": "CLOSED_NOT_PROMOTED",
        "original_phase_status": "INCOMPLETE_FAIL_CLOSED",
        "decision": "DO_NOT_PROMOTE_P2_BIOVIEW_FUSION",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "completed_outer_folds": completed,
        "missing_outer_folds": remaining,
        "P2_vs_P0_completed_fold_wins": wins,
        "predeclared_required_fold_wins": 15,
        "max_possible_final_fold_wins": max_possible_final_wins,
        "promotion_gate_mathematically_reachable": False,
        "scientific_lock": {
            "path": str(lock_path.relative_to(root)),
            "file_sha256": sha256_file(lock_path),
            "stored_lock_payload_sha256": lock["lock_payload_sha256"],
            "recalculated_lock_payload_sha256": recalculated_lock_hash,
            "self_integrity_pass": True,
        },
        "runner_lineage": lineage,
        "operator_attestation": {
            "type": "OPERATOR_ATTESTED_TERMINAL_EVENT_NOT_MACHINE_CAPTURED",
            "confirmed": True,
            "event": "P1 elastic-net SAGA meta-model failed to converge after deterministic warm continuation",
            "total_iteration_budget": 870000,
            "scientific_settings_relaxed": False,
        },
        "protected_benchmark_used_for_model_selection": False,
        "claim_boundary": (
            "The original BioView phase remains incomplete/fail-closed. "
            "This closure preserves valid completed-fold negative evidence and proves the "
            "predeclared fold-consistency promotion gate became unreachable; it does not "
            "claim a completed 25-fold BioView experiment."
        ),
    }
    atomic_json(out / "ATTEMPT5_BIOVIEW_CLOSURE_v1.1.json", closure)

    make_figure(
        df,
        report / "FIG_Q1_BIOVIEW_CLOSURE_COMPLETED_FOLDS",
    )

    (report / "ATTEMPT5_BIOVIEW_CLOSURE_REPORT_v1.1.txt").write_text(
        "\n".join([
            "BioB3P-Trust Attempt-5 BioView closure v1.1.0",
            "Status: CLOSED_NOT_PROMOTED",
            f"Scientific lock self-integrity: PASS ({lock['lock_payload_sha256']})",
            f"Completed valid outer folds: {completed}/25",
            f"P2 target-MCC wins over P0: {wins}/{completed}",
            f"Remaining outer folds: {remaining}",
            f"Maximum mathematically possible final P2 wins: {max_possible_final_wins}/25",
            "Predeclared requirement: 15/25",
            "Decision: DO_NOT_PROMOTE_P2_BIOVIEW_FUSION",
            "Original phase status: INCOMPLETE_FAIL_CLOSED",
            "870000-iteration SAGA terminal failure: OPERATOR ATTESTATION",
            "Protected benchmark used for model selection: False",
            "",
        ]),
        encoding="utf-8",
    )

    print("ATTEMPT5 BIOVIEW FORMAL CLOSURE v1.1: PASS")
    print(f"Scientific lock stored hash : {lock['lock_payload_sha256']}")
    print(f"Scientific lock recalculated: {recalculated_lock_hash}")
    print(f"Completed folds             : {completed}/25")
    print(f"P2 wins                     : {wins}/{completed}")
    print(f"Remaining                   : {remaining}")
    print(f"Max possible final wins     : {max_possible_final_wins}/25 < required 15/25")
    print(f"Runner matches original lock: {lineage['current_runner_matches_original_scientific_lock']}")
    print(f"Runner bound by tech amend. : {lineage['current_runner_bound_by_technical_amendment']}")
    print("Decision                    : DO_NOT_PROMOTE_P2_BIOVIEW_FUSION")
    print("Original phase              : remains INCOMPLETE / FAIL-CLOSED")
    print("Protected benchmark         : NOT USED FOR MODEL SELECTION")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
