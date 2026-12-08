#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stage5a_common_v1 import *
import stage5a_peft_runtime_v1_1 as peft_rt
from stage5a_peft_runtime_v1_1 import *

LOCKER_REVISION = "1.1-pre-result-factorial-depth-amendment"


def _code_paths():
    here = Path(__file__).resolve().parent
    return {
        "peft_runner": here / "46_stage5a_peft_gate_v1.py",
        "runtime": Path(peft_rt.__file__).resolve(),
        "common": here / "stage5a_common_v1.py",
        "locker": Path(__file__).resolve(),
    }


def _require_current_preflight_and_pilot(paths):
    if not PRELOCK_SPEC.exists():
        raise RuntimeError("Missing pre-lock scientific specification. Run script 46 --preflight-only first.")
    if not PREFLIGHT_AUDIT.exists():
        raise RuntimeError("Missing preflight audit. Run script 46 --preflight-only first.")
    if not PILOT_AUDIT.exists():
        raise RuntimeError("Missing label-blind technical pilot. Run script 46 --pilot-only first.")

    pre = read_json(PRELOCK_SPEC)
    pf = read_json(PREFLIGHT_AUDIT)
    pilot = read_json(PILOT_AUDIT)
    if pf.get("status") != "PASS":
        raise RuntimeError("Stage 5A-2 preflight is not PASS")
    if (
        pilot.get("status") != "PASS"
        or pilot.get("true_labels_used") is not False
        or pilot.get("label_dependent_operations") is not False
    ):
        raise RuntimeError("Stage 5A-2 pilot is not a label-independent technical PASS")
    if pre.get("scientific_spec_sha256") != scientific_spec_sha256():
        raise RuntimeError("Pre-lock scientific spec drift")
    if pf.get("scientific_spec_sha256") != scientific_spec_sha256():
        raise RuntimeError("Preflight scientific spec drift")
    if pilot.get("scientific_spec_sha256") != scientific_spec_sha256():
        raise RuntimeError("Pilot scientific spec drift")

    current = {
        "runner_sha256": sha256_file(paths["peft_runner"]),
        "runtime_sha256": sha256_file(paths["runtime"]),
        "common_sha256": sha256_file(paths["common"]),
    }
    for artifact_name, artifact in [("pre-lock", pre), ("preflight", pf), ("pilot", pilot)]:
        for k, v in current.items():
            if artifact.get(k) != v:
                raise RuntimeError(f"{artifact_name} audit code hash drift: {k}")
    if pilot.get("preflight_audit_sha256") != sha256_file(PREFLIGHT_AUDIT):
        raise RuntimeError("Pilot does not bind the current preflight audit")
    if pilot.get("prelock_spec_sha256") != sha256_file(PRELOCK_SPEC):
        raise RuntimeError("Pilot does not bind the current pre-lock scientific spec")
    return pre, pf, pilot, current


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true")
    args = ap.parse_args()
    if not args.lock:
        raise SystemExit("Use --lock only after 46 --preflight-only and 46 --pilot-only both PASS.")

    ensure_dirs(); ensure_runtime_dirs()
    paths = _code_paths()
    for name, p in paths.items():
        if not p.exists():
            raise RuntimeError(f"Required code file missing ({name}): {p}")

    legacy = LOCKS / "STAGE5A_PEFT_FINALISTS_EXECUTION_LOCK_v1.0.json"
    if legacy.exists():
        raise RuntimeError(
            f"Legacy last4-only PEFT lock already exists: {legacy}. Do not create a conflicting v1.1 lock silently."
        )
    if EXECUTION_LOCK.exists():
        raise RuntimeError(f"Stage 5A-2 factorial execution lock already exists: {EXECUTION_LOCK}")

    # No scientific result may predate this execution lock.
    scientific_artifacts = list(PEFT_TASK_DIR.glob("*.json")) + list(PEFT_INNER_DIR.glob("**/THRESHOLD.json"))
    if scientific_artifacts:
        raise RuntimeError(
            "Stage 5A-2 scientific artifacts already exist before execution lock: "
            + ", ".join(str(x) for x in scientific_artifacts[:10])
        )

    summary = RESULTS / "STAGE5A1_FROZEN_SUMMARY.csv"
    metrics = RESULTS / "STAGE5A1_FROZEN_OUTER_METRICS.csv"
    frozen_lock = LOCKS / "STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json"
    for p in (summary, metrics, frozen_lock):
        if not p.exists():
            raise RuntimeError(f"Frozen Stage 5A-1 evidence missing: {p}")

    with summary.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2:
        raise RuntimeError(f"Expected exactly two completed Stage 5A-1 ESM2 branches, found {len(rows)}")
    for r in rows:
        if int(r["outer_evaluations"]) != 15:
            raise RuntimeError(f"Frozen branch incomplete: {r['backbone']} evals={r['outer_evaluations']}")
    rows.sort(
        key=lambda r: (
            -float(r["mcc_mean"]),
            -float(r["auprc_mean"]),
            -float(r["auroc_mean"]),
            float(r["mcc_sd"]),
            r["backbone"],
        )
    )
    finalists = [r["backbone"] for r in rows]
    if finalists != ["E2_150", "E2_650"]:
        raise RuntimeError(f"Unexpected frozen finalist ranking: {finalists}")
    if set(finalists) != set(SCIENTIFIC_SPEC["backbones"]):
        raise RuntimeError("Frozen finalists do not equal the final Stage 5A-2 backbone search space")

    pre, pf, pilot, current_hashes = _require_current_preflight_and_pilot(paths)
    eng = dict(pilot["selected_engineering_config"])
    if int(eng["micro_batch"]) * int(eng["grad_accum"]) != int(ENGINEERING_POLICY["effective_batch_size"]):
        raise RuntimeError("Pilot engineering selection does not preserve effective batch size")

    env = read_json(AUDITS / "STAGE5A_SEQUENCE_ENV_GATE.json")
    model_hashes = {x["key"]: x["weight_sha256"] for x in env["models"]}
    for b in finalists:
        if model_hashes.get(b) != EXPECTED_MODEL_WEIGHT_SHA256[b]:
            raise RuntimeError(f"Environment-gate model weight SHA drift for {b}")

    branches = branch_dicts()
    if len(branches) != 8:
        raise RuntimeError("Final 2x2x2 PEFT branch construction did not produce exactly eight configurations")

    lock = {
        "stage": "5A-2",
        "name": "full-factorial PEFT backbone x rank x adaptation-depth execution lock",
        "lock_version": LOCK_VERSION,
        "locker_revision": LOCKER_REVISION,
        "created_before_peft_scientific_results": True,
        "pre_result_scientific_amendment": {
            "changed_from_original_last4_only_plan": True,
            "change": "adaptation depth expanded from last4 only to predeclared {last4,last16} full factorial",
            "reason": "bounded literature-supported depth factor added before any Stage 5A-2 scientific result",
            "all_other_peft_families_closed": True,
        },
        "frozen_screen_lock_sha256": sha256_file(frozen_lock),
        "frozen_summary_sha256": sha256_file(summary),
        "frozen_outer_metrics_sha256": sha256_file(metrics),
        "frozen_ranking_rule": [
            "mcc_mean desc",
            "auprc_mean desc",
            "auroc_mean desc",
            "mcc_sd asc",
            "backbone key",
        ],
        "frozen_ranking": [
            {
                "rank": i + 1,
                "backbone": r["backbone"],
                "mcc_mean": float(r["mcc_mean"]),
                "auprc_mean": float(r["auprc_mean"]),
                "auroc_mean": float(r["auroc_mean"]),
                "mcc_sd": float(r["mcc_sd"]),
            }
            for i, r in enumerate(rows)
        ],
        "finalists": finalists,
        "scientific_spec": SCIENTIFIC_SPEC,
        "scientific_spec_sha256": scientific_spec_sha256(),
        "branches": branches,
        "screen_outer_evaluations": 40,
        "confirmation_outer_evaluations": 10,
        "engineering_policy": ENGINEERING_POLICY,
        "engineering_config": eng,
        "prelock_spec_sha256": sha256_file(PRELOCK_SPEC),
        "preflight_audit_sha256": sha256_file(PREFLIGHT_AUDIT),
        "pilot_audit_sha256": sha256_file(PILOT_AUDIT),
        "model_weight_sha256": {b: model_hashes[b] for b in finalists},
        "runner_sha256": current_hashes["runner_sha256"],
        "runtime_sha256": current_hashes["runtime_sha256"],
        "common_sha256": current_hashes["common_sha256"],
        "locker_sha256": sha256_file(paths["locker"]),
        "winner_rule": SCIENTIFIC_SPEC["selection_rule"],
        "threshold_protocol": SCIENTIFIC_SPEC["threshold_protocol"],
        "protected_test_loaded": False,
        "peft_redesign_closed_after_lock": True,
    }
    atomic_json(EXECUTION_LOCK, lock)

    print("=" * 116)
    print("STAGE 5A-2 FULL-FACTORIAL PEFT EXECUTION LOCK v1.1: PASS")
    print("=" * 116)
    print("Frozen ranking :", [(r["backbone"], round(float(r["mcc_mean"]), 4)) for r in rows])
    print("Branches       :", [b["key"] for b in branches])
    print("Engineering    :", eng)
    print("Screen         : 8 configurations × 5 outer folds = 40 outer evaluations")
    print("Threshold      : 3-fold inner OOF MCC within each outer-training partition")
    print("Confirmation   : one winner × seeds 202/303 × 5 folds = 10 outer evaluations")
    print("Lock           :", EXECUTION_LOCK)
    print("Lock SHA256    :", sha256_file(EXECUTION_LOCK))
    print("Protected test : NOT LOADED / SEALED")
    print("NEXT: python code/46_stage5a_peft_gate_v1.py --screen --offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
