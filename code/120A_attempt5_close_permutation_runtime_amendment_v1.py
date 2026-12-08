#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from datetime import datetime
from pathlib import Path

import attempt5_explanation_stability_common_v1 as c

AMEND_REL = Path(f"audits/{c.STAGE}/ATTEMPT5_EXPLANATION_RUNTIME_SCOPE_AMENDMENT_v1.0.json")
FAST_DECISION = "GROUP_PERMUTATION_WITHDRAWN_PRE_AGGREGATION_FOR_COMPUTE_EFFICIENCY"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    ap.add_argument("--observed-wall-seconds", type=float, default=2545.94,
                    help="Observed wall time for the completed seed101/fold1 locked runtime canary.")
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_lock_artifacts(root, lock)
    pre = c.read_json(c.require(root / c.PREFLIGHT_AUDIT_REL))
    mi = c.read_json(c.require(root / c.MI_AUDIT_REL))
    h = lock["lock_payload_sha256"]
    for label, obj in [("preflight", pre), ("MI700 stability", mi)]:
        if obj.get("status") != "PASS" or obj.get("lock_payload_sha256") != h:
            raise c.StageError(f"{label} is not PASS/bound to the current explanation lock")
        if obj.get("protected_benchmark_accessed") is not False:
            raise c.StageError(f"{label} protected-benchmark guardrail drift")

    completed = []
    for seed in c.SEEDS:
        for fold in c.FOLDS:
            d = root / c.PERM_DIR / f"seed_{seed:04d}" / f"fold_{fold:02d}"
            js = d / "FOLD_RELIANCE_FINAL.json"
            npz = d / "FOLD_RELIANCE_FINAL.npz"
            if js.exists() or npz.exists():
                if not js.is_file() or not npz.is_file():
                    raise c.StageError(f"Partial final permutation evidence at seed={seed} fold={fold}")
                jo = c.read_json(js)
                if jo.get("status") != "PASS" or jo.get("lock_payload_sha256") != h:
                    raise c.StageError(f"Completed fold not bound to current lock seed={seed} fold={fold}")
                if jo.get("final_npz_sha256") != c.sha256_file(npz):
                    raise c.StageError(f"Completed fold NPZ hash drift seed={seed} fold={fold}")
                # Intentionally DO NOT read the NPZ or compute any group reliance metric.
                completed.append({
                    "seed": int(seed),
                    "fold": int(fold),
                    "json_sha256": c.sha256_file(js),
                    "npz_sha256": c.sha256_file(npz),
                    "baseline_reproduction_max_abs": float(jo["baseline_reproduction_max_abs"]),
                })

    if len(completed) != 1 or completed[0]["seed"] != 101 or completed[0]["fold"] != 1:
        raise c.StageError(
            "Fast-closure amendment expects exactly the completed runtime canary seed=101/fold=1. "
            f"Found: {[(x['seed'], x['fold']) for x in completed]}"
        )
    if a.observed_wall_seconds <= 0:
        raise c.StageError("Observed wall time must be positive")

    projected = float(a.observed_wall_seconds * 25.0)
    amendment = {
        "stage": c.STAGE,
        "amendment_version": "1.0.0",
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256": h,
        "scientific_scope_change": True,
        "scientific_scope_change_type": "prespecified secondary group-permutation experiment withdrawn before aggregate scientific analysis",
        "decision": FAST_DECISION,
        "reason": "Measured compute burden was disproportionate to the value of this secondary explanation analysis; one locked fold required 42:25.94 wall time, projecting to about 17.7 hours for 25 folds.",
        "decision_basis": {
            "observed_runtime_only": True,
            "completed_runtime_canary": completed[0],
            "observed_wall_seconds": float(a.observed_wall_seconds),
            "projected_25_fold_wall_seconds_linear": projected,
            "projected_25_fold_wall_hours_linear": projected / 3600.0,
            "group_reliance_metrics_inspected_for_decision": False,
            "partial_permutation_probabilities_used_scientifically": False,
        },
        "retained_scientific_evidence": {
            "MI700_feature_selection_stability": "RETAINED",
            "group_permutation_reliance": "NOT_COMPLETED_NOT_REPORTED",
            "partial_seed101_fold1": "RUNTIME_PROVENANCE_ONLY_NOT_SCIENTIFIC_EVIDENCE",
        },
        "forbidden_after_amendment": [
            "aggregating or interpreting the partial seed101/fold1 permutation probabilities",
            "reporting any group-permutation reliance result from the incomplete experiment",
            "restarting the withdrawn 25-fold permutation experiment as part of this locked stage",
            "changing the official T4+D1 development anchor",
            "using challenge predictions for model or feature selection",
            "accessing the protected 85+85 benchmark",
        ],
        "official_development_anchor_changed": False,
        "model_selection_performed": False,
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
    }
    amendment["amendment_payload_sha256"] = c.canonical_hash(amendment)
    c.atomic_json(root / AMEND_REL, amendment)

    print("ATTEMPT5 EXPLANATION RUNTIME/SCOPE AMENDMENT: PASS")
    print(f"Original lock              : {h}")
    print("Completed runtime canary   : seed=101 fold=1")
    print(f"Observed wall time         : {a.observed_wall_seconds/60.0:.2f} min")
    print(f"Linear 25-fold projection  : {projected/3600.0:.2f} h")
    print("Group permutation          : WITHDRAWN PRE-AGGREGATION")
    print("Partial permutation output : RUNTIME PROVENANCE ONLY")
    print("MI700 stability evidence   : RETAINED")
    print("Model/anchor change        : NO")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
