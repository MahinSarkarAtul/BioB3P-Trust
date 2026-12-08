#!/usr/bin/env python3
"""
BioB3P-Trust Attempt 5 — lock the T4 target-prior decision audit v1.0.

This script creates a fail-closed scientific/execution lock BEFORE the official
analysis is run. It does not load or reference the protected benchmark.

The locked comparison is deliberately small:
  D0 = historical Stage4B3D T4 decision threshold selected by ordinary MCC
       on each outer fold's inner OOF predictions under the natural development
       prevalence.
  D1 = threshold selected on the SAME inner OOF scores by maximizing MCC after
       re-expressing sensitivity/specificity at a target positive prevalence of
       0.50. Candidate thresholds come from the observed inner OOF score
       boundaries rather than the historical fixed 0.05..0.95 grid.

No model fitting, feature fitting, calibration, or protected-test access occurs.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path.home() / "BioB3P_Trust"
LOCK_REL = Path("locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json")

EXPECTED_STAGE4B3D_LOCK_SELF_HASH = "9e040c661f2f26827d18c5050e68688845047f2441acef4ad3c5b9f2ea212e8e"
EXPECTED_STAGE4B3D_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
SEEDS = [101, 202, 303, 404, 505]
OUTER_FOLDS = 5
TARGET_POSITIVE_PRIOR = 0.50

CORE_INPUTS = [
    Path("locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json"),
    Path("audits/stage4b3d_t4_5seed_v1/STAGE4B3D_INTEGRITY_REPORT.json"),
    Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv"),
    Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv"),
    Path("code/29_stage4b3c_nested_tabpfn26_v1.py"),
    Path("code/32_stage4b3d_t4_5seed_confirm_v1.py"),
    Path("code/40_attempt5_lock_t4_target_prior_v1.py"),
    Path("code/41_attempt5_t4_target_prior_decision_audit_v1.py"),
    Path("code/42_pack_attempt5_t4_target_prior_evidence.sh"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(obj: dict) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def index_hash(idx) -> str:
    import numpy as np
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def state_paths(root: Path) -> list[Path]:
    out: list[Path] = []
    for seed in SEEDS:
        stage = "stage4b3c_tabpfn26_v1" if seed in (101, 202, 303) else "stage4b3d_t4_5seed_v1"
        for fold in range(1, OUTER_FOLDS + 1):
            base = root / f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}"
            out.extend([base / "T4_STATE.json", base / "T4_STATE.npz"])
    return out


def load_stage4b3d_lock(root: Path) -> dict:
    path = root / CORE_INPUTS[0]
    if not path.is_file():
        raise FileNotFoundError(f"Missing authoritative Stage4B3D lock: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    stored = obj.get("execution_lock_sha256")
    body = dict(obj)
    body.pop("execution_lock_sha256", None)
    actual = canonical_hash(body)
    if stored != actual or stored != EXPECTED_STAGE4B3D_LOCK_SELF_HASH:
        raise RuntimeError(
            "Stage4B3D execution lock self-hash mismatch or unexpected authoritative lock. "
            f"stored={stored} actual={actual}"
        )
    if obj.get("dataset", {}).get("dataset_signature_sha256") != EXPECTED_STAGE4B3D_DATASET_SIGNATURE:
        raise RuntimeError("Stage4B3D dataset signature changed")
    if obj.get("survivor") != {"id": "T4", "k": 700, "representation": "Fusion2121", "sampling": "full"}:
        raise RuntimeError("Stage4B3D survivor is not the exact locked T4")
    return obj


def verify_integrity_report(root: Path) -> dict:
    path = root / CORE_INPUTS[1]
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage4B3D integrity report: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("status") != "PASS" or obj.get("protected_test_loaded") is not False:
        raise RuntimeError("Stage4B3D integrity report is not a clean PASS")
    if obj.get("combined_oof_records") != 35605 or obj.get("combined_outer_records") != 25:
        raise RuntimeError("Stage4B3D evidence cardinality changed")
    return obj


def build_lock(root: Path) -> dict:
    parent = load_stage4b3d_lock(root)
    verify_integrity_report(root)

    artifacts: dict[str, str] = {}
    for rel in CORE_INPUTS:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input/code file: {p}")
        artifacts[str(rel)] = sha256_file(p)

    # Bind all 25 historical inner-OOF states. These are the only score objects
    # from which the official D1 thresholds are allowed to be selected.
    states = state_paths(root)
    if len(states) != 50:
        raise AssertionError("Expected exactly 25 state JSON + 25 state NPZ files")
    for p in states:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required T4 state: {p}")
        artifacts[str(p.relative_to(root))] = sha256_file(p)

    lock = {
        "stage": "ATTEMPT5_T4_TARGET_PRIOR_DECISION_AUDIT",
        "version": "1.0",
        "status": "LOCKED_BEFORE_OFFICIAL_TARGET_PRIOR_AUDIT",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "parent": {
            "stage": "4B3D",
            "execution_lock_sha256": parent["execution_lock_sha256"],
            "dataset_signature_sha256": parent["dataset"]["dataset_signature_sha256"],
            "survivor": parent["survivor"],
            "seeds": SEEDS,
            "outer_folds_per_seed": OUTER_FOLDS,
            "expected_oof_records": 35605,
        },
        "comparison": {
            "D0": {
                "name": "historical_source_prevalence_mcc",
                "definition": "reuse the exact Stage4B3D historical fold threshold",
                "historical_grid": "0.05..0.95 inclusive step 0.005",
                "selection_data": "current outer-training partition inner OOF only",
            },
            "D1": {
                "name": "target_prior_mcc",
                "target_positive_prior": TARGET_POSITIVE_PRIOR,
                "selection_data": "same current outer-training partition inner OOF only",
                "candidate_thresholds": "all unique finite inner-OOF score boundaries plus one all-negative boundary above max",
                "objective": "maximize target-prior MCC computed from inner-OOF sensitivity and specificity",
                "tie_break": [
                    "higher target-prior MCC",
                    "threshold closer to 0.5",
                    "lower threshold",
                ],
            },
        },
        "promotion_rule": {
            "primary": "mean seed-level D1 minus D0 target-prior MCC must be > 0",
            "consistency": "D1 target-prior MCC must exceed D0 in at least 4 of 5 seed-level pooled OOF evaluations",
            "interpretation": "promotion changes only the balanced-target decision policy; it is not evidence of protected-test improvement",
        },
        "reporting": {
            "primary_threshold_dependent_metric": "target-prior MCC at target positive prior 0.50",
            "secondary": [
                "sensitivity", "specificity", "balanced_accuracy",
                "source-prevalence MCC", "precision", "NPV", "F1", "accuracy"
            ],
            "threshold_free_reference": ["AUROC", "AUPRC"],
            "probability_reference": ["Brier"],
            "uncertainty_note": "25 outer folds reuse the same 7,121 peptides across repeated seeds; fold-level intervals are descriptive, not independent-sample inference",
        },
        "forbidden": [
            "protected benchmark predictions or labels",
            "protected-test threshold optimization",
            "model retraining",
            "feature refitting",
            "calibration fitting",
            "new K search",
            "new TabPFN tuning",
            "new model-family search",
        ],
        "artifact_sha256": artifacts,
    }
    lock["execution_lock_sha256"] = canonical_hash(lock)
    return lock


def verify_existing(path: Path, expected: dict) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    stored = obj.get("execution_lock_sha256")
    body = dict(obj)
    body.pop("execution_lock_sha256", None)
    if stored != canonical_hash(body):
        raise RuntimeError("Existing Attempt5 decision lock has invalid self-hash")
    # Existing locks are immutable. We permit reuse only if the scientific body
    # (apart from creation time/self-hash) and every bound artifact hash matches.
    for key in ["stage", "version", "parent", "comparison", "promotion_rule", "reporting", "forbidden", "artifact_sha256"]:
        if obj.get(key) != expected.get(key):
            raise RuntimeError(
                f"Existing lock differs in '{key}'. Do not overwrite it. "
                "Version the protocol if a scientific change is required."
            )
    print(f"REUSE: existing immutable lock is valid: {path}")
    print(f"execution_lock_sha256={stored}")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    expected = build_lock(root)
    out = root / LOCK_REL
    if out.exists():
        verify_existing(out, expected)
        return 0

    atomic_json(out, expected)
    print("ATTEMPT5 T4 TARGET-PRIOR DECISION LOCK: CREATED")
    print(f"lock={out}")
    print(f"execution_lock_sha256={expected['execution_lock_sha256']}")
    print("Protected benchmark: NOT ACCESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
