#!/usr/bin/env python3
"""BioB3P-RAIC v2 Stage-B aggregation-only technical hotfix v2.1.1.

Purpose
-------
Repair an execution-only naming mismatch in the v2.1.0 Stage-B aggregator:
fold audits store primary-delta keys as ``auprc_R1_minus_*`` / ``auroc_R1_minus_*``
while the locked aggregation code expects dataframe aliases prefixed by ``delta_``.

This hotfix:
- performs NO model fitting or inference;
- changes NO predictions, neighbors, metrics, thresholds, folds, seeds, or gates;
- hash-verifies the original locked v2.1.0 code and all five finalized fold artifacts;
- injects the four missing dataframe aliases in memory only;
- calls the original locked aggregate() implementation to generate the report/tables/figures;
- records a self-hashed technical amendment.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

EXPECTED_STAGEB_LOCK_PAYLOAD = "b2a0f046e8ce31265a763ece3b55b20c917be830cf1b1f1d14c772c8c391fbb6"
EXPECTED_ORIGINAL_RUNNER_SHA256 = "49117332c09fff62acd5bfee3d63b40d518cb988c99b0d2d5ac8339fa2999dd6"
ORIGINAL_RUNNER_REL = Path("code/162_attempt5_raic_stageB_controls_v2.py")
AMENDMENT_REL = Path("locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_TECHNICAL_AMENDMENT_v2.1.1.json")

ALIASES = {
    "delta_auprc_R1_minus_NATURAL": "auprc_R1_minus_NATURAL",
    "delta_auroc_R1_minus_NATURAL": "auroc_R1_minus_NATURAL",
    "delta_auprc_R1_minus_KNN": "auprc_R1_minus_KNN",
    "delta_auroc_R1_minus_KNN": "auroc_R1_minus_KNN",
}


def _load_original(root: Path):
    code_dir = root / "code"
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    p = root / ORIGINAL_RUNNER_REL
    if not p.is_file():
        raise RuntimeError(f"Missing original Stage-B runner: {p}")
    spec = importlib.util.spec_from_file_location("raic_stageb_locked_v210", p)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load original Stage-B runner")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _make_amendment(m, root: Path, lock: dict, fold_audits: list[dict]) -> dict:
    obj = {
        "stage": "attempt5_raic_v2_stageB_technical_amendment",
        "version": "2.1.1",
        "status": "TECHNICAL_AGGREGATION_HOTFIX_ONLY",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protected_benchmark_accessed": False,
        "stageB_lock_payload_sha256": lock["lock_payload_sha256"],
        "original_runner": {
            "path": str(ORIGINAL_RUNNER_REL),
            "sha256": m.V.sha256_file(root / ORIGINAL_RUNNER_REL),
            "expected_sha256": EXPECTED_ORIGINAL_RUNNER_SHA256,
        },
        "bug": {
            "type": "aggregation_column_alias_mismatch",
            "fold_audit_keys": [
                "auprc_R1_minus_NATURAL", "auroc_R1_minus_NATURAL",
                "auprc_R1_minus_KNN", "auroc_R1_minus_KNN",
            ],
            "aggregator_expected_keys": list(ALIASES.keys()),
            "failure_point": "stageb_decision() after all five finalized folds",
        },
        "repair": "Inject exact delta_* aliases into in-memory copies of already-finalized fold audits, then call the original locked aggregate() implementation.",
        "scientific_settings_changed": False,
        "new_training": False,
        "new_inference": False,
        "predictions_changed": False,
        "retrieval_changed": False,
        "metrics_changed": False,
        "gate_changed": False,
        "threshold_changed": False,
        "fold_audit_payload_sha256": [a["audit_payload_sha256"] for a in fold_audits],
    }
    obj["amendment_payload_sha256"] = m.V.canonical_hash(obj)
    return obj


def _write_amendment(m, root: Path, obj: dict) -> None:
    p = root / AMENDMENT_REL
    if p.exists():
        old = m.V.verify_self_hashed_json(p, "amendment_payload_sha256")
        # Technical amendment is immutable once created. Ignore timestamp drift from a rerun.
        for key in [
            "status", "protected_benchmark_accessed", "stageB_lock_payload_sha256",
            "scientific_settings_changed", "new_training", "new_inference",
            "predictions_changed", "retrieval_changed", "metrics_changed",
            "gate_changed", "threshold_changed",
        ]:
            if old.get(key) != obj.get(key):
                raise m.V.V2Error(f"Existing technical amendment drift: {key}")
        return
    m.V.atomic_json(p, obj)


def _self_test() -> None:
    pd = {
        "auprc_R1_minus_NATURAL": -0.03,
        "auroc_R1_minus_NATURAL": -0.01,
        "auprc_R1_minus_KNN": 0.02,
        "auroc_R1_minus_KNN": 0.01,
    }
    out = dict(pd)
    for alias, source in ALIASES.items():
        out[alias] = out[source]
    assert out["delta_auprc_R1_minus_NATURAL"] == -0.03
    assert out["delta_auroc_R1_minus_KNN"] == 0.01
    print("ATTEMPT5 RAIC V2 STAGEB AGGREGATION HOTFIX SELF-TEST: PASS")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return 0

    root = args.root.expanduser().resolve()
    m = _load_original(root)

    got_runner_sha = m.V.sha256_file(root / ORIGINAL_RUNNER_REL)
    if got_runner_sha != EXPECTED_ORIGINAL_RUNNER_SHA256:
        raise m.V.V2Error(
            "Original Stage-B runner hash mismatch; refusing technical hotfix. "
            f"got={got_runner_sha} expected={EXPECTED_ORIGINAL_RUNNER_SHA256}"
        )

    lock = m.load_stageb_lock(root)
    if lock.get("lock_payload_sha256") != EXPECTED_STAGEB_LOCK_PAYLOAD:
        raise m.V.V2Error(
            "Unexpected Stage-B lock payload; refusing technical hotfix. "
            f"got={lock.get('lock_payload_sha256')} expected={EXPECTED_STAGEB_LOCK_PAYLOAD}"
        )
    if lock.get("protected_benchmark_accessed") is not False:
        raise m.V.V2Error("Protected-data boundary drift")

    original_verify = m.verify_existing_fold
    finalized = []
    for fold in range(1, 6):
        a = original_verify(root, lock, fold)
        if a is None:
            raise m.V.V2Error(f"Missing finalized Stage-B fold {fold}; hotfix will not run inference")
        if a.get("protected_benchmark_accessed") is not False:
            raise m.V.V2Error(f"Protected-data boundary drift in fold {fold}")
        pd = a.get("primary_deltas", {})
        missing = [src for src in ALIASES.values() if src not in pd]
        if missing:
            raise m.V.V2Error(f"Fold {fold} missing locked primary-delta keys: {missing}")
        finalized.append(a)

    amendment = _make_amendment(m, root, lock, finalized)
    _write_amendment(m, root, amendment)

    def verify_with_aliases(root_: Path, lock_: dict, fold_: int):
        a = original_verify(root_, lock_, fold_)
        if a is None:
            return None
        b = copy.deepcopy(a)
        pd = dict(b["primary_deltas"])
        for alias, source in ALIASES.items():
            pd[alias] = float(pd[source])
        b["primary_deltas"] = pd
        return b

    # In-memory compatibility shim only. No locked file or fold artifact is edited.
    m.verify_existing_fold = verify_with_aliases
    report = m.aggregate(root, lock, None)

    print("=" * 100)
    print("ATTEMPT5 RAIC V2 STAGE B AGGREGATION HOTFIX: PASS")
    print("Scientific settings changed: FALSE")
    print("New training/inference: FALSE/FALSE")
    print("Protected benchmark accessed: FALSE")
    print("Technical amendment:", root / AMENDMENT_REL)
    print("Report:", root / m.REPORT_DIR / "ATTEMPT5_RAIC_STAGEB_SEED101_REPORT.json")
    d = report["decision"]
    print("DECISION:", d["decision"])
    print("mean ΔAUPRC RAIC-NATURAL:", d["mean_delta_auprc_R1_minus_NATURAL"])
    print("mean ΔAUROC RAIC-NATURAL:", d["mean_delta_auroc_R1_minus_NATURAL"])
    print("RAIC AUPRC wins vs NATURAL:", d["R1_AUPRC_wins_vs_NATURAL"], "/ 5")
    print("mean ΔAUPRC RAIC-kNN:", d["mean_delta_auprc_R1_minus_KNN"])
    print("mean ΔAUROC RAIC-kNN:", d["mean_delta_auroc_R1_minus_KNN"])
    print("RAIC AUPRC wins vs kNN:", d["R1_AUPRC_wins_vs_KNN"], "/ 5")
    print("STOP HERE. Review the repaired aggregation outputs before any new scientific stage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
