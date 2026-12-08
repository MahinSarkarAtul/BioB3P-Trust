#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage5a_common_v1 import ensure_dirs, sha256_file
import stage5a3_exact_control_runtime_v1_1 as rt

REVISION = "1.1"


def hash_scientific_artifacts(root: Path):
    rows = []
    if not root.exists():
        return rows
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".json", ".npz", ".csv"}:
            continue
        rows.append({
            "relative_path": str(p.relative_to(rt.RESULTS)),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--close", action="store_true", help="Create immutable early-termination snapshot for Stage 5A-2 v1.1")
    args = ap.parse_args()
    if not args.close:
        raise SystemExit("Use --close")

    ensure_dirs(); rt.ensure_runtime_dirs()
    if rt.STAGE5A2_EARLY_CLOSE_LOCK.exists():
        existing = rt.read_json(rt.STAGE5A2_EARLY_CLOSE_LOCK)
        print("Stage 5A-2 early-termination snapshot already exists and is immutable:")
        print(rt.STAGE5A2_EARLY_CLOSE_LOCK)
        print(json.dumps({k: existing.get(k) for k in ["status", "completed_outer_result_files", "protected_test_loaded"]}, indent=2))
        return 0

    if not rt.STAGE5A2_EXECUTION_LOCK.exists():
        raise RuntimeError(f"Missing Stage 5A-2 execution lock: {rt.STAGE5A2_EXECUTION_LOCK}")
    if rt.STAGE5A2_CONFIRMATION_LOCK.exists():
        raise RuntimeError("A Stage 5A-2 confirmation lock already exists. Do not relabel a confirmed stage as early-terminated.")

    execution_lock = rt.read_json(rt.STAGE5A2_EXECUTION_LOCK)
    if execution_lock.get("protected_test_loaded") is not False:
        raise RuntimeError("Stage 5A-2 execution lock does not explicitly record protected_test_loaded=False")

    code_root = Path.home() / "BioB3P_Trust" / "code"
    code_paths = {
        "runner_sha256": code_root / "46_stage5a_peft_gate_v1.py",
        "runtime_sha256": code_root / "stage5a_peft_runtime_v1_1.py",
        "common_sha256": code_root / "stage5a_common_v1.py",
    }
    for key, p in code_paths.items():
        if not p.exists():
            raise RuntimeError(f"Required Stage 5A-2 code missing for provenance audit: {p}")
        got = sha256_file(p)
        expected = execution_lock.get(key)
        if not expected:
            raise RuntimeError(f"Stage 5A-2 execution lock is missing source hash field {key}")
        if got != expected:
            raise RuntimeError(f"Stage 5A-2 source drift for {key}: current={got} locked={expected}")

    # Also prove the local ESM2 weights still match the execution lock and the known project hashes.
    locked_weights = execution_lock.get("model_weight_sha256", {})
    for b in ["E2_150", "E2_650"]:
        local = rt.local_weight_sha256(b)["sha256"]
        if locked_weights.get(b) != local:
            raise RuntimeError(f"Stage 5A-2 execution lock model-weight drift for {b}")

    execution_lock_sha = sha256_file(rt.STAGE5A2_EXECUTION_LOCK)
    task_artifacts = hash_scientific_artifacts(rt.STAGE5A2_TASK_DIR)
    inner_artifacts = hash_scientific_artifacts(rt.STAGE5A2_INNER_DIR)
    completed_items = [
        x for x in task_artifacts
        if x["relative_path"].endswith(".json") and "_OUTER_TRAIN_HISTORY" not in x["relative_path"]
    ]
    if not completed_items:
        raise RuntimeError("No completed Stage 5A-2 scientific task JSON files found; refusing an empty closure snapshot.")

    # Every completed result must belong to the exact locked screen and must explicitly
    # attest that the protected test was not loaded.
    allowed_keys = {str(x["key"]) for x in execution_lock.get("branches", [])}
    bad = []
    result_index = []
    for item in completed_items:
        p = rt.RESULTS / item["relative_path"]
        d = rt.read_json(p)
        issues = []
        if d.get("execution_lock_sha256") != execution_lock_sha:
            issues.append("execution_lock_sha256")
        if d.get("protected_test_loaded") is not False:
            issues.append("protected_test_loaded")
        if d.get("mode") != "screen":
            issues.append("mode")
        if int(d.get("seed", -1)) != 101:
            issues.append("seed")
        if str(d.get("configuration_key")) not in allowed_keys:
            issues.append("configuration_key")
        if int(d.get("fold", -1)) not in range(1, 6):
            issues.append("fold")
        if issues:
            bad.append({"path": str(p), "issues": issues})
        result_index.append({
            "relative_path": item["relative_path"],
            "configuration_key": d.get("configuration_key"),
            "backbone": d.get("backbone"),
            "rank": d.get("rank"),
            "depth": d.get("depth"),
            "seed": d.get("seed"),
            "fold": d.get("fold"),
            "mcc": d.get("mcc"),
            "auprc": d.get("auprc"),
            "auroc": d.get("auroc"),
            "protected_test_loaded": d.get("protected_test_loaded"),
            "sha256": item["sha256"],
        })
    if bad:
        raise RuntimeError(f"Cannot close Stage 5A-2 because completed result provenance failed: {bad}")

    obj = {
        "stage": "5A-2",
        "snapshot_revision": REVISION,
        "status": "EARLY_TERMINATED_DEVELOPMENT_EXPERIMENT",
        "reason_code": "POST_LOCK_PROTOCOL_ATTRIBUTION_AUDIT_AFTER_CONSISTENT_UNFAVORABLE_INTERIM_BEHAVIOR",
        "statement": (
            "Stage 5A-2 v1.1 was stopped before completing the predeclared 40-evaluation factorial. "
            "It must never be reported as a completed factorial or used to select a PEFT winner."
        ),
        "execution_lock_sha256": execution_lock_sha,
        "scientific_spec_sha256": execution_lock.get("scientific_spec_sha256"),
        "runner_sha256": sha256_file(code_paths["runner_sha256"]),
        "runtime_sha256": sha256_file(code_paths["runtime_sha256"]),
        "common_sha256": sha256_file(code_paths["common_sha256"]),
        "model_weight_sha256": {b: rt.local_weight_sha256(b)["sha256"] for b in ["E2_150", "E2_650"]},
        "completed_outer_result_files": len(completed_items),
        "completed_result_index": result_index,
        "task_scientific_artifacts": task_artifacts,
        "inner_scientific_artifacts": inner_artifacts,
        "confirmation_lock_present": False,
        "protected_test_loaded": False,
    }
    rt.atomic_json(rt.STAGE5A2_EARLY_CLOSE_LOCK, obj)

    print("=" * 110)
    print("STAGE 5A-2 v1.1 EARLY-TERMINATION SNAPSHOT: PASS")
    print("=" * 110)
    print("Completed outer-result JSON files:", len(completed_items))
    print("All completed results bind the locked source code + execution lock: PASS")
    print("Snapshot:", rt.STAGE5A2_EARLY_CLOSE_LOCK)
    print("SHA256  :", sha256_file(rt.STAGE5A2_EARLY_CLOSE_LOCK))
    print("Protected test: NOT LOADED / SEALED")
    print("NEXT: python code/49_stage5a3_exact_nolora_control_v1_1.py --preflight-only --offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
