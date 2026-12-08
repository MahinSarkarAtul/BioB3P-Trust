#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from stage5a_common_v1 import CACHE, ensure_dirs, sha256_file
import stage5a3_exact_control_runtime_v1_1 as rt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lock", action="store_true"); args = ap.parse_args()
    if not args.lock:
        raise SystemExit("Use --lock only after 49 --preflight-only and --pilot-only both PASS")
    ensure_dirs(); rt.ensure_runtime_dirs()

    if rt.EXECUTION_LOCK.exists():
        raise RuntimeError(f"Stage 5A-3 execution lock already exists: {rt.EXECUTION_LOCK}")
    if not rt.STAGE5A2_EARLY_CLOSE_LOCK.exists():
        raise RuntimeError("Missing Stage 5A-2 early-termination snapshot")
    if rt.STAGE5A2_CONFIRMATION_LOCK.exists():
        raise RuntimeError("Stage 5A-2 confirmation lock exists; inconsistent state")
    if not rt.PREFLIGHT_AUDIT.exists() or not rt.PILOT_AUDIT.exists():
        raise RuntimeError("Missing Stage 5A-3 preflight/pilot audit")

    # Scientific results are forbidden before the execution lock.
    premature = list(rt.TASK_DIR.glob("*.json")) + list(rt.TASK_DIR.glob("*.npz")) + list(rt.INNER_DIR.glob("**/THRESHOLD.json"))
    if premature:
        raise RuntimeError(f"Stage 5A-3 scientific results exist before lock: {premature[:5]}")

    pf = rt.read_json(rt.PREFLIGHT_AUDIT); pi = rt.read_json(rt.PILOT_AUDIT)
    if pf.get("status") != "PASS" or pi.get("status") != "PASS":
        raise RuntimeError("Preflight/pilot not PASS")
    if pf.get("protected_test_loaded") is not False or pi.get("protected_test_loaded") is not False:
        raise RuntimeError("Preflight/pilot protected-test audit failed")
    if pi.get("true_labels_used") is not False or pi.get("label_dependent_operations") is not False:
        raise RuntimeError("Pilot is not label-blind")
    if pi.get("backbone_trainable_parameters") != 0 or pi.get("optimizer_exactly_head_only") is not True:
        raise RuntimeError("Pilot did not prove exact frozen-backbone/head-only optimization")

    code_root = Path.home() / "BioB3P_Trust" / "code"
    runner = code_root / "49_stage5a3_exact_nolora_control_v1_1.py"
    runtime = code_root / "stage5a3_exact_control_runtime_v1_1.py"
    common = code_root / "stage5a_common_v1.py"
    locker = Path(__file__).resolve()
    reporter = code_root / "51_stage5a3_protocol_attribution_report_v1_1.py"
    for p in [runner, runtime, common, locker, reporter]:
        if not p.exists(): raise RuntimeError(f"Required code missing: {p}")
    current = {
        "runner_sha256": sha256_file(runner),
        "runtime_sha256": sha256_file(runtime),
        "common_sha256": sha256_file(common),
        "locker_sha256": sha256_file(locker),
        "reporter_sha256": sha256_file(reporter),
    }
    if current["common_sha256"] != rt.EXPECTED_COMMON_SHA256:
        raise RuntimeError("Historical common helper SHA drift")

    for name, a in [("preflight", pf), ("pilot", pi)]:
        if a.get("scientific_spec_sha256") != rt.scientific_spec_sha256():
            raise RuntimeError(f"{name} scientific spec drift")
        for k in ["runner_sha256", "runtime_sha256", "common_sha256"]:
            if a.get(k) != current[k]:
                raise RuntimeError(f"{name} code hash drift: {k}")
    if pi.get("preflight_audit_sha256") != sha256_file(rt.PREFLIGHT_AUDIT):
        raise RuntimeError("Pilot does not bind current preflight")
    if pf.get("prelock_spec_sha256") != sha256_file(rt.PRELOCK_SPEC):
        raise RuntimeError("Preflight does not bind current prelock")

    stage5a1 = rt.validate_stage5a1_evidence()
    early = rt.read_json(rt.STAGE5A2_EARLY_CLOSE_LOCK)
    if early.get("execution_lock_sha256") != sha256_file(rt.STAGE5A2_EXECUTION_LOCK):
        raise RuntimeError("Early-termination snapshot no longer binds Stage 5A-2 execution lock")

    weights = {}
    for b in rt.SCIENTIFIC_SPEC["backbones"]:
        weights[b] = rt.local_weight_sha256(b)["sha256"]
        if pf.get("model_weights", {}).get(b, {}).get("sha256") != weights[b]:
            raise RuntimeError(f"Preflight model-weight drift: {b}")

    obj = {
        "stage": "5A-3",
        "lock_version": rt.LOCK_VERSION,
        "status": "LOCKED",
        "purpose": "exact live no-LoRA control for Stage5A2-v1.1 protocol attribution; not a model-selection screen",
        "scientific_spec": rt.SCIENTIFIC_SPEC,
        "scientific_spec_sha256": rt.scientific_spec_sha256(),
        "stage5a2_early_snapshot_sha256": sha256_file(rt.STAGE5A2_EARLY_CLOSE_LOCK),
        "stage5a2_execution_lock_sha256": sha256_file(rt.STAGE5A2_EXECUTION_LOCK),
        "stage5a1_lock_sha256": stage5a1["stage5a1_lock_sha256"],
        "stage5a1_outer_sha256": stage5a1["stage5a1_outer_sha256"],
        "dev_manifest_sha256": sha256_file(CACHE / "DEV_MANIFEST.csv"),
        "model_weight_sha256": weights,
        "prelock_spec_sha256": sha256_file(rt.PRELOCK_SPEC),
        "preflight_audit_sha256": sha256_file(rt.PREFLIGHT_AUDIT),
        "pilot_audit_sha256": sha256_file(rt.PILOT_AUDIT),
        **current,
        "requested_outer_evaluations": 10,
        "base_trainable_parameters": 0,
        "protected_test_loaded": False,
    }
    rt.atomic_json(rt.EXECUTION_LOCK, obj)
    print("=" * 116); print("STAGE 5A-3 EXACT NO-LORA CONTROL EXECUTION LOCK: PASS"); print("=" * 116)
    print("Backbones          : E2_150, E2_650")
    print("Seed/folds         : 101 × 5")
    print("Backbone trainable : 0 parameters")
    print("Protocol           : exact Stage5A2-v1.1 live model/head/loss/splits/early-stop/threshold, LoRA absent")
    print("Lock               :", rt.EXECUTION_LOCK)
    print("Lock SHA256        :", sha256_file(rt.EXECUTION_LOCK))
    print("Protected test     : NOT LOADED / SEALED")
    print("NEXT: python code/49_stage5a3_exact_nolora_control_v1_1.py --run --offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
