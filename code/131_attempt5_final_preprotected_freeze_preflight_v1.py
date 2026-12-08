#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import json
import attempt5_final_protected_common_v1 as c

EXTERNAL_CLOSURE_REL = Path(
    "audits/attempt5_external_experimental_panel_v1/"
    "ATTEMPT5_EXTERNAL_NO_STRICT_PANEL_CLOSURE_v1.0.json"
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    c.assert_no_protected_result(root)

    dep, bio, bundle, env, ck, prep_aud_path, prep_paths = c.deployment_contract(root)

    ext_path = c.require(root / EXTERNAL_CLOSURE_REL, "external no-strict-panel closure")
    ext = c.read_json(ext_path)
    c.verify_self_hash(ext, "closure_payload_sha256")
    if ext.get("status") != "CLOSED_WITHOUT_EXTERNAL_PREDICTION":
        raise c.FinalError("External route not properly closed")
    if ext.get("strict_primary_rows") != 0:
        raise c.FinalError("External closure strict-primary count drift")
    if ext.get("external_prediction_performed") is not False:
        raise c.FinalError("External prediction was performed")
    if ext.get("deployment_anchor_changed") is not False:
        raise c.FinalError("External stage changed deployment anchor")
    if ext.get("protected_benchmark_accessed") is not False:
        raise c.FinalError("External closure says protected benchmark was accessed")

    runner_hashes = {}
    for rel in c.RUNNER_FILES:
        p = c.require(root / rel, rel)
        runner_hashes[rel] = c.sha256_file(p)

    preflight = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "development_rows": int(len(bundle.y)),
        "development_positive": int(bundle.y.sum()),
        "development_negative": int((bundle.y == 0).sum()),
        "deployment_lock_payload_sha256": dep["lock_payload_sha256"],
        "deployment_threshold": float(dep["deployment_decision_policy"]["threshold"]),
        "deployment_threshold_hex": float(dep["deployment_decision_policy"]["threshold"]).hex(),
        "tabpfn_checkpoint_path": str(ck),
        "tabpfn_checkpoint_sha256": c.sha256_file(ck),
        "deployment_preprocessor_audit_sha256": c.sha256_file(prep_aud_path),
        "deployment_preprocessor_sha256": {
            str(p.relative_to(root)): c.sha256_file(p) for p in prep_paths
        },
        "protected_runner_code_sha256": runner_hashes,
        "external_closure_sha256": c.sha256_file(ext_path),
        "runtime_versions": env.get("versions", env),
        "performance_candidate_search": "CLOSED",
        "external_validation_route": "CLOSED_NO_STRICT_PANEL_NO_PREDICTION",
        "model_change_allowed": False,
        "feature_change_allowed": False,
        "threshold_change_allowed": False,
        "calibration_change_allowed": False,
        "protected_prediction_exists": False,
        "protected_benchmark_accessed_by_this_preflight": False,
    }
    c.atomic_json(root / c.FINAL_PREFLIGHT_REL, preflight)

    print("ATTEMPT5 FINAL PRE-PROTECTED FREEZE PREFLIGHT: PASS")
    print(f"Development rows           : {len(bundle.y)}")
    print(f"Development class counts   : pos={int(bundle.y.sum())} neg={int((bundle.y==0).sum())}")
    print(f"Deployment lock            : {dep['lock_payload_sha256']}")
    print(f"Deployment threshold       : {float(dep['deployment_decision_policy']['threshold']):.17g}")
    print(f"Threshold hex              : {float(dep['deployment_decision_policy']['threshold']).hex()}")
    print(f"TabPFN checkpoint SHA      : {c.sha256_file(ck)}")
    print("Deployment preprocessors  : 5/5 VERIFIED")
    print("Protected runner code      : HASHED BEFORE TEST ACCESS")
    print("Performance search         : CLOSED")
    print("External route             : CLOSED / NO STRICT PANEL")
    print("Protected predictions      : DO NOT EXIST")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
