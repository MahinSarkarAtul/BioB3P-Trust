#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_external_validation_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    c.self_test()
    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_self_hash(lock, "lock_payload_sha256")
    dep = c.load_deployment_lock(root)

    fa = c.read_json(c.require(root / c.FEATURE_AUDIT_REL))
    if fa.get("status") != "PASS" or fa.get("external_lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.StageError("External feature audit drift")
    if c.sha256_file(c.require(root / c.FUSION_REL)) != fa["feature_matrix_sha256"]:
        raise c.StageError("External feature matrix hash drift")

    bio, _, _, bundle = c.load_project(root)
    env = bio.check_env()
    ck = bio.find_v26_checkpoint()
    if c.sha256_file(ck) != c.d.EXPECTED_V26_SHA:
        raise c.StageError("V2.6 checkpoint drift")

    m = pd.read_csv(root / c.ANALYSIS_REL)
    X = np.load(root / c.FUSION_REL, mmap_mode="r")
    if X.shape != (len(m), 2121):
        raise c.StageError("External feature/manifest alignment drift")

    prep_aud = c.read_json(c.require(root / c.d.DEPLOY_PREP_AUDIT_REL))
    if prep_aud.get("status") != "PASS" or prep_aud.get("deployment_lock_payload_sha256") != dep["lock_payload_sha256"]:
        raise c.StageError("Deployment preprocessor audit drift")
    for seed in c.d.SEEDS:
        c.d.load_preprocessor(c.d.preprocessor_path(root, seed))

    print("ATTEMPT5 EXTERNAL PREDICTION PREFLIGHT: PASS")
    print(f"Analysis rows              : {len(m)}")
    print(f"STRICT primary             : {int((m.effective_tier == 'STRICT_PRIMARY').sum())}")
    print(f"Exploratory mismatch       : {int((m.effective_tier == 'EXPLORATORY_STRUCTURAL_MISMATCH').sum())}")
    print("Fusion2121                 : HASH-BOUND")
    print("Deployment preprocessors  : 5/5 VERIFIED")
    print(f"Deployment threshold       : {dep['deployment_decision_policy']['threshold']:.17g}")
    print(f"TabPFN                     : {env['versions']['tabpfn']} / V2.6 checkpoint VERIFIED")
    print("External tuning            : NONE")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
