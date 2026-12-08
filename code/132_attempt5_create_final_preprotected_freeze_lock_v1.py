#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import attempt5_final_protected_common_v1 as c

EXTERNAL_CLOSURE_REL = Path(
    "audits/attempt5_external_experimental_panel_v1/"
    "ATTEMPT5_EXTERNAL_NO_STRICT_PANEL_CLOSURE_v1.0.json"
)
EXPLANATION_CANDIDATES = [
    Path("audits/attempt5_explanation_stability_v1/ATTEMPT5_EXPLANATION_RUNTIME_SCOPE_AMENDMENT_v1.0.json"),
    Path("audits/attempt5_explanation_stability_v1/ATTEMPT5_EXPLANATION_FASTCLOSURE_AUDIT.json"),
]
SIMILARITY_DIR = Path("audits/attempt5_similarity_robustness_v1")
UNCERTAINTY_DIR = Path("audits/attempt5_final_anchor_uncertainty_v1")
RELIABILITY_DIR = Path("audits/attempt5_final_anchor_reliability_v1")

def add_tree(root: Path, rel_dir: Path, out: dict):
    p = root / rel_dir
    if not p.exists():
        return
    for f in sorted(p.rglob("*")):
        if f.is_file():
            out[str(f.relative_to(root))] = c.sha256_file(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    c.assert_no_protected_result(root)

    preflight_path = c.require(root / c.FINAL_PREFLIGHT_REL, "final preprotected preflight")
    pf = c.read_json(preflight_path)
    if pf.get("status") != "PASS":
        raise c.FinalError("Final preprotected preflight is not PASS")
    if pf.get("protected_prediction_exists") is not False:
        raise c.FinalError("Preflight says protected prediction exists")
    if pf.get("protected_benchmark_accessed_by_this_preflight") is not False:
        raise c.FinalError("Preflight accessed protected benchmark")

    dep, bio, bundle, env, ck, prep_aud_path, prep_paths = c.deployment_contract(root)

    bound = {}
    # Deployment execution authority.
    for p in [
        root / c.d.DEPLOY_LOCK_REL,
        prep_aud_path,
        root / EXTERNAL_CLOSURE_REL,
        preflight_path,
    ] + prep_paths:
        p = c.require(p)
        bound[str(p.relative_to(root))] = c.sha256_file(p)

    # Bind every already-existing Attempt5 audit/lock/report artifact.
    # Protected test files are intentionally NOT read or hashed here.
    for top in ("locks", "audits", "reports"):
        droot = root / top
        if not droot.exists():
            continue
        for f in sorted(droot.rglob("*")):
            if not f.is_file():
                continue
            rel = str(f.relative_to(root))
            low = rel.lower()
            if "attempt5" not in low:
                continue
            if "protected_85x85_once" in low:
                continue
            # Avoid self-reference: current final lock itself not yet part of bound.
            if rel == str(c.FINAL_LOCK_REL):
                continue
            bound[rel] = c.sha256_file(f)

    # Bind the protected runner code before any protected access.
    runner_hashes = {}
    for rel in c.RUNNER_FILES:
        p = c.require(root / rel, rel)
        h = c.sha256_file(p)
        bound[rel] = h
        runner_hashes[rel] = h

    lock = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "FINAL_PREPROTECTED_FREEZE_LOCKED",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scientific_identity": "BioB3P-Trust frozen deployment evaluation on the released B3BPFN 85+85 protected benchmark.",
        "development_contract": {
            "rows": int(len(bundle.y)),
            "positive": int(bundle.y.sum()),
            "negative": int((bundle.y == 0).sum()),
            "fusion_representation": "RichRep841 + ESM2-650M masked-sum = Fusion2121",
            "selection": "five full-development MI top-700 deployment preprocessors, one per seed",
            "classifier": "TabPFN V2.6 current-environment matched T4/M0 deployment refit",
            "seeds": c.SEEDS,
            "probability_aggregation": "arithmetic mean of five raw seed probabilities",
        },
        "deployment_policy": {
            "deployment_lock_payload_sha256": dep["lock_payload_sha256"],
            "threshold": float(dep["deployment_decision_policy"]["threshold"]),
            "threshold_hex": float(dep["deployment_decision_policy"]["threshold"]).hex(),
            "calibration": "NONE_RETAIN_RAW_T4_PROBABILITY",
            "tabpfn_checkpoint_path_at_lock": str(ck),
            "tabpfn_checkpoint_sha256": c.sha256_file(ck),
        },
        "protected_test_contract": {
            "positive_file": str(c.TEST_POS_REL),
            "negative_file": str(c.TEST_NEG_REL),
            "expected_positive": c.EXPECTED_TEST_POS,
            "expected_negative": c.EXPECTED_TEST_NEG,
            "expected_total": c.EXPECTED_TEST_POS + c.EXPECTED_TEST_NEG,
            "integrity_checks_before_prediction": [
                "85 positive and 85 negative records",
                "all canonical 20-aa sequences and length 5-50",
                "unique protected sequences",
                "zero exact overlap with B-PRIMARY development",
                "agreement with released split_manifest.csv",
            ],
            "predictive_opening_count": "ONE",
            "threshold_refitting_on_protected": False,
            "model_selection_on_protected": False,
            "feature_selection_on_protected": False,
            "calibration_on_protected": False,
            "post_result_model_change": False,
        },
        "official_development_anchor": {
            "name": "T4+D1",
            "target_prior": 0.50,
            "target_mcc": 0.707366763669491,
            "target_mcc_sd": 0.039325932873651,
            "note": "Development target-prior anchor; not the protected benchmark result.",
        },
        "published_direct_comparator_reference": {
            "name": "B3BPFN",
            "same_released_85_plus_85_split": True,
            "reported_mcc": 0.8127,
            "reported_auroc": 0.9460,
            "reported_sensitivity": 0.9294,
            "reported_specificity": 0.8824,
            "use": "contextual direct benchmark comparison after protected opening; no tuning against these values",
        },
        "closed_stage_rules": {
            "performance_candidate_search": "CLOSED_PERMANENTLY",
            "reliability": "CLOSED",
            "uncertainty": "CLOSED",
            "similarity_robustness": "CLOSED",
            "cpp_hard_negative_challenge": "CLOSED",
            "explanation_stability": "CLOSED_MI700_ONLY_GROUP_PERMUTATION_WITHDRAWN",
            "external_validation": "CLOSED_NO_STRICT_PANEL_NO_PREDICTION",
        },
        "protected_runner_code_sha256": runner_hashes,
        "bound_artifact_sha256": bound,
        "protected_benchmark_accessed_during_lock_creation": False,
        "model_change_after_lock_allowed": False,
    }
    lock["lock_payload_sha256"] = c.canonical_hash(lock)

    out = root / c.FINAL_LOCK_REL
    if out.exists():
        old = c.read_json(out)
        c.verify_self_hash(old, "lock_payload_sha256")
        if old["protected_runner_code_sha256"] != runner_hashes:
            raise c.FinalError("Existing final lock runner-code hashes differ")
        print("ATTEMPT5 FINAL PRE-PROTECTED FREEZE LOCK: REUSE VERIFIED")
        print(f"Lock payload SHA256        : {old['lock_payload_sha256']}")
        return

    c.atomic_json(out, lock)

    print("ATTEMPT5 FINAL PRE-PROTECTED FREEZE LOCK: CREATED")
    print(f"Lock payload SHA256        : {lock['lock_payload_sha256']}")
    print(f"Bound artifacts            : {len(bound)}")
    print("Deployment seeds           : 101,202,303,404,505")
    print(f"Frozen threshold           : {lock['deployment_policy']['threshold']:.17g}")
    print(f"Threshold hex              : {lock['deployment_policy']['threshold_hex']}")
    print("Protected runner code      : BOUND")
    print("All model/search changes   : FORBIDDEN AFTER THIS LOCK")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
