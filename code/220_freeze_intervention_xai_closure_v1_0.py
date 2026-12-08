#!/usr/bin/env python3
from pathlib import Path
import argparse, json, sys
import attempt5_final_frozen_surrogate_common_v1_0 as C

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    census_path,census=C.load_census_summary(root)
    out=root/C.LOCK_REL
    obj={
        "version":"220.1",
        "status":"LOCKED",
        "classification":"INTERVENTION_XAI_CLOSED_HISTORICAL_STATE_NOT_RESTORABLE",
        "basis":{
            "census_path":str(census_path.relative_to(root)),
            "census_sha256":C.sha256_file(census_path),
            "census_classification":census.get("classification"),
            "folds_le_0_005":census.get("folds_le_0_005"),
            "folds_gt_0_005":census.get("folds_gt_0_005"),
            "d1_hard_mismatches_total":census.get("d1_hard_mismatches_total"),
            "worst_fold":census.get("worst_fold"),
        },
        "scientific_rule":{
            "fresh_refit_intervention_xai_primary_claims":False,
            "existing_seed101_fold1_intervention_outputs":"archive_exploratory_only",
            "frozen_predictive_results":"unchanged",
            "final_interpretability_route":"cross_fitted_surrogate_of_frozen_teacher_outputs",
            "surrogate_claim_semantics":"Explains a validated surrogate approximation to frozen T4 outputs; not the exact historical TabPFN object."
        },
        "protected_benchmark_accessed":False,
        "predictor_threshold_calibration_changed":False,
    }
    obj["payload_sha256"]=C.sha256_text(C.canonical_json(obj))
    if out.exists():
        old=json.loads(out.read_text())
        if old!=obj:
            raise C.FinalInterpError(f"Refusing to overwrite non-identical closure lock: {out}")
        print("ATTEMPT5 INTERVENTION-XAI CLOSURE LOCK: REUSE PASS")
    else:
        C.atomic_json(out,obj)
        print("ATTEMPT5 INTERVENTION-XAI CLOSURE LOCK: PASS")
    print(out)
    print("Fresh-refit intervention XAI primary claims : CLOSED")
    print("Frozen predictive results                  : UNCHANGED")
    print("Final interpretability route               : FROZEN-OUTPUT SURROGATE")
    print("Protected benchmark accessed               : FALSE")
    return 0
if __name__=="__main__":
    raise SystemExit(main())
