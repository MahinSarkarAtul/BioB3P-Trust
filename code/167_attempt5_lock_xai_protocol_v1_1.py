#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_xai_common_v1_1 as C

CODE_RELS=[
 "code/attempt5_xai_common_v1_1.py",
 "code/167_attempt5_lock_xai_protocol_v1_1.py",
 "code/168_attempt5_xai_primary_crossfitted_v1_1.py",
 "code/169_attempt5_xai_primary_analyze_q1_v1_1.py",
 "code/170_attempt5_freeze_xai_primary_conclusions_v1_1.py",
 "code/171_attempt5_xai_protected_confirmatory_v1_1.py",
 "code/172_attempt5_xai_final_q1_v1_1.py",
 "code/173_pack_attempt5_xai_evidence_v1_1.sh",
]
DIRECT_INPUTS=[
 C.BIO_COMMON_REL,C.DEPLOY_COMMON_REL,C.FINAL_COMMON_REL,C.CLOSURE_LOCK_REL,C.CLOSURE_AUDIT_REL,
 C.FINAL_LOCK_REL,C.TARGET_LOCK_REL,C.TARGET_AUDIT_REL,C.TARGET_PAIRED_REL,C.T4_OOF_REL,
 C.SIM_SUPPORT_REL,C.RICH_NAMES_REL,C.RICH_MATRIX_REL,C.ESM_MATRIX_REL,C.FUSION_NAMES_REL,C.FUSION_REPORT_REL,C.FUSION_BUILDER_REL,C.MANIFEST_REL,
]

def build_lock(root:Path)->dict:
    C.ensure_no_scientific_outputs_before_lock(root)
    closure=C.load_closure(root)
    bio,bundle,env,ck=C.load_bio(root)
    C.validate_similarity_support(root)
    fmap=C.verify_feature_semantics(root,bundle)
    semantic_checks=dict(fmap.attrs.get("semantic_checks",{}))
    m=bundle.manifest.copy()
    if len(m)!=C.EXPECTED_ROWS or int(m.label.sum())!=C.EXPECTED_POS:raise C.XAIError("Development universe drift")

    primary=C.select_hash_cohort(m,C.PRIMARY_N_POS,C.PRIMARY_N_NEG,"biob3p-xai-v1.1-primary")
    donor=C.select_hash_cohort(primary,C.DONOR_N_POS,C.DONOR_N_NEG,"biob3p-xai-v1.1-donor")
    shap=C.select_hash_cohort(donor,C.SHAPLEY_N_POS,C.SHAPLEY_N_NEG,"biob3p-xai-v1.1-shapley")
    C.atomic_csv(root/C.PRIMARY_COHORT_REL,primary)
    C.atomic_csv(root/C.DONOR_COHORT_REL,donor)
    C.atomic_csv(root/C.SHAPLEY_COHORT_REL,shap)
    C.atomic_csv(root/C.GROUP_MAP_REL,fmap)

    input_hashes={str(rel):C.sha256_file(C.require(root/rel,str(rel))) for rel in DIRECT_INPUTS}
    input_hashes[str(bundle.fusion_path.relative_to(root))]=C.sha256_file(bundle.fusion_path)
    input_hashes[str(C.PRIMARY_COHORT_REL)]=C.sha256_file(root/C.PRIMARY_COHORT_REL)
    input_hashes[str(C.DONOR_COHORT_REL)]=C.sha256_file(root/C.DONOR_COHORT_REL)
    input_hashes[str(C.SHAPLEY_COHORT_REL)]=C.sha256_file(root/C.SHAPLEY_COHORT_REL)
    input_hashes[str(C.GROUP_MAP_REL)]=C.sha256_file(root/C.GROUP_MAP_REL)
    state_hashes={}
    for seed in C.SEEDS:
        for fold in range(1,6):
            js,npz=C.state_paths(root,seed,fold)
            state_hashes[str(js.relative_to(root))]=C.sha256_file(js)
            state_hashes[str(npz.relative_to(root))]=C.sha256_file(npz)
    code_hashes={rel:C.sha256_file(C.require(root/rel,rel)) for rel in CODE_RELS}

    # Validate exact D1 full-precision reconstruction across all 25 folds before locking XAI.
    d1_rows=[]
    for seed in C.SEEDS:
        splits=list(__import__('sklearn.model_selection',fromlist=['StratifiedKFold']).StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(C.EXPECTED_ROWS),bundle.y))
        for fold,(tr,va) in enumerate(splits,start=1):
            observed=set(bundle.t4_oof[(bundle.t4_oof.seed.astype(int)==seed)&(bundle.t4_oof.outer_fold.astype(int)==fold)].row_index.astype(int))
            if observed!=set(map(int,va)):
                raise C.XAIError(f"Reconstructed outer split does not match authoritative T4 OOF seed={seed} fold={fold}")
            t,h=C.exact_d1_threshold(bio,bundle,root,seed,fold,tr)
            d1_rows.append({"seed":seed,"outer_fold":fold,"threshold_full_precision":t,"threshold_hex":h})
    d1_df=pd.DataFrame(d1_rows)
    d1_rel=C.INPUT_REL/"XAI_EXACT_D1_THRESHOLDS_25FOLD.csv";C.atomic_csv(root/d1_rel,d1_df);input_hashes[str(d1_rel)]=C.sha256_file(root/d1_rel)

    lock={
      "stage":C.STAGE,"version":C.VERSION,"status":"XAI_PROTOCOL_LOCKED_NO_MODEL_CHANGE","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
      "scientific_boundary":{
        "official_predictor":"T4 Fusion2121 -> fold-local MI700 -> TabPFN V2.6 + D1",
        "predictive_tuning_closed":True,"model_change":False,"feature_change":False,"threshold_change":False,"calibration_change":False,"seed_selection":False,"ensemble_weight_selection":False,
        "protected_result_can_change":False,"xai_interpretive_not_model_selection":True,
      },
      "primary_design":{
        "dataset":"B-PRIMARY development","cross_fitted":True,"unique_peptides":682,"positives":341,"negatives":341,"heldout_explanation_instances":3410,
        "cohort_rule":"all positives + deterministic SHA-selected 341 negatives; same unique peptides under all five held-out seeds",
        "estimand_label":"class-balanced cross-fitted attribution; not population feature importance",
      },
      "feature_structure":{
        "fusion_dim":2121,"richrep_dim":841,"esm2_dim":1280,"family_groups":[{k:g[k] for k in ("name","start","stop","available_dim","supergroup")} for g in C.GROUPS],
        "semantic_verification":"Exact frozen builder semantics: RichRep::<name> for columns 0..840 and ESM2_650M_MASKED_SUM::dim_0000..1279 for columns 841..2120; both numeric blocks are verified against their authoritative source caches before lock.",
        "semantic_checks":semantic_checks,
      },
      "explanation_layers":{
        "supergroup":"RichRep vs ESM2 direct occlusion + exact two-player Shapley on decision logit",
        "family":"12-family centered outer-training-mean occlusion; decision-directed support relative to exact fold D1 boundary",
        "faithfulness_centered":{"strategies":["MoDSF","RandomMean(4 deterministic orders)","LRF","MOF diagnostic"],"steps":"1..12 cumulative groups","primary":"AOPC decision-directed logit drop","LRF_definition":"ascending absolute contribution; direction is not confused with relevance"},
        "donor_robustness":{"cohort":136,"donors_per_seed_query":4,"single_group_agreement":True,"cumulative_faithfulness":True,"same_outer_training_donor_within_each_cumulative_trajectory":True},
        "permutation_shapley":{"cohort":64,"paths":32,"antithetic_pairs":16,"convergence":"first 16 paths versus all 32"},
        "stability":{"same_peptide_across_seeds":True,"metrics":["Spearman","cosine","Top3 Jaccard","entropy","effective groups","Top3 concentration"]},
        "support_reliability":{"primary_association":"mean support similarity vs cross-seed cosine explanation stability","secondary_associations_holm_corrected":True,"error_frequency":"fraction of five seeds misclassifying the peptide"},
      },
      "statistics":{"bootstrap_unit":"unique peptide row_index after seed aggregation","bootstrap_reps":C.BOOT_REPS,"bootstrap_seed":C.BOOT_SEED,"paired_wilcoxon":True,"holm_multiple_testing":True,"fold_means":"descriptive only"},
      "protected_confirmation":{"allowed_only_after_primary_conclusions_freeze":True,"n":170,"balanced_85x85":True,"direct_official_ensemble_explanation":True,"cannot_select_method_or_change_predictor":True,"external_xai":False},
      "reconstruction_guard":{"authoritative_reference":"historical T4 OOF probabilities","max_abs_probability_delta":C.BASELINE_PROB_TOL,"exact_D1_hard_decision_agreement_required":True,"D1_threshold_source":"full-precision reconstruction from hash-bound inner_oof; decimal CSV only lineage tolerance check"},
      "code_sha256":code_hashes,"input_sha256":input_hashes,"state_sha256":state_hashes,
      "checkpoint_sha256":C.sha256_file(ck),"environment":env,
      "predictive_tuning_closure_sha256":closure["lock_payload_sha256"],"lock_payload_sha256":None,
    }
    lock["lock_payload_sha256"]=C.canonical_hash({k:v for k,v in lock.items() if k!="lock_payload_sha256"})
    return lock

def self_test():
    assert C.RANDOM_REPS==4 and C.SHAPLEY_PATHS==32 and C.SHAPLEY_HALF_PATHS==16
    assert C.PRIMARY_N_POS+C.PRIMARY_N_NEG==682
    print("ATTEMPT5 XAI v1.1 PROTOCOL LOCK SELF-TEST: PASS")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test();return 0
    root=a.root.expanduser().resolve();out=root/C.LOCK_REL
    if out.exists():
        old=C.load_protocol(root);print("ATTEMPT5 XAI v1.1 PROTOCOL LOCK: REUSE VERIFIED");print(out);print("payload_sha256:",old["lock_payload_sha256"]);return 0
    lock=build_lock(root);C.atomic_json(out,lock)
    C.load_protocol(root)
    print("="*108);print("ATTEMPT5 XAI v1.1 PROTOCOL LOCK: PASS");print(out);print("payload_sha256:",lock["lock_payload_sha256"]);print("scientific model/threshold/calibration changed: FALSE/FALSE/FALSE");print("protected benchmark accessed for XAI results: FALSE");print("next: python code/168_attempt5_xai_primary_crossfitted_v1_1.py --canary")
    return 0
if __name__=="__main__":raise SystemExit(main())
