#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import attempt5_deployment_challenge_common_v1 as c

CODE = [
 "code/attempt5_deployment_challenge_common_v1.py",
 "code/107_attempt5_lock_deployment_policy_v1.py",
 "code/108_attempt5_deployment_preflight_v1.py",
 "code/109_attempt5_build_deployment_preprocessors_v1.py",
 "code/110_attempt5_audit_cpp_challenge_corpus_v1.py",
 "code/111_attempt5_lock_cpp_challenge_corpus_v1.py",
 "code/112_attempt5_build_cpp_challenge_fusion2121_v1.py",
 "code/113_attempt5_cpp_challenge_preflight_v1.py",
 "code/114_attempt5_predict_cpp_challenge_once_v1.py",
 "code/115_attempt5_cpp_challenge_analysis_q1_v1.py",
 "code/116_pack_attempt5_cpp_challenge_evidence_v1.sh",
]
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
 bio,plock,paud,b=c.load_parent(root)
 _,ens,foldhash=c.reconstruct_m0_oof(root,b)
 y=ens.label.to_numpy(np.int8); p=ens.m0_oof_ensemble_mean.to_numpy(float)
 t,meta=c.target_threshold(y,p); metrics=c.decision_metrics(y,p,t)
 q=c.similarity_deployment_quartiles(root)
 artifacts={}
 parent=[c.BIO_COMMON_REL,c.BIOFUSION_RUNNER_REL,c.BIOFUSION_LOCK_REL,c.BIOFUSION_AMEND_REL,c.BIOFUSION_CANARY_REL,c.BIOFUSION_AUDIT_REL,c.SIM_CACHE_REL,c.SIM_CACHE_AUDIT_REL]
 for rel in CODE+list(map(str,parent)):
  pp=c.require(root/rel,rel);artifacts[rel]=c.sha256_file(pp)
 direct_inputs=[
  "cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv",
  "cache/stage4b1_richrep_v1_1/RICHREP_841_RAW_FLOAT64.npy",
  "cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json",
  "cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json",
  str(b.fusion_path.relative_to(root)),
  "results/phase1/b_primary_train_features.csv",
 ]
 for rel in direct_inputs:
  pp=c.require(root/rel,rel);artifacts[rel]=c.sha256_file(pp)
 artifacts.update(foldhash)
 lock={
  "stage":c.STAGE,"version":c.VERSION,"status":"LOCKED_BEFORE_CHALLENGE_CORPUS_RESULTS",
  "created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
  "development_anchor":"historical T4 + D1 remains official development anchor",
  "deployment_implementation":{
   "name":"T4_DEPLOY_M0_5SEED_FULL_REFIT",
   "claim_boundary":"current-environment matched T4/M0 deployment refit; NOT exact historical TabPFN-7.1.1 reproduction",
   "representation":"Fusion2121","selector":"full-development MI700 independently per seed",
   "preprocessing":"constant-zero impute -> variance -> StandardScaler -> MI700",
   "full_refit_seeds":c.SEEDS,
   "mi_seed_rule":"stable_seed(seed,0,7701)",
   "model_seed_rule":"stable_seed(seed,0,9901)",
   "row_mix_seed_rule":"stable_seed(seed,0,9902)",
   "probability_aggregation":"arithmetic mean of five full-development seed-refit raw probabilities",
   "no_alternative_aggregation_search":True,
  },
  "deployment_decision_policy":{
   "source":"five-seed current-environment M0 outer-OOF ensemble on the 7,121 development peptides",
   "per_row_oof_probability":"arithmetic mean of one held-out M0 probability from each seed",
   "objective":"target-prior MCC at pi*=0.50",
   "threshold":float(t),"threshold_hex":float(t).hex(),"threshold_meta":meta,
   "oof_characterization":metrics,
   "interpretation":"deployment-policy construction only; does not replace official historical T4+D1 development scoreboard",
  },
  "uncertainty":{
   "score":"absolute logit distance of ensemble mean probability from deployment threshold",
   "no_new_uncertainty_search":True,
  },
  "deployment_support":{
   "metric":"equal-weight contiguous 2-mer + 3-mer cosine to full B-development support",
   "q25":q["q25"],"q50":q["q50"],"q75":q["q75"],
   "labels_used":False,"name_guardrail":"support similarity, NOT sequence identity",
  },
  "challenge_policy":{
   "allowed_categories":sorted(c.ALLOWED_CATEGORIES),
   "hard_negative_rule":"HARD_NEGATIVE_CONFIRMED requires explicit NEGATIVE_CONFIRMED BBBP evidence",
   "cpp_rule":"CPP_CHALLENGE_ONLY is descriptive stress evidence and is not treated as a confirmed BBB-negative",
   "exact_development_overlap":"automatic EXCLUDE before prediction",
   "exact_challenge_duplicates":"one deterministic sequence representative; conflicting evidence categories fail closed",
   "forbidden_benchmark_lineages":list(c.FORBIDDEN_SOURCE_TOKENS),
  },
  "forbidden":[
   "protected 85+85 prediction or feature extraction","challenge-driven model selection","challenge-driven threshold selection",
   "challenge-driven feature selection","alternative ensemble aggregation search","automatic relabeling of CPP as BBB-negative",
   "post-result exclusion changes","new performance candidate search"
  ],
  "artifact_sha256":artifacts,"protected_benchmark_accessed":False,
 }
 lock["lock_payload_sha256"]=c.canonical_hash(lock);c.atomic_json(root/c.DEPLOY_LOCK_REL,lock)
 print("ATTEMPT5 DEPLOYMENT POLICY LOCK: CREATED")
 print(f"lock={root/c.DEPLOY_LOCK_REL}")
 print(f"lock_payload_sha256={lock['lock_payload_sha256']}")
 print(f"Deployment OOF threshold : {t:.17g} ({float(t).hex()})")
 print(f"OOF ensemble target MCC  : {metrics['target_mcc']:.6f} [deployment characterization only]")
 print("Deployment models        : 5 full-development current-env matched T4/M0 refits")
 print("Challenge tuning         : FORBIDDEN")
 print("Protected benchmark      : NOT ACCESSED")
if __name__=="__main__":main()
