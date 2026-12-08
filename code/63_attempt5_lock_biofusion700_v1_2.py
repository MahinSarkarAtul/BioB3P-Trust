#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from datetime import datetime
from pathlib import Path
from attempt5_biofusion_common_v1_2 import *
CODE_RELS=["code/attempt5_biofusion_common_v1_2.py","code/63_attempt5_lock_biofusion700_v1_2.py","code/64_attempt5_tabpfn_row_order_canary_v1_2.py","code/65_attempt5_biofusion700_matched_v1_2.py","code/66_attempt5_biofusion700_q1_v1_2.py","code/67_pack_attempt5_biofusion700_evidence_v1_2.sh"]
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path.home()/"BioB3P_Trust");a=ap.parse_args();root=a.root.expanduser().resolve()
 env=check_env();bundle=load_data(root,True);ckpt=find_v26_checkpoint()
 parent_lock=root/"locks/attempt5_biofusion700_v1_1/ATTEMPT5_BIOFUSION700_LOCK_v1.1.json"
 if not parent_lock.is_file():raise FileNotFoundError("Expected preserved v1.1 BioFusion lock before threshold-policy supersession")
 parent_obj=json.loads(parent_lock.read_text())
 parent_payload=parent_obj.get("lock_payload_sha256")
 parent_body=dict(parent_obj);parent_body.pop("lock_payload_sha256",None)
 if parent_payload!=canonical_hash(parent_body):raise StageError("Preserved v1.0 BioFusion lock self-integrity failed")
 old_result=root/"results/attempt5_biofusion700_v1_1"
 if old_result.exists() and any(old_result.rglob("FOLD_FINAL.json")):
  raise StageError("Refusing threshold-policy supersession because v1.1 already has scientific fold results")
 ch={}
 for rel in CODE_RELS:ch[rel]=sha256_file(require(root/rel,rel))
 states={}
 for seed in SEEDS:
  for fold in range(1,6):states[f"{seed}:{fold}"]=sha256_file(resolve_t4_state(root,seed,fold))
 o={"stage":STAGE,"version":VERSION,"status":"LOCKED","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
 "dataset":{"name":"B-PRIMARY development","rows":7121,"positive":341,"negative":6780,"dataset_signature_sha256":EXPECTED_DATASET_SIGNATURE,"protected_benchmark_allowed":False},
 "supersedes":{"parent_lock_path":str(parent_lock.relative_to(root)),"parent_lock_file_sha256":sha256_file(parent_lock),"parent_lock_payload_sha256":parent_payload,"reason":"pre-result threshold-policy correction: v1.1 used midpoint thresholds, while the already-promoted Phase-1 policy and original locked BioView runner use exact observed-score boundaries; no BioFusion scientific outer fold had completed"},
 "environment":{"purpose":"Versioned matched refit under current frozen software. Historical T4 used TabPFN distribution 7.1.1; M0 is NOT claimed as exact historical reproduction.","runtime":env,"tabpfn_model_version":"V2_6","checkpoint_path":str(ckpt),"checkpoint_sha256":sha256_file(ckpt)},
 "splits":{"seeds":SEEDS,"outer":"StratifiedKFold(5,shuffle=True,random_state=seed)","inner":"StratifiedKFold(3,shuffle=True,random_state=seed+outer_fold*10000+17)"},
 "M0":{"representation":"Fusion2121","pipeline":"zero-impute -> VarianceThreshold(0) -> StandardScaler -> train-only MI top700","dimension":700},
 "M1":{"representation":"BioFusion700","mandatory_biocore":BIOCORE_NAMES,"mandatory_count":13,"residual":"train-only MI687(Fusion2121)","dimension":700},
 "training_row_policy":{"main":"deterministically mixed for EVERY TabPFN fit in BOTH M0 and M1","canary_role":"diagnostic only; cannot change main policy","same_seed_lineage_between_branches":True},
 "tabpfn":{"model":"V2_6","factory":"create_default_for_version(ModelVersion.V2_6) with explicit overrides","n_estimators":8,"auto_scale_n_estimators":False,"softmax_temperature":.9,"balance_probabilities":False,"average_before_softmax":False,"fit_mode":"low_memory","memory_saving_mode":"auto","compatibility_guard":"validate n_estimators before fit and n_estimators_ after fit"},
 "decision_policy":{"target_prior":.5,"threshold":"branch-specific inner-OOF only","objective":"target-prior MCC","candidate_thresholds":"exact observed-score boundaries plus >max all-negative sentinel; exact promoted Phase-1 convention","outer_validation":"untouched until threshold locked"},
 "promotion":{"must_pass_vs_M0":{"mean_target_mcc_delta":">0","fold_wins":">=15/25","seed_wins":">=4/5","ranking":"AUROC or target-AUPRC improves and neither declines >0.002"},"must_pass_vs_HIST":{"mean_target_mcc_delta":">0","fold_wins":">=15/25","seed_wins":">=4/5","ranking":"AUROC or target-AUPRC improves and neither declines >0.002"},"manual_override":False},
 "reporting":{"figures":["PNG 600 DPI","PDF vector","SVG vector"],"typography":"bold readable labels/ticks/numeric annotations","fold_mean_sd":"descriptive only"},
 "resume":{"atomic_state":True,"checkpoint_after_each_inner_branch_fit":True,"single_signal":"safe pause after fit/checkpoint","second_signal":"emergency stop; prior checkpoints valid"},
 "forbidden":["protected benchmark prediction/tuning","hyperparameter search","changing 13+687 or K700 after results","changing target prior after results","using canary to select favorable row order","silent library/weight substitution"],
 "input_hashes":bundle.input_hashes,"fusion_matrix_path":str(bundle.fusion_path),"fusion_matrix_sha256":sha256_file(bundle.fusion_path),"fusion_names_source":bundle.fusion_names_source,"t4_state_hashes":states,"code_sha256":ch}
 o["lock_payload_sha256"]=canonical_hash(o);out=root/"locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json"
 if out.exists():
  old=json.loads(out.read_text());h=old.get("lock_payload_sha256");b=dict(old);b.pop("lock_payload_sha256",None)
  if h!=canonical_hash(b):raise StageError("Existing lock self-hash invalid")
  print("ATTEMPT5 BIOFUSION700 LOCK: REUSE VERIFIED");print(f"lock={out}");print(f"lock_payload_sha256={h}");return 0
 atomic_json(out,o);print("ATTEMPT5 BIOFUSION700 SCIENTIFIC LOCK: CREATED");print(f"lock={out}");print(f"lock_payload_sha256={o['lock_payload_sha256']}");print(f"Fusion SHA      : {o['fusion_matrix_sha256']}");print(f"V2.6 weight SHA : {o['environment']['checkpoint_sha256']}");print("Protected benchmark: NOT ACCESSED");print("Scientific training: NONE");return 0
if __name__=="__main__":raise SystemExit(main())
