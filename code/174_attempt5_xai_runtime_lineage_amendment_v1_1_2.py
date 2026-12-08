#!/usr/bin/env python3
from __future__ import annotations
import argparse
import importlib.metadata as md
import json
from datetime import datetime
from pathlib import Path
import attempt5_xai_common_v1_1 as C

VERSION="1.1.2"
PARENT_PAYLOAD="04577f41f24cbef70754641fdfb008917070bc9d7b9865bb3ce9fe26d71654a9"
AMEND_REL=Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.2.json")
HIST_LOCK_REL=Path("locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json")
NEW_CODE_RELS=[
 Path("code/attempt5_xai_common_v1_1_2.py"),
 Path("code/174_attempt5_xai_runtime_lineage_amendment_v1_1_2.py"),
 Path("code/175_attempt5_xai_primary_crossfitted_v1_1_2.py"),
 Path("code/176_attempt5_xai_primary_analyze_q1_v1_1_2.py"),
 Path("code/setup_biob3p_xai_historical_runtime_v1_1_2.sh"),
]
LINEAGE_RELS=[
 Path("code/29_stage4b3c_nested_tabpfn26_v1.py"),
 Path("code/32_stage4b3d_t4_5seed_confirm_v1.py"),
 HIST_LOCK_REL,
 Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PROTOCOL_LOCK_v1.1.json"),
]

def _canonical(o):return C.canonical_hash(o)

def _scientific_outputs(root:Path):
 out=[]
 foldroot=root/C.PRIMARY_FOLD_DIR
 if foldroot.exists():out.extend(foldroot.rglob("FOLD_XAI_AUDIT.json"))
 for p in [root/C.PRIMARY_Q1_REL,root/C.PRIMARY_FREEZE_REL,root/C.PROTECTED_AUDIT_REL,root/C.FINAL_Q1_REL]:
  if p.exists():out.append(p)
 return sorted(set(out))

def self_test():
 x={"b":2,"a":1};assert _canonical(x)==_canonical({"a":1,"b":2});print("ATTEMPT5 XAI v1.1.2 TECHNICAL AMENDMENT SELF-TEST: PASS")

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
 if a.self_test:self_test();return 0
 root=a.root.expanduser().resolve();parent=C.load_protocol(root)
 if parent.get("lock_payload_sha256")!=PARENT_PAYLOAD:raise C.XAIError("Unexpected parent XAI protocol payload; refusing amendment")
 if (root/AMEND_REL).exists():
  old=C.read_json(root/AMEND_REL);C.verify_self_hash(old,"amendment_payload_sha256");print("ATTEMPT5 XAI v1.1.2 TECHNICAL AMENDMENT: REUSE PASS");print(root/AMEND_REL);return 0
 offenders=_scientific_outputs(root)
 if offenders:raise C.XAIError("Refusing technical amendment after scientific XAI outputs exist:\n"+"\n".join(map(str,offenders)))
 hist=C.read_json(C.require(root/HIST_LOCK_REL,"historical T4 lock"));stored=hist.get("execution_lock_sha256");body=dict(hist);body.pop("execution_lock_sha256",None)
 if stored!=C.canonical_hash(body):raise C.XAIError("Historical T4 lock self-hash invalid")
 sw=hist.get("software",{});tp=hist.get("tabpfn",{})
 if sw.get("tabpfn_distribution")!="7.1.1" or tp.get("package_version")!="7.1.1":raise C.XAIError("Historical T4 is not locked to TabPFN distribution 7.1.1")
 if tp.get("checkpoint_sha256")!=C.EXPECTED_V26_SHA:raise C.XAIError("Historical T4 checkpoint hash drift")
 for rel in [Path("code/29_stage4b3c_nested_tabpfn26_v1.py"),Path("code/32_stage4b3d_t4_5seed_confirm_v1.py")]:
  got=C.sha256_file(C.require(root/rel,rel));want=hist.get("artifact_sha256",{}).get(str(rel))
  if want is None or got!=want:raise C.XAIError(f"Historical T4 source hash drift: {rel}")
 src29=(root/"code/29_stage4b3c_nested_tabpfn26_v1.py").read_text();src32=(root/"code/32_stage4b3d_t4_5seed_confirm_v1.py").read_text();xai=(root/"code/attempt5_xai_common_v1_1.py").read_text()
 for src,name in [(src29,"runner29"),(src32,"runner32")]:
  if "stable_seed(seed, fold, 5201)" not in src or "stable_seed(seed, fold, 9101)" not in src:raise C.XAIError(f"Historical seed semantics not found in {name}")
 if "stable_seed(seed,fold,7701)" not in xai or "stable_seed(seed,fold,9901)" not in xai or "stable_seed(seed,fold,9902)" not in xai or ".permutation(len(tr))" not in xai:raise C.XAIError("Failed v1.1 reconstruction semantics are not the expected deployment-style path")
 current_tab=md.version("tabpfn")
 if current_tab!="8.4.0":raise C.XAIError(f"Amendment must document the observed current runtime tabpfn 8.4.0; found {current_tab}")
 code_sha={str(rel):C.sha256_file(C.require(root/rel,rel)) for rel in NEW_CODE_RELS};lineage_sha={str(rel):C.sha256_file(C.require(root/rel,rel)) for rel in LINEAGE_RELS}
 obj={
  "stage":C.STAGE,"version":VERSION,"status":"XAI_RUNTIME_LINEAGE_TECHNICAL_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
  "parent_protocol_lock_payload_sha256":PARENT_PAYLOAD,"parent_protocol_lock_file_sha256":C.sha256_file(root/C.LOCK_REL),
  "reason":"Mandatory v1.1 runtime canary failed before scientific XAI outputs. Source audit found that v1.1 attempted a current-environment/deployment-style refit, while authoritative development T4 OOF predictions were generated under the historical Stage4B3C/D runtime.",
  "verified_lineage_difference":{"historical_tabpfn_distribution":"7.1.1","failed_canary_runtime_tabpfn_distribution":"8.4.0","historical_MI_seed_tag":5201,"failed_v1_1_MI_seed_tag":7701,"historical_model_seed_tag":9101,"failed_v1_1_model_seed_tag":9901,"historical_training_row_policy":"original full-distribution order; no permutation","failed_v1_1_training_row_policy":"deterministic deployment-style permutation tag 9902"},
  "repair":"Primary cross-fitted XAI must recreate each historical T4 outer-fold model using the exact Stage4B3C/D software/configuration, preprocessing seed, model seed, and original row order; it must reproduce authoritative T4 OOF probabilities and D1 hard decisions before explanation outputs are allowed.",
  "locked_science_unchanged":{"primary_682_peptide_cohort":True,"five_seed_crossfitted_design":True,"twelve_feature_families":True,"RichRep_vs_ESM2_supergroups":True,"MoDSF_RandomMean_LRF_MOF_semantics":True,"donor_robustness":True,"permutation_shapley":True,"support_aware_stability":True,"statistics_and_multiplicity":True,"D1_threshold_policy":True,"predictive_model_selection":False},
  "scientific_outputs_before_amendment":False,"new_predictive_training_or_selection":False,"protected_benchmark_accessed_by_amendment":False,
  "code_sha256":code_sha,"lineage_sha256":lineage_sha,"amendment_payload_sha256":None,
 }
 obj["amendment_payload_sha256"]=_canonical({k:v for k,v in obj.items() if k!="amendment_payload_sha256"});C.atomic_json(root/AMEND_REL,obj);C.verify_self_hash(C.read_json(root/AMEND_REL),"amendment_payload_sha256")
 print("="*112);print("ATTEMPT5 XAI v1.1.2 RUNTIME-LINEAGE TECHNICAL AMENDMENT: PASS");print(root/AMEND_REL);print("payload_sha256:",obj["amendment_payload_sha256"]);print("Scientific XAI settings changed: FALSE");print("Scientific XAI results before amendment: FALSE");print("Predictive model/threshold/calibration changed: FALSE/FALSE/FALSE");print("Protected benchmark accessed: FALSE");print("Next: bash code/setup_biob3p_xai_historical_runtime_v1_1_2.sh fedssp_gpu biob3p_xai_hist")
 return 0
if __name__=="__main__":raise SystemExit(main())
