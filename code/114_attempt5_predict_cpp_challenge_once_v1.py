#!/usr/bin/env python3
from __future__ import annotations
import argparse,gc,os
from datetime import datetime
from pathlib import Path
import numpy as np,pandas as pd
import attempt5_deployment_challenge_common_v1 as c
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
 dl=c.read_json(c.require(root/c.DEPLOY_LOCK_REL));c.verify_self_hash(dl,"lock_payload_sha256")
 cl=c.read_json(c.require(root/c.CHALLENGE_LOCK_REL));c.verify_self_hash(cl,"lock_payload_sha256")
 for rel,h in cl["artifact_sha256"].items():
  if c.sha256_file(c.require(root/rel,rel))!=h:raise c.StageError(f"Challenge-lock artifact drift before prediction: {rel}")
 fa=c.read_json(c.require(root/c.CHALLENGE_FEATURE_AUDIT_REL))
 if fa.get("status")!="PASS" or fa.get("challenge_lock_payload_sha256")!=cl["lock_payload_sha256"]:raise c.StageError("Challenge feature audit is not bound to current corpus lock")
 if c.sha256_file(c.require(root/c.CHALLENGE_FUSION_REL))!=fa.get("feature_matrix_sha256"):raise c.StageError("Challenge Fusion2121 hash drift before prediction")
 prep_aud=c.read_json(c.require(root/c.DEPLOY_PREP_AUDIT_REL))
 if prep_aud.get("status")!="PASS" or prep_aud.get("deployment_lock_payload_sha256")!=dl["lock_payload_sha256"]:raise c.StageError("Deployment preprocessor audit drift")
 bio,_,_,b=c.load_parent(root);bio.check_env();ck=bio.find_v26_checkpoint()
 man=pd.read_csv(root/c.CHALLENGE_ANALYSIS_REL);Xc=np.asarray(np.load(root/c.CHALLENGE_FUSION_REL,mmap_mode="r"),float)
 # If final result already exists, fail closed unless it is hash-bound to the same challenge/deployment locks.
 final=root/c.CHALLENGE_PRED_REL
 if final.exists():
  aud=c.read_json(c.require(root/c.PRED_AUDIT_REL))
  if aud.get("deployment_lock_payload_sha256")==dl["lock_payload_sha256"] and aud.get("challenge_lock_payload_sha256")==cl["lock_payload_sha256"] and aud.get("prediction_csv_sha256")==c.sha256_file(final):
   print("ATTEMPT5 CPP CHALLENGE PREDICTION: REUSE VERIFIED");print(f"Rows: {len(pd.read_csv(final))}");print("No prediction rerun performed.");return
  raise c.StageError("Existing challenge predictions are not bound to the current locks")
 root.joinpath(c.PRED_DIR).mkdir(parents=True,exist_ok=True)
 per=[]
 for seed in c.SEEDS:
  sp=root/c.PRED_DIR/f"SEED_{seed:04d}_PREDICTIONS.npz"
  if sp.exists():
   with np.load(sp,allow_pickle=False) as z:
    if str(z["deployment_lock"].item())!=dl["lock_payload_sha256"] or str(z["challenge_lock"].item())!=cl["lock_payload_sha256"]:raise c.StageError(f"Seed {seed} resume-lock mismatch")
    pp=np.asarray(z["probability"],float)
   if len(pp)!=len(man):raise c.StageError(f"Seed {seed} resume shape mismatch")
   print(f"REUSE seed={seed} predictions")
  else:
   pr=c.load_preprocessor(c.preprocessor_path(root,seed))
   Xtr=c.transform_preprocessor(np.asarray(b.X_fusion),pr);Xv=c.transform_preprocessor(Xc,pr)
   ms=c.stable_seed(seed,0,9901);mix=c.stable_seed(seed,0,9902)
   bio.seed_all(ms);perm=np.random.default_rng(mix).permutation(len(b.y));model,pars=bio.build_tabpfn(ck,ms)
   model.fit(Xtr[perm],b.y[perm]);bio.verify_fitted_tabpfn(model);pp=bio.predict_pos(model,Xv)
   tmp=sp.with_name(sp.name+f".tmp.{os.getpid()}.npz");np.savez_compressed(tmp,probability=pp,deployment_lock=np.asarray(dl["lock_payload_sha256"]),challenge_lock=np.asarray(cl["lock_payload_sha256"]),model_seed=np.asarray(ms),mix_seed=np.asarray(mix),permutation_sha256=np.asarray(bio.index_hash(perm)));os.replace(tmp,sp)
   del model,Xtr,Xv;gc.collect()
   try:
    import torch;torch.cuda.empty_cache()
   except Exception:pass
   print(f"PASS seed={seed} challenge probabilities={len(pp)}")
  per.append(pp)
 P=np.column_stack(per);mean=P.mean(axis=1);t=float(dl["deployment_decision_policy"]["threshold"]);pred=(mean>=t).astype(np.int8);margin=np.abs(c.logit(mean)-float(c.logit([t])[0]))
 out=man.copy()
 for j,seed in enumerate(c.SEEDS):out[f"prob_seed_{seed}"]=P[:,j]
 out["ensemble_probability"]=mean;out["ensemble_probability_hex"]=[float(x).hex() for x in mean]
 out["deployment_threshold"]=t;out["deployment_threshold_hex"]=float(t).hex();out["predicted_positive"]=pred
 out["d1_logit_margin"]=margin;out["d1_logit_margin_hex"]=[float(x).hex() for x in margin]
 c.atomic_csv(final,out)
 audit={"stage":c.STAGE,"status":"PASS","completed_local":datetime.now().astimezone().isoformat(timespec="seconds"),"deployment_lock_payload_sha256":dl["lock_payload_sha256"],"challenge_lock_payload_sha256":cl["lock_payload_sha256"],"feature_matrix_sha256":fa["feature_matrix_sha256"],"rows":len(out),"seed_models":5,"probability_aggregation":"arithmetic mean","threshold":t,"threshold_hex":float(t).hex(),"prediction_csv_sha256":c.sha256_file(final),"challenge_tuning_performed":False,"protected_benchmark_accessed":False}
 c.atomic_json(root/c.PRED_AUDIT_REL,audit)
 print("\nATTEMPT5 CPP CHALLENGE FROZEN PREDICTION: PASS")
 print(f"Rows                     : {len(out)}")
 print(f"Predicted positive       : {int(pred.sum())}")
 print("Deployment models        : 5 full-development current-env matched T4/M0 refits")
 print("Challenge tuning         : NONE")
 print("Protected benchmark      : NOT ACCESSED")
if __name__=="__main__":main()
