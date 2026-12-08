#!/usr/bin/env python3
from __future__ import annotations
import argparse,os
from datetime import datetime
from pathlib import Path
import numpy as np
import attempt5_deployment_challenge_common_v1 as c
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
 lock=c.read_json(c.require(root/c.DEPLOY_LOCK_REL));c.verify_self_hash(lock,"lock_payload_sha256")
 bio,_,_,b=c.load_parent(root);bio.check_env()
 records=[]
 for seed in c.SEEDS:
  p=c.fit_preprocessor(np.asarray(b.X_fusion),b.y,seed,b.fusion_names)
  path=c.preprocessor_path(root,seed);path.parent.mkdir(parents=True,exist_ok=True)
  tmp=path.with_name(path.name+f".tmp.{os.getpid()}.npz")
  np.savez_compressed(tmp,kept=p["kept"],mean=p["mean"],scale=p["scale"],top_local=p["top_local"],selected=p["selected"],mi_seed=np.asarray(p["mi_seed"]))
  if path.exists():
   if c.sha256_file(path)==c.sha256_file(tmp):tmp.unlink()
   else:tmp.unlink();raise c.StageError(f"Refusing to overwrite non-identical preprocessor {path}")
  else:os.replace(tmp,path)
  records.append({"seed":seed,"mi_seed":p["mi_seed"],"selected_count":len(p["selected"]),"selected_sha256":c.sha256_text("\n".join(map(str,p["selected"].tolist()))+"\n"),"artifact_sha256":c.sha256_file(path)})
 audit={"stage":c.STAGE,"status":"PASS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),"deployment_lock_payload_sha256":lock["lock_payload_sha256"],"records":records,"challenge_data_accessed":False,"model_fitting_performed":False,"protected_benchmark_accessed":False}
 c.atomic_json(root/c.DEPLOY_PREP_AUDIT_REL,audit)
 print("ATTEMPT5 DEPLOYMENT PREPROCESSORS: PASS")
 for r in records:print(f"seed={r['seed']} MI700={r['selected_count']} mi_seed={r['mi_seed']} sha={r['artifact_sha256'][:12]}...")
 print("TabPFN model fitting      : NONE")
 print("Challenge data accessed  : NO")
 print("Protected benchmark      : NOT ACCESSED")
if __name__=="__main__":main()
