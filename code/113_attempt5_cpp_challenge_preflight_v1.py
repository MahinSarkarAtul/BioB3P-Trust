#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import attempt5_deployment_challenge_common_v1 as c
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
 c.self_test();dl=c.read_json(c.require(root/c.DEPLOY_LOCK_REL));c.verify_self_hash(dl,"lock_payload_sha256")
 cl=c.read_json(c.require(root/c.CHALLENGE_LOCK_REL));c.verify_self_hash(cl,"lock_payload_sha256")
 fa=c.read_json(c.require(root/c.CHALLENGE_FEATURE_AUDIT_REL))
 if fa.get("status")!="PASS" or fa.get("challenge_lock_payload_sha256")!=cl["lock_payload_sha256"]:raise c.StageError("Challenge feature audit drift")
 if c.sha256_file(c.require(root/c.CHALLENGE_FUSION_REL))!=fa["feature_matrix_sha256"]:raise c.StageError("Challenge feature matrix hash drift")
 bio,_,_,b=c.load_parent(root);env=bio.check_env();ck=bio.find_v26_checkpoint()
 if c.sha256_file(ck)!=c.EXPECTED_V26_SHA:raise c.StageError("V2.6 checkpoint drift")
 m=pd.read_csv(root/c.CHALLENGE_ANALYSIS_REL);X=np.load(root/c.CHALLENGE_FUSION_REL,mmap_mode="r")
 if X.shape!=(len(m),2121):raise c.StageError("Challenge feature/manifest alignment drift")
 for seed in c.SEEDS:c.load_preprocessor(c.preprocessor_path(root,seed))
 print("ATTEMPT5 CPP CHALLENGE PREDICTION PREFLIGHT: PASS")
 print(f"Analysis rows             : {len(m)}")
 print("Fusion2121                : HASH-BOUND")
 print("Deployment preprocessors : 5/5 VERIFIED")
 print(f"Deployment threshold      : {dl['deployment_decision_policy']['threshold']:.17g}")
 print(f"TabPFN                    : {env['versions']['tabpfn']} / V2.6 checkpoint VERIFIED")
 print("Challenge tuning          : NONE")
 print("Protected benchmark       : NOT ACCESSED")
if __name__=="__main__":main()
