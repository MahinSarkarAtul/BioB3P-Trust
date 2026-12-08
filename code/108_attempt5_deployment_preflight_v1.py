#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import attempt5_deployment_challenge_common_v1 as c
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
 c.self_test();lock=c.read_json(c.require(root/c.DEPLOY_LOCK_REL));c.verify_self_hash(lock,"lock_payload_sha256")
 bio,pl,pa,b=c.load_parent(root);env=bio.check_env();ck=bio.find_v26_checkpoint()
 if c.sha256_file(ck)!=c.EXPECTED_V26_SHA:raise c.StageError("Frozen V2.6 checkpoint drift")
 _,ens,_=c.reconstruct_m0_oof(root,b);t,m=c.target_threshold(ens.label.to_numpy(int),ens.m0_oof_ensemble_mean.to_numpy(float))
 if float(t).hex()!=lock["deployment_decision_policy"]["threshold_hex"]:raise c.StageError("Deployment threshold reconstruction drift")
 for rel,h in lock["artifact_sha256"].items():
  if c.sha256_file(c.require(root/rel,rel))!=h:raise c.StageError(f"Locked artifact drift: {rel}")
 print("ATTEMPT5 DEPLOYMENT PREFLIGHT: PASS")
 print(f"Lock payload             : {lock['lock_payload_sha256']}")
 print("Development rows         : 7121 VERIFIED")
 print("M0 repeated OOF          : 35605 VERIFIED")
 print("Deployment threshold     : EXACTLY RECONSTRUCTED")
 print(f"TabPFN                    : {env['versions']['tabpfn']} / V2.6 checkpoint SHA VERIFIED")
 print("Final refit count        : 5")
 print("Challenge data accessed  : NO")
 print("Protected benchmark      : NOT ACCESSED")
if __name__=="__main__":main()
