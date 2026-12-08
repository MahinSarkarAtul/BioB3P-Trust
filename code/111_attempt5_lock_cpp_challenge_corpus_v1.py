#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import attempt5_deployment_challenge_common_v1 as c
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
 dl=c.read_json(c.require(root/c.DEPLOY_LOCK_REL));c.verify_self_hash(dl,"lock_payload_sha256")
 pa=c.read_json(c.require(root/c.DEPLOY_PREP_AUDIT_REL))
 if pa.get("status")!="PASS" or pa.get("challenge_data_accessed") is not False:raise c.StageError("Deployment preprocessor audit invalid")
 ca=c.read_json(c.require(root/c.CHALLENGE_CORPUS_AUDIT_REL))
 if ca.get("status")!="PASS" or ca.get("model_predictions_accessed") is not False:raise c.StageError("Challenge corpus audit invalid")
 art={str(c.CHALLENGE_AUDITED_REL):c.sha256_file(root/c.CHALLENGE_AUDITED_REL),str(c.CHALLENGE_ANALYSIS_REL):c.sha256_file(root/c.CHALLENGE_ANALYSIS_REL),str(c.CHALLENGE_CORPUS_AUDIT_REL):c.sha256_file(root/c.CHALLENGE_CORPUS_AUDIT_REL),str(c.DEPLOY_PREP_AUDIT_REL):c.sha256_file(root/c.DEPLOY_PREP_AUDIT_REL)}
 for seed in c.SEEDS:art[str(c.DEPLOY_PREP_DIR/f"DEPLOY_PREPROCESSOR_seed_{seed:04d}.npz")]=c.sha256_file(c.preprocessor_path(root,seed))
 lock={"stage":c.STAGE,"version":c.VERSION,"status":"CHALLENGE_CORPUS_LOCKED_BEFORE_FEATURES_OR_PREDICTIONS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),"deployment_lock_payload_sha256":dl["lock_payload_sha256"],"raw_input_sha256":ca["raw_input_sha256"],"analysis_rows":ca["analysis_rows"],"hard_negative_confirmed":ca["hard_negative_confirmed"],"cpp_challenge_only":ca["cpp_challenge_only"],"analysis_rule":"one deterministic exact-sequence representative; exclusions frozen before model prediction","prediction_rule":"single frozen five-seed deployment ensemble; no challenge-driven tuning","artifact_sha256":art,"protected_benchmark_accessed":False}
 lock["lock_payload_sha256"]=c.canonical_hash(lock);c.atomic_json(root/c.CHALLENGE_LOCK_REL,lock)
 print("ATTEMPT5 CPP CHALLENGE CORPUS LOCK: CREATED")
 print(f"lock_payload_sha256={lock['lock_payload_sha256']}")
 print(f"Analysis rows             : {lock['analysis_rows']}")
 print("Features/predictions      : NOT YET GENERATED")
 print("Protected benchmark       : NOT ACCESSED")
if __name__=="__main__":main()
