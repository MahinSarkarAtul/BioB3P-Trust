#!/usr/bin/env python3
from __future__ import annotations
import argparse,datetime
from pathlib import Path
import attempt5_uncertainty_common_v1 as u

def run(root:Path)->None:
    parents=u.load_parent_chain(root,verify_states=True)
    code_names=['attempt5_uncertainty_common_v1.py','95_attempt5_reliability_threshold_precision_amendment_v1.py','96_attempt5_lock_final_anchor_uncertainty_v1.py','97_attempt5_final_anchor_uncertainty_preflight_v1.py','98_attempt5_selective_conformal_uncertainty_v1.py','99_attempt5_selective_conformal_uncertainty_q1_v1.py','100_pack_attempt5_selective_conformal_uncertainty_evidence_v1.sh']
    hashes={}
    for n in code_names: hashes[f'code/{n}']=u.sha256_file(u.require(root/'code'/n,'uncertainty code'))
    for rel in [u.RELIABILITY_LOCK_REL,u.RELIABILITY_AUDIT_REL,u.RELIABILITY_Q1_REL,u.D1_LOCK_REL,u.D1_AUDIT_REL,u.T4_OOF_REL,u.D1_PAIR_REL,u.AMEND_REL,u.AMEND_TABLE_REL]: hashes[str(rel)]=u.sha256_file(u.require(root/rel))
    lock={'stage':u.STAGE,'version':u.VERSION,'status':'LOCKED_BEFORE_UNCERTAINTY_ANALYSIS','created_local':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'performance_anchor':'T4 + D1','performance_search':'CLOSED','calibration_decision':'RAW T4 retained; source and target temperatures rejected','reliability_amendment_sha256':hashes[str(u.AMEND_REL)],'uncertainty_spec':u.UNCERTAINTY_SPEC,'forbidden':u.FORBIDDEN,'input_and_code_sha256':hashes,'protected_benchmark_accessed':False}
    lock['lock_payload_sha256']=u.canonical_hash(lock)
    u.atomic_json(root/u.LOCK_REL,lock)
    print('ATTEMPT5 FINAL ANCHOR UNCERTAINTY LOCK: CREATED')
    print(f"lock={root/u.LOCK_REL}")
    print(f"lock_payload_sha256={lock['lock_payload_sha256']}")
    print('Anchor                   : T4 + D1 FROZEN')
    print('Probability               : RAW T4 (temperature rejected)')
    print('Selective score           : |logit(p)-logit(D1 threshold)|')
    print('Conformal                 : cross-fitted Mondrian empirical diagnostic')
    print('New TabPFN training       : NONE')
    print('Protected benchmark       : NOT ACCESSED')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=u.ROOT_DEFAULT);a=ap.parse_args();run(a.root.expanduser().resolve())
if __name__=='__main__':main()
