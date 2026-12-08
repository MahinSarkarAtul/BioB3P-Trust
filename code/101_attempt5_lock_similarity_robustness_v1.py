#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import attempt5_similarity_common_v1 as s

CODE_FILES = [
    "code/attempt5_similarity_common_v1.py",
    "code/101_attempt5_lock_similarity_robustness_v1.py",
    "code/102_attempt5_similarity_robustness_preflight_v1.py",
    "code/103_attempt5_build_similarity_cache_v1.py",
    "code/104_attempt5_similarity_stratified_robustness_v1.py",
    "code/105_attempt5_similarity_robustness_q1_v1.py",
    "code/106_pack_attempt5_similarity_robustness_evidence_v1.sh",
]
PARENT_FILES = [
    str(s.BIO_COMMON_REL), str(s.UNC_COMMON_REL), str(s.UNC_LOCK_REL), str(s.UNC_AUDIT_REL),
    str(s.UNC_Q1_REL), str(s.UNC_OOF_REL), str(s.AMEND_REL), str(s.AMEND_TABLE_REL), str(s.T4_OOF_REL),
]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=s.ROOT_DEFAULT)
    a=ap.parse_args(); root=a.root.expanduser().resolve()

    s.load_parent_uncertainty(root)
    _,_,y,ids,seqs=s.load_development(root)
    fp_df,fp_hash=s.development_fingerprint(ids,seqs)

    bound={}
    for rel in CODE_FILES+PARENT_FILES:
        p=s.require(root/rel,rel)
        bound[rel]=s.sha256_file(p)

    lock={
        "stage":s.STAGE,
        "version":s.VERSION,
        "status":"LOCKED_BEFORE_SIMILARITY_ANALYSIS",
        "created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "performance_anchor":"T4 + D1 FROZEN",
        "probability_source":"RAW T4",
        "parent_uncertainty_decision":"SELECTIVE_UNCERTAINTY_SIGNAL_SUPPORTED",
        "performance_search":"CLOSED",
        "dataset_signature_sha256":s.EXPECTED_DATASET_SIGNATURE,
        "development_sequence_fingerprint_sha256":fp_hash,
        "development_rows":len(ids),
        "development_positive":int((y==1).sum()),
        "development_negative":int((y==0).sum()),
        "similarity_spec":s.SIMILARITY_SPEC,
        "input_and_code_sha256":bound,
        "protected_benchmark_accessed":False,
    }
    lock["lock_payload_sha256"]=s.canonical_hash(lock)
    s.atomic_json(root/s.LOCK_REL,lock)
    print("ATTEMPT5 SIMILARITY-STRATIFIED ROBUSTNESS LOCK: CREATED")
    print(f"lock={root/s.LOCK_REL}")
    print(f"lock_payload_sha256={lock['lock_payload_sha256']}")
    print("Anchor                   : T4 + D1 FROZEN")
    print("Similarity               : equal-weight 2-mer + 3-mer cosine")
    print("Strata                   : train-support q25/q50/q75")
    print("New TabPFN training      : NONE")
    print("Protected benchmark      : NOT ACCESSED")
if __name__=="__main__": main()
