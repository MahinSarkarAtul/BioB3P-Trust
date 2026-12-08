#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import attempt5_similarity_common_v1 as s

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=s.ROOT_DEFAULT)
    a=ap.parse_args(); root=a.root.expanduser().resolve()
    s.self_test()
    lock=s.read_json(s.require(root/s.LOCK_REL,"similarity lock"))
    s.verify_self_hash(lock,"lock_payload_sha256")
    if lock.get("status")!="LOCKED_BEFORE_SIMILARITY_ANALYSIS":
        raise s.SimilarityError("Similarity lock status drift")
    if lock.get("protected_benchmark_accessed") is not False:
        raise s.SimilarityError("Similarity lock benchmark guardrail failed")

    s.load_parent_uncertainty(root)
    _,_,y,ids,seqs=s.load_development(root)
    _,fp_hash=s.development_fingerprint(ids,seqs)
    if fp_hash!=lock.get("development_sequence_fingerprint_sha256"):
        raise s.SimilarityError("Development sequence fingerprint drift after lock")

    for rel,wanted in lock.get("input_and_code_sha256",{}).items():
        got=s.sha256_file(s.require(root/rel,rel))
        if got!=wanted:
            raise s.SimilarityError(f"Locked input/code drift: {rel}")

    u=s.load_uncertainty_oof(root,ids,y)
    if int(u.error.sum())<=0:
        raise s.SimilarityError("Unexpected zero-error OOF evidence")
    # Existing fold assignments define held-out rows; no new splitting is allowed.
    for seed in s.SEEDS:
        g=u[u.seed.astype(int)==seed]
        counts=g.groupby("outer_fold").size().to_dict()
        if set(counts)!=set(range(1,6)) or sum(counts.values())!=s.EXPECTED_ROWS:
            raise s.SimilarityError(f"Outer-fold coverage drift seed={seed}")

    print("ATTEMPT5 SIMILARITY-STRATIFIED ROBUSTNESS PREFLIGHT: PASS")
    print(f"Lock payload              : {lock['lock_payload_sha256']}")
    print("Development sequences     : 7121 VERIFIED / fingerprint-bound")
    print("Frozen uncertainty OOF    : 35605 VERIFIED")
    print("Outer folds               : existing 25 frozen evaluations")
    print("Similarity labels         : NOT USED to define support")
    print("New TabPFN training       : NONE")
    print("Protected benchmark       : NOT ACCESSED")
if __name__=="__main__": main()
