#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import attempt5_similarity_common_v1 as s

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=s.ROOT_DEFAULT)
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test:
        s.self_test(); return
    root=a.root.expanduser().resolve()
    lock=s.read_json(s.require(root/s.LOCK_REL,"similarity lock"))
    s.verify_self_hash(lock,"lock_payload_sha256")
    s.load_parent_uncertainty(root)
    _,_,_,ids,seqs=s.load_development(root)
    fp,fp_hash=s.development_fingerprint(ids,seqs)
    if fp_hash!=lock["development_sequence_fingerprint_sha256"]:
        raise s.SimilarityError("Development sequence fingerprint drift")

    if (root/s.CACHE_AUDIT_REL).exists():
        s.load_cache(root)
        print("ATTEMPT5 SIMILARITY SUPPORT CACHE: REUSE VERIFIED")
        print("Protected benchmark: NOT ACCESSED")
        return

    X=s.kmer23_matrix(seqs)
    idx,sim=s.exact_topk_neighbors(X,s.TOP_K,s.BLOCK_SIZE)
    s.atomic_npz(root/s.TOPK_REL,neighbor_index=idx,neighbor_similarity=sim)
    s.atomic_csv(root/s.FINGERPRINT_REL,fp)

    audit={
        "stage":s.STAGE,
        "version":s.VERSION,
        "status":"PASS",
        "created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256":lock["lock_payload_sha256"],
        "dataset_signature_sha256":s.EXPECTED_DATASET_SIGNATURE,
        "development_sequence_fingerprint_sha256":fp_hash,
        "rows":s.EXPECTED_ROWS,
        "top_k":s.TOP_K,
        "similarity":"equal-weight contiguous 2-mer + 3-mer cosine",
        "labels_used_for_similarity":False,
        "model_training_performed":False,
        "protected_benchmark_accessed":False,
        "artifact_sha256":{
            str(s.TOPK_REL):s.sha256_file(root/s.TOPK_REL),
            str(s.FINGERPRINT_REL):s.sha256_file(root/s.FINGERPRINT_REL),
        },
    }
    s.atomic_json(root/s.CACHE_AUDIT_REL,audit)
    s.load_cache(root)
    print("\nATTEMPT5 SIMILARITY SUPPORT CACHE: PASS")
    print(f"Rows                     : {s.EXPECTED_ROWS}")
    print(f"Top neighbors / row      : {s.TOP_K}")
    print("Metric                   : equal-weight 2-mer + 3-mer cosine")
    print("Labels used              : NO")
    print("New model training       : NONE")
    print("Protected benchmark      : NOT ACCESSED")
if __name__=="__main__": main()
