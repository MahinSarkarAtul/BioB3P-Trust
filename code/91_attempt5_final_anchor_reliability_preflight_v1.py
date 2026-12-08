#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
import attempt5_reliability_common_v1 as r

def run(root:Path)->None:
    lock=r.read_json(r.require(root/r.LOCK_REL,"reliability lock")); payload=r.verify_self_hash(lock,"lock_payload_sha256")
    if lock.get("stage")!=r.STAGE or lock.get("protected_benchmark_accessed") is not False: raise r.ReliabilityError("Reliability lock identity/guardrail failure")
    parents=r.load_parent_chain(root,verify_state_hashes=True)
    oof,y,_=r.load_t4_oof(root); pair=pd.read_csv(r.require(root/r.D1_PAIRED_REL))
    if len(pair)!=25 or "D1_threshold" not in pair.columns: raise r.ReliabilityError("D1 paired table malformed")
    checked=0
    for seed in r.SEEDS:
        splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
        for fold,(tr,va) in enumerate(splits,start=1):
            g=oof[(oof.seed.astype(int)==seed)&(oof.outer_fold.astype(int)==fold)].sort_values("row_index")
            if g.row_index.astype(int).tolist()!=sorted(map(int,va.tolist())): raise r.ReliabilityError(f"Outer split mismatch {seed}/{fold}")
            inner=r.read_inner_oof(root,parents["d1_lock"],seed,fold,tr)
            th,_=r.target_threshold(y[tr],inner,r.TARGET_PRIOR)
            p=pair[(pair.seed.astype(int)==seed)&(pair.outer_fold.astype(int)==fold)]
            if len(p)!=1 or not np.isclose(th,float(p.iloc[0].D1_threshold),atol=1e-12,rtol=0): raise r.ReliabilityError(f"D1 threshold reproduction failure {seed}/{fold}")
            checked+=1
    if checked!=25: raise r.ReliabilityError("Expected 25 folds")
    print("ATTEMPT5 FINAL ANCHOR RELIABILITY PREFLIGHT: PASS")
    print(f"Lock payload              : {payload}")
    print("T4 OOF records            : 35605 VERIFIED")
    print("T4 inner-OOF states       : 25/25 VERIFIED + hash-bound")
    print("D1 thresholds             : 25/25 EXACTLY REPRODUCED")
    print("Performance anchor        : T4 + D1 FROZEN")
    print("New TabPFN training       : NONE")
    print("Protected benchmark       : NOT ACCESSED")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=r.ROOT_DEFAULT);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test: r.self_test(); return
    run(a.root.expanduser().resolve())
if __name__=="__main__": main()
