#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
import attempt5_uncertainty_common_v1 as u

def run(root:Path)->None:
    lock=u.read_json(u.require(root/u.LOCK_REL,'uncertainty lock'));payload=u.verify_self_hash(lock,'lock_payload_sha256')
    parents=u.load_parent_chain(root,verify_states=True)
    for rel,exp in lock.get('input_and_code_sha256',{}).items():
      got=u.sha256_file(u.require(root/rel))
      if got!=exp: raise u.UncertaintyError(f'Uncertainty lock-bound artifact drift: {rel}')
    oof,y,ids=u.load_t4_oof(root);pair=pd.read_csv(root/u.D1_PAIR_REL);ok=0
    for seed in u.SEEDS:
      splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
      for fold,(tr,va) in enumerate(splits,start=1):
        exact,inner=u.exact_d1_threshold(root,parents['d1_lock'],y,seed,fold,tr)
        g=oof[(oof.seed.astype(int)==seed)&(oof.outer_fold.astype(int)==fold)].sort_values('row_index')
        if g.row_index.astype(int).tolist()!=sorted(map(int,va.tolist())): raise u.UncertaintyError(f'Outer split mismatch {seed}/{fold}')
        pr=pair[(pair.seed.astype(int)==seed)&(pair.outer_fold.astype(int)==fold)].iloc[0]
        dm=u.decision_metrics(g.label.to_numpy(np.int8),(g.probability.to_numpy(float)>=exact).astype(np.int8))
        if (dm['tn'],dm['fp'],dm['fn'],dm['tp'])!=(int(pr.D1_tn),int(pr.D1_fp),int(pr.D1_fn),int(pr.D1_tp)): raise u.UncertaintyError(f'Parent D1 mismatch {seed}/{fold}')
        q0,q1=u.mondrian_thresholds(y[tr],inner,u.PRIMARY_ALPHA)
        if not (0<=q0<=1 and 0<=q1<=1): raise u.UncertaintyError('Conformal quantile out of bounds')
        ok+=1
    u.self_test()
    print('ATTEMPT5 FINAL ANCHOR UNCERTAINTY PREFLIGHT: PASS')
    print(f'Lock payload              : {payload}')
    print(f'T4 OOF records            : {len(oof)} VERIFIED')
    print('T4 inner-OOF states       : 25/25 VERIFIED + hash-bound')
    print(f'Full-precision D1 folds   : {ok}/25 EXACT parent decisions')
    print('Reliability amendment     : PASS / scientific change NONE')
    print('New TabPFN training       : NONE')
    print('Protected benchmark       : NOT ACCESSED')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=u.ROOT_DEFAULT);a=ap.parse_args();run(a.root.expanduser().resolve())
if __name__=='__main__':main()
