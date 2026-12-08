#!/usr/bin/env python3
from __future__ import annotations
import argparse, datetime
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
import attempt5_reliability_common_v1 as r

VIEWS=("SOURCE_RAW","SOURCE_TEMP","TARGET_SHIFT","TARGET_TEMP")

def prefixed(prefix:str,d:dict)->dict: return {f"{prefix}_{k}":v for k,v in d.items()}

def pooled_metrics(g:pd.DataFrame,pcol:str,weights_target:bool)->dict:
    y=g.label.to_numpy(np.int8);p=g[pcol].to_numpy(float);w=r.target_weights(y) if weights_target else None
    return r.proper_metrics(y,p,w)

def run(root:Path)->None:
    lock=r.read_json(r.require(root/r.LOCK_REL)); lock_hash=r.verify_self_hash(lock,"lock_payload_sha256")
    parents=r.load_parent_chain(root,verify_state_hashes=True)
    oof,y,row_ids=r.load_t4_oof(root);pair=pd.read_csv(root/r.D1_PAIRED_REL)
    folds=[];pred_rows=[];params=[]
    for seed in r.SEEDS:
        splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
        for fold,(tr,va) in enumerate(splits,start=1):
            g=oof[(oof.seed.astype(int)==seed)&(oof.outer_fold.astype(int)==fold)].copy().sort_values("row_index")
            if g.row_index.astype(int).tolist()!=sorted(map(int,va.tolist())): raise r.ReliabilityError("Outer split mismatch")
            inner=r.read_inner_oof(root,parents["d1_lock"],seed,fold,tr); ytr=y[tr]
            pr=pair[(pair.seed.astype(int)==seed)&(pair.outer_fold.astype(int)==fold)]
            if len(pr)!=1: raise r.ReliabilityError("Missing D1 fold threshold")
            d1=float(pr.iloc[0].D1_threshold); re,_=r.target_threshold(ytr,inner)
            if not np.isclose(d1,re,atol=1e-12,rtol=0): raise r.ReliabilityError("D1 threshold drift")
            source_prior=float(np.mean(ytr))
            ts,ms=r.fit_temperature(ytr,inner)
            inner_shift=r.apply_prior_shift(inner,source_prior,r.TARGET_PRIOR); tw=r.target_weights(ytr,r.TARGET_PRIOR)
            tt,mt=r.fit_temperature_from_logits(ytr,r.logit(inner)+r.prior_shift_delta(source_prior,r.TARGET_PRIOR),tw)
            raw=g.probability.to_numpy(float); src_temp=r.apply_temperature(raw,ts); tgt_shift=r.apply_prior_shift(raw,source_prior,r.TARGET_PRIOR); tgt_temp=r.apply_target_temperature(raw,source_prior,tt,r.TARGET_PRIOR)
            t_raw=d1;t_src=r.transform_threshold_source(d1,ts);t_shift=r.transform_threshold_target(d1,source_prior,None);t_tgt=r.transform_threshold_target(d1,source_prior,tt)
            base_pred=raw>=t_raw
            for q,tq in [(src_temp,t_src),(tgt_shift,t_shift),(tgt_temp,t_tgt)]:
                if not np.array_equal(base_pred,q>=tq): raise r.ReliabilityError(f"D1 decision invariance failure {seed}/{fold}")
            if not (np.isclose(r.roc_auc_score(g.label,raw),r.roc_auc_score(g.label,src_temp),atol=1e-12) and np.isclose(r.roc_auc_score(g.label,raw),r.roc_auc_score(g.label,tgt_temp),atol=1e-12)):
                raise r.ReliabilityError("Monotone calibration changed AUROC")
            yy=g.label.to_numpy(np.int8); target_w=r.target_weights(yy)
            pm={
              "SOURCE_RAW":r.proper_metrics(yy,raw,None),"SOURCE_TEMP":r.proper_metrics(yy,src_temp,None),
              "TARGET_SHIFT":r.proper_metrics(yy,tgt_shift,target_w),"TARGET_TEMP":r.proper_metrics(yy,tgt_temp,target_w),
            }
            dm=r.decision_metrics(yy,raw,d1)
            row={"seed":seed,"outer_fold":fold,"source_prior_outer_train":source_prior,"D1_threshold_raw":d1,"SOURCE_TEMP_threshold":t_src,"TARGET_SHIFT_threshold":t_shift,"TARGET_TEMP_threshold":t_tgt}
            for v in VIEWS: row.update(prefixed(v,pm[v]))
            row.update(prefixed("D1",dm))
            row["source_delta_logloss"]=pm["SOURCE_TEMP"]["logloss"]-pm["SOURCE_RAW"]["logloss"]
            row["source_delta_brier"]=pm["SOURCE_TEMP"]["brier"]-pm["SOURCE_RAW"]["brier"]
            row["target_delta_logloss"]=pm["TARGET_TEMP"]["logloss"]-pm["TARGET_SHIFT"]["logloss"]
            row["target_delta_brier"]=pm["TARGET_TEMP"]["brier"]-pm["TARGET_SHIFT"]["brier"]
            folds.append(row)
            params.append({"seed":seed,"outer_fold":fold,"source_prior_outer_train":source_prior,"source_temperature":ts,"source_inner_objective":ms["objective"],"target_temperature":tt,"target_inner_objective":mt["objective"],"prior_logit_shift":r.prior_shift_delta(source_prior,r.TARGET_PRIOR),"D1_threshold_raw":d1,"SOURCE_TEMP_threshold":t_src,"TARGET_SHIFT_threshold":t_shift,"TARGET_TEMP_threshold":t_tgt})
            idx=g.row_index.to_numpy(np.int64)
            for j,gi in enumerate(idx):
                pred_rows.append({"seed":seed,"outer_fold":fold,"row_index":int(gi),"row_id":row_ids[int(gi)],"label":int(yy[j]),"raw_probability":float(raw[j]),"source_temp_probability":float(src_temp[j]),"target_shift_probability":float(tgt_shift[j]),"target_temp_probability":float(tgt_temp[j]),"D1_threshold_raw":d1,"source_temp_threshold":t_src,"target_shift_threshold":t_shift,"target_temp_threshold":t_tgt,"D1_pred_label":int(base_pred[j])})
            print(f"PASS seed={seed} fold={fold} | Tsrc={ts:.4f} Ttarget={tt:.4f} | ΔLLsrc={row['source_delta_logloss']:+.6f} ΔLLtarget={row['target_delta_logloss']:+.6f}")
    fold_df=pd.DataFrame(folds).sort_values(["seed","outer_fold"]).reset_index(drop=True); pred=pd.DataFrame(pred_rows).sort_values(["seed","row_index"]).reset_index(drop=True); par=pd.DataFrame(params).sort_values(["seed","outer_fold"]).reset_index(drop=True)
    if len(pred)!=r.EXPECTED_ROWS*5 or pred.duplicated(["seed","row_index"]).any(): raise r.ReliabilityError("Reliability OOF cardinality failure")
    # Seed-level pooled proper-score deltas.
    seeds=[]
    for seed,g in pred.groupby("seed",sort=True):
        sr=pooled_metrics(g,"raw_probability",False);sc=pooled_metrics(g,"source_temp_probability",False);tr=pooled_metrics(g,"target_shift_probability",True);tc=pooled_metrics(g,"target_temp_probability",True)
        seeds.append({"seed":int(seed),"source_raw_logloss":sr["logloss"],"source_temp_logloss":sc["logloss"],"source_delta_logloss":sc["logloss"]-sr["logloss"],"source_raw_brier":sr["brier"],"source_temp_brier":sc["brier"],"source_delta_brier":sc["brier"]-sr["brier"],"target_shift_logloss":tr["logloss"],"target_temp_logloss":tc["logloss"],"target_delta_logloss":tc["logloss"]-tr["logloss"],"target_shift_brier":tr["brier"],"target_temp_brier":tc["brier"],"target_delta_brier":tc["brier"]-tr["brier"]})
    seed_df=pd.DataFrame(seeds)
    source_gate=r.gate_from_tables(fold_df,seed_df,"source");target_gate=r.gate_from_tables(fold_df,seed_df,"target")
    audit={"stage":r.STAGE,"version":r.VERSION,"status":"PASS","completed_local":datetime.datetime.now().astimezone().isoformat(timespec="seconds"),"lock_payload_sha256":lock_hash,"performance_anchor":"T4 + D1","performance_search":"CLOSED","folds":25,"oof_records":int(len(pred)),"source_calibration_gate":source_gate,"target_calibration_gate":target_gate,"source_calibration_decision":"RETAIN_SOURCE_TEMPERATURE" if source_gate["pass"] else "DO_NOT_RETAIN_SOURCE_TEMPERATURE","target_calibration_decision":"RETAIN_TARGET_PRIOR_TEMPERATURE" if target_gate["pass"] else "DO_NOT_RETAIN_TARGET_PRIOR_TEMPERATURE","hard_decision_policy":"T4 + D1 UNCHANGED","hard_decision_invariance_records":int(len(pred)),"new_model_training_performed":False,"protected_benchmark_accessed":False}
    out=root/r.RESULT_REL; aud=root/r.AUDIT_REL
    r.atomic_csv(out/"TABLE_RELIABILITY_FOLD_METRICS.csv",fold_df);r.atomic_csv(out/"TABLE_RELIABILITY_SEED_SUMMARY.csv",seed_df);r.atomic_csv(out/"TABLE_RELIABILITY_CALIBRATION_PARAMETERS.csv",par);r.atomic_csv(out/"RELIABILITY_OOF_PREDICTIONS.csv",pred);r.atomic_json(aud/"ATTEMPT5_FINAL_ANCHOR_RELIABILITY_AUDIT.json",audit)
    print("\nATTEMPT5 FINAL ANCHOR CALIBRATION/RELIABILITY: PASS")
    print(f"Source decision : {audit['source_calibration_decision']}")
    print(f"Target decision : {audit['target_calibration_decision']}")
    print("T4+D1 hard labels: 35605/35605 invariant")
    print("New TabPFN training: NONE")
    print("Protected benchmark: NOT ACCESSED")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=r.ROOT_DEFAULT);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:r.self_test();return
    run(a.root.expanduser().resolve())
if __name__=="__main__":main()
