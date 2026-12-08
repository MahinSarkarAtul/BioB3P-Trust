#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import attempt5_similarity_common_v1 as s

def stratum_metrics(g: pd.DataFrame) -> dict:
    d=s.decision_metrics(g.label.to_numpy(int),g.D1_pred_label.to_numpy(int))
    r=s.ranking_metrics(g.label.to_numpy(int),g.raw_probability.to_numpy(float))
    d.update(r)
    d["mean_support_similarity"]=float(g.support_similarity.mean())
    d["median_support_similarity"]=float(g.support_similarity.median())
    d["mean_D1_logit_margin"]=float(g.confidence_logit_margin.mean())
    return d

def seed_pooled_summary(g: pd.DataFrame) -> dict:
    er_auc=s.safe_error_auroc(g.error.to_numpy(int),-g.support_similarity.to_numpy(float))
    s1=g[g.similarity_stratum=="S1_LOW"]
    s4=g[g.similarity_stratum=="S4_HIGH"]
    low_u=s.safe_error_auroc(s1.error.to_numpy(int),-s1.confidence_logit_margin.to_numpy(float))
    return {
        "similarity_error_detection_auroc":er_auc,
        "error_rate_S1":float(s1.error.mean()),
        "error_rate_S4":float(s4.error.mean()),
        "delta_error_S1_minus_S4":float(s1.error.mean()-s4.error.mean()),
        "target_mcc_S1":s.decision_metrics(s1.label,s1.D1_pred_label)["target_mcc"],
        "target_mcc_S4":s.decision_metrics(s4.label,s4.D1_pred_label)["target_mcc"],
        "low_similarity_uncertainty_error_auroc":low_u,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=s.ROOT_DEFAULT)
    a=ap.parse_args(); root=a.root.expanduser().resolve()

    lock=s.read_json(s.require(root/s.LOCK_REL,"similarity lock"))
    s.verify_self_hash(lock,"lock_payload_sha256")
    s.load_parent_uncertainty(root)
    _,_,y,ids,seqs=s.load_development(root)
    u=s.load_uncertainty_oof(root,ids,y)
    cache_audit,top_idx,top_sim=s.load_cache(root)
    if cache_audit.get("lock_payload_sha256")!=lock["lock_payload_sha256"]:
        raise s.SimilarityError("Similarity cache is not bound to this lock")

    pred_parts=[]; fold_rows=[]; stratum_rows=[]
    for seed in s.SEEDS:
      gu=u[u.seed.astype(int)==seed].copy()
      for fold in range(1,s.N_OUTER+1):
        g=gu[gu.outer_fold.astype(int)==fold].sort_values("row_index").copy()
        val_idx=g.row_index.to_numpy(np.int64)
        fs=s.fold_support(top_idx,top_sim,val_idx)
        g["support_similarity"]=fs["val_similarity"]
        g["nearest_train_row_index"]=fs["val_nearest_idx"]
        g["nearest_train_row_id"]=ids[fs["val_nearest_idx"]]
        g["train_support_q25"]=fs["q25"];g["train_support_q50"]=fs["q50"];g["train_support_q75"]=fs["q75"]
        g["similarity_stratum"]=fs["val_stratum"]
        if not np.array_equal(g.row_index.to_numpy(np.int64),val_idx):
            raise s.SimilarityError("Row ordering drift after support construction")
        counts=g.similarity_stratum.value_counts().to_dict()
        for st in s.STRATA:
            if int(counts.get(st,0))<20:
                raise s.SimilarityError(f"Insufficient rows in {st} seed={seed} fold={fold}: {counts.get(st,0)}")
        sim_auc=s.safe_error_auroc(g.error.to_numpy(int),-g.support_similarity.to_numpy(float))
        s1=g[g.similarity_stratum=="S1_LOW"];s4=g[g.similarity_stratum=="S4_HIGH"]
        low_u=s.safe_error_auroc(s1.error.to_numpy(int),-s1.confidence_logit_margin.to_numpy(float))
        m1=s.decision_metrics(s1.label,s1.D1_pred_label);m4=s.decision_metrics(s4.label,s4.D1_pred_label)
        fold_rows.append({
            "seed":seed,"outer_fold":fold,
            "q25":fs["q25"],"q50":fs["q50"],"q75":fs["q75"],
            "similarity_error_detection_auroc":sim_auc,
            "delta_error_S1_minus_S4":float(s1.error.mean()-s4.error.mean()),
            "delta_target_mcc_S1_minus_S4":float(m1["target_mcc"]-m4["target_mcc"]),
            "low_similarity_uncertainty_error_auroc":low_u,
            "spearman_similarity_vs_confidence":s.safe_spearman(g.support_similarity,g.confidence_logit_margin),
            "n_S1":len(s1),"n_S2":int((g.similarity_stratum=="S2_MIDLOW").sum()),
            "n_S3":int((g.similarity_stratum=="S3_MIDHIGH").sum()),"n_S4":len(s4),
        })
        for st in s.STRATA:
            z=g[g.similarity_stratum==st]
            row={"seed":seed,"outer_fold":fold,"similarity_stratum":st}
            row.update(stratum_metrics(z));stratum_rows.append(row)
        pred_parts.append(g)
        print(
            f"PASS seed={seed} fold={fold} | SimErrAUROC={sim_auc:.4f} "
            f"ΔErr(S1-S4)={float(s1.error.mean()-s4.error.mean()):+.4f} "
            f"LowSimUQ_AUROC={low_u:.4f}",
            flush=True,
        )

    pred=pd.concat(pred_parts,ignore_index=True).sort_values(["seed","row_index"]).reset_index(drop=True)
    fold_df=pd.DataFrame(fold_rows).sort_values(["seed","outer_fold"]).reset_index(drop=True)
    stratum_df=pd.DataFrame(stratum_rows).sort_values(["seed","outer_fold","similarity_stratum"]).reset_index(drop=True)
    seed_rows=[]
    for seed,g in pred.groupby("seed",sort=True):
        r={"seed":int(seed)};r.update(seed_pooled_summary(g));seed_rows.append(r)
    seed_df=pd.DataFrame(seed_rows)

    sim_auc_mean=float(fold_df.similarity_error_detection_auroc.mean())
    sim_auc_wins=int((fold_df.similarity_error_detection_auroc>0.5).sum())
    delta_err_mean=float(fold_df.delta_error_S1_minus_S4.mean())
    delta_err_fold_wins=int((fold_df.delta_error_S1_minus_S4>0).sum())
    delta_err_seed_wins=int((seed_df.delta_error_S1_minus_S4>0).sum())
    sim_supported=(
        sim_auc_mean>0.5 and sim_auc_wins>=15 and delta_err_mean>0 and
        delta_err_fold_wins>=15 and delta_err_seed_wins>=4
    )
    sim_decision="SIMILARITY_RISK_SIGNAL_SUPPORTED" if sim_supported else "SIMILARITY_RISK_SIGNAL_NOT_SUPPORTED"

    low_u_mean=float(fold_df.low_similarity_uncertainty_error_auroc.mean())
    low_u_fold_wins=int((fold_df.low_similarity_uncertainty_error_auroc>0.5).sum())
    low_u_seed_wins=int((seed_df.low_similarity_uncertainty_error_auroc>0.5).sum())
    low_u_supported=low_u_mean>0.5 and low_u_fold_wins>=15 and low_u_seed_wins>=4
    low_u_decision=(
        "UNCERTAINTY_REMAINS_INFORMATIVE_IN_LOW_SIMILARITY"
        if low_u_supported else "LOW_SIMILARITY_UNCERTAINTY_NOT_SUPPORTED"
    )

    audit={
        "stage":s.STAGE,"version":s.VERSION,"status":"PASS",
        "completed_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256":lock["lock_payload_sha256"],
        "performance_anchor":"T4 + D1",
        "new_model_training_performed":False,
        "similarity_metric":"equal-weight contiguous 2-mer + 3-mer cosine",
        "labels_used_to_define_similarity_or_strata":False,
        "similarity_risk_decision":sim_decision,
        "similarity_risk_gate":{
            "mean_fold_error_detection_auroc":sim_auc_mean,
            "error_detection_fold_wins_gt_0_5":sim_auc_wins,
            "mean_fold_delta_error_S1_minus_S4":delta_err_mean,
            "S1_worse_error_fold_wins":delta_err_fold_wins,
            "S1_worse_error_seed_wins":delta_err_seed_wins,
            "pass":bool(sim_supported),
        },
        "low_similarity_uncertainty_decision":low_u_decision,
        "low_similarity_uncertainty_gate":{
            "mean_fold_error_detection_auroc":low_u_mean,
            "fold_wins_gt_0_5":low_u_fold_wins,
            "seed_wins_gt_0_5":low_u_seed_wins,
            "pass":bool(low_u_supported),
        },
        "protected_benchmark_accessed":False,
    }
    out=root/s.RESULT_REL; aud=root/s.AUDIT_REL
    s.atomic_csv(out/"SIMILARITY_SUPPORT_OOF.csv",pred)
    s.atomic_csv(out/"TABLE_SIMILARITY_FOLD_SUMMARY.csv",fold_df)
    s.atomic_csv(out/"TABLE_SIMILARITY_STRATUM_METRICS.csv",stratum_df)
    s.atomic_csv(out/"TABLE_SIMILARITY_SEED_SUMMARY.csv",seed_df)
    s.atomic_json(aud/"ATTEMPT5_SIMILARITY_ROBUSTNESS_AUDIT.json",audit)

    print("\nATTEMPT5 SIMILARITY-STRATIFIED ROBUSTNESS: PASS")
    print(f"Similarity decision       : {sim_decision}")
    print(f"Mean similarity ErrAUROC  : {sim_auc_mean:.6f} ({sim_auc_wins}/25 folds > 0.5)")
    print(f"Mean Δerror S1-S4         : {delta_err_mean:+.6f} ({delta_err_fold_wins}/25 folds; {delta_err_seed_wins}/5 seeds)")
    print(f"Low-sim uncertainty       : {low_u_decision}")
    print(f"Mean low-sim UQ ErrAUROC  : {low_u_mean:.6f} ({low_u_fold_wins}/25 folds > 0.5; {low_u_seed_wins}/5 seeds)")
    print("New TabPFN training       : NONE")
    print("Protected benchmark       : NOT ACCESSED")
if __name__=="__main__": main()
