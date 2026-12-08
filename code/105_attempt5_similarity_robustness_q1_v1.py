#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import attempt5_similarity_common_v1 as s

def savefig_all(fig, stem: Path):
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=s.ROOT_DEFAULT)
    a=ap.parse_args();root=a.root.expanduser().resolve()
    lock=s.read_json(s.require(root/s.LOCK_REL))
    s.verify_self_hash(lock,"lock_payload_sha256")
    audit=s.read_json(s.require(root/s.AUDIT_REL/"ATTEMPT5_SIMILARITY_ROBUSTNESS_AUDIT.json"))
    if audit.get("status")!="PASS":
        raise s.SimilarityError("Similarity analysis not closed")
    pred=pd.read_csv(root/s.RESULT_REL/"SIMILARITY_SUPPORT_OOF.csv")
    fold=pd.read_csv(root/s.RESULT_REL/"TABLE_SIMILARITY_FOLD_SUMMARY.csv")
    strata=pd.read_csv(root/s.RESULT_REL/"TABLE_SIMILARITY_STRATUM_METRICS.csv")
    seeddf=pd.read_csv(root/s.RESULT_REL/"TABLE_SIMILARITY_SEED_SUMMARY.csv")
    rep=root/s.REPORT_REL;rep.mkdir(parents=True,exist_ok=True)

    # Primary descriptive table: mean ± fold SD per stratum.
    prim=[]
    for st in s.STRATA:
        g=strata[strata.similarity_stratum==st]
        prim.append({
            "similarity_stratum":st,
            "mean_n":float(g.n.mean()),
            "mean_error_rate":float(g.error_rate.mean()),"sd_error_rate":float(g.error_rate.std(ddof=1)),
            "mean_target_mcc":float(g.target_mcc.mean()),"sd_target_mcc":float(g.target_mcc.std(ddof=1)),
            "mean_auroc":float(g.auroc.mean()),"mean_auprc":float(g.auprc.mean()),
            "mean_sensitivity":float(g.sensitivity.mean()),"mean_specificity":float(g.specificity.mean()),
            "mean_D1_logit_margin":float(g.mean_D1_logit_margin.mean()),
            "mean_support_similarity":float(g.mean_support_similarity.mean()),
        })
    primary=pd.DataFrame(prim)
    s.atomic_csv(rep/"TABLE_SIMILARITY_PRIMARY_SUMMARY.csv",primary)
    s.atomic_csv(rep/"TABLE_SIMILARITY_FOLD_SUMMARY.csv",fold)
    s.atomic_csv(rep/"TABLE_SIMILARITY_STRATUM_METRICS.csv",strata)
    s.atomic_csv(rep/"TABLE_SIMILARITY_SEED_SUMMARY.csv",seeddf)

    boot=s.bootstrap_cluster_metrics(pred,s.BOOT_REPS,s.BOOT_SEED)
    s.atomic_json(rep/"SIMILARITY_CLUSTER_BOOTSTRAP.json",boot)

    labels=["S1 low","S2","S3","S4 high"];x=np.arange(4)
    fig,ax=plt.subplots(figsize=(7.0,4.6))
    ax.errorbar(x,primary.mean_error_rate,yerr=primary.sd_error_rate,fmt="o-",capsize=4)
    ax.set_xticks(x,labels);ax.set_ylabel("Error rate");ax.set_xlabel("Fold-specific training-support stratum")
    ax.set_title("Error rate across sequence-support strata\n(error bars: outer-fold SD)")
    ax.grid(axis="y",alpha=.25);fig.tight_layout()
    savefig_all(fig,rep/"FIG_SIMILARITY_ERROR_BY_STRATUM")

    fig,ax=plt.subplots(figsize=(7.0,4.6))
    ax.errorbar(x,primary.mean_target_mcc,yerr=primary.sd_target_mcc,fmt="o-",capsize=4)
    ax.set_xticks(x,labels);ax.set_ylabel("Retrospective stratum target-prior MCC")
    ax.set_xlabel("Fold-specific training-support stratum")
    ax.set_title("Frozen T4+D1 performance by sequence support\n(error bars: outer-fold SD)")
    ax.grid(axis="y",alpha=.25);fig.tight_layout()
    savefig_all(fig,rep/"FIG_SIMILARITY_TARGET_MCC_BY_STRATUM")

    fig,ax=plt.subplots(figsize=(7.0,4.6))
    vals=[pred.loc[pred.similarity_stratum==st,"confidence_logit_margin"].to_numpy(float) for st in s.STRATA]
    ax.boxplot(vals,labels=labels,showfliers=False)
    ax.set_ylabel("Frozen D1 absolute logit margin")
    ax.set_xlabel("Fold-specific training-support stratum")
    ax.set_title("Model confidence across sequence-support strata")
    fig.tight_layout();savefig_all(fig,rep/"FIG_SIMILARITY_CONFIDENCE_BY_STRATUM")

    fig,ax=plt.subplots(figsize=(7.0,4.6))
    ax.scatter(np.arange(1,len(fold)+1),fold.similarity_error_detection_auroc.to_numpy(float),s=22)
    ax.axhline(.5,ls="--",lw=1)
    ax.set_xlabel("Outer evaluation (25 total)");ax.set_ylabel("Error-detection AUROC using -support similarity")
    ax.set_title("Does low sequence support identify errors?")
    ax.grid(axis="y",alpha=.25);fig.tight_layout()
    savefig_all(fig,rep/"FIG_SIMILARITY_ERROR_DETECTION_AUROC")

    fig,ax=plt.subplots(figsize=(7.0,4.6))
    ax.scatter(np.arange(1,len(fold)+1),fold.low_similarity_uncertainty_error_auroc.to_numpy(float),s=22)
    ax.axhline(.5,ls="--",lw=1)
    ax.set_xlabel("Outer evaluation (25 total)");ax.set_ylabel("Error-detection AUROC within S1_LOW")
    ax.set_title("Frozen uncertainty signal within low-similarity cases")
    ax.grid(axis="y",alpha=.25);fig.tight_layout()
    savefig_all(fig,rep/"FIG_LOW_SIMILARITY_UNCERTAINTY_AUROC")

    fig,ax=plt.subplots(figsize=(7.0,4.6))
    correct=pred.loc[pred.error==0,"support_similarity"].to_numpy(float)
    wrong=pred.loc[pred.error==1,"support_similarity"].to_numpy(float)
    ax.boxplot([correct,wrong],labels=["Correct","Error"],showfliers=False)
    ax.set_ylabel("Nearest outer-training k-mer support similarity")
    ax.set_title("Training-support similarity by prediction correctness")
    fig.tight_layout();savefig_all(fig,rep/"FIG_SIMILARITY_BY_CORRECTNESS")

    closure={
        "stage":s.STAGE,
        "scope":"five-seed frozen T4+D1 sequence-support stratified robustness",
        "completed_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "similarity_risk_decision":audit["similarity_risk_decision"],
        "low_similarity_uncertainty_decision":audit["low_similarity_uncertainty_decision"],
        "similarity_claim_guardrail":"k-mer neighborhood support similarity; not sequence identity and not an independent external-domain test",
        "bootstrap":boot,
        "new_model_training_performed":False,
        "protected_benchmark_accessed":False,
    }
    s.atomic_json(rep/"SIMILARITY_Q1_CLOSURE.json",closure)

    assets=[p for p in rep.iterdir() if p.is_file() and p.name!="Q1_ASSET_MANIFEST.json"]
    manifest={
        "stage":s.STAGE,
        "asset_count":len(assets),
        "assets":{p.name:{"sha256":s.sha256_file(p),"bytes":p.stat().st_size} for p in sorted(assets)},
        "figures":"PNG 600 DPI + vector PDF + SVG",
        "protected_benchmark_accessed":False,
    }
    s.atomic_json(rep/"Q1_ASSET_MANIFEST.json",manifest)
    # Re-read after manifest creation for stable count.
    print("ATTEMPT5 SIMILARITY-STRATIFIED ROBUSTNESS Q1 ASSETS: PASS")
    print(f"Assets   : {manifest['asset_count']}")
    print("Figures  : PNG 600 DPI + vector PDF + SVG")
    print(f"Similarity decision : {audit['similarity_risk_decision']}")
    print(f"Low-sim uncertainty : {audit['low_similarity_uncertainty_decision']}")
    print("Protected benchmark : NOT ACCESSED")
if __name__=="__main__": main()
