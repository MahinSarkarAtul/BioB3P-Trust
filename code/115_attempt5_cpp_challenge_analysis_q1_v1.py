#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from scipy.stats import spearmanr
import attempt5_deployment_challenge_common_v1 as c
def save(fig,stem):
 fig.tight_layout();fig.savefig(stem.with_suffix(".png"),dpi=600,bbox_inches="tight");fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight");fig.savefig(stem.with_suffix(".svg"),bbox_inches="tight");plt.close(fig)
def summary(g,label_claim):
 n=len(g);k=int(g.predicted_positive.sum());lo,hi=c.wilson(k,n)
 return {"group":label_claim,"n":n,"predicted_positive":k,"predicted_positive_fraction":k/n if n else float("nan"),"wilson95_low":lo,"wilson95_high":hi,"mean_probability":float(g.ensemble_probability.mean()) if n else float("nan"),"median_probability":float(g.ensemble_probability.median()) if n else float("nan"),"median_margin":float(g.d1_logit_margin.median()) if n else float("nan"),"mean_support":float(g.support_similarity.mean()) if n else float("nan")}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);a=ap.parse_args();root=a.root.expanduser().resolve()
 dl=c.read_json(c.require(root/c.DEPLOY_LOCK_REL));cl=c.read_json(c.require(root/c.CHALLENGE_LOCK_REL));pa=c.read_json(c.require(root/c.PRED_AUDIT_REL))
 if pa.get("status")!="PASS" or pa.get("challenge_tuning_performed") is not False:raise c.StageError("Prediction audit invalid")
 df=pd.read_csv(c.require(root/c.CHALLENGE_PRED_REL));rep=root/c.REPORT_DIR;rep.mkdir(parents=True,exist_ok=True)
 hard=df[df.effective_category=="HARD_NEGATIVE_CONFIRMED"].copy();cpp=df[df.effective_category=="CPP_CHALLENGE_ONLY"].copy()
 rows=[]
 if len(hard):rows.append(summary(hard,"HARD_NEGATIVE_CONFIRMED — predicted-positive fraction is FPR"))
 if len(cpp):rows.append(summary(cpp,"CPP_CHALLENGE_ONLY — predicted-positive fraction is descriptive, NOT FPR"))
 tab=pd.DataFrame(rows);c.atomic_csv(rep/"TABLE_CPP_CHALLENGE_PRIMARY_SUMMARY.csv",tab)
 # Per-support descriptive table.
 sr=[]
 for cat,g in df.groupby(["effective_category","deployment_support_stratum"],sort=True):
  rec=summary(g,f"{cat[0]} / {cat[1]}");rec["effective_category"]=cat[0];rec["deployment_support_stratum"]=cat[1];sr.append(rec)
 c.atomic_csv(rep/"TABLE_CPP_CHALLENGE_SUPPORT_STRATA.csv",pd.DataFrame(sr))
 # Associations are descriptive only.
 assoc={}
 for name,g in [("HARD_NEGATIVE_CONFIRMED",hard),("CPP_CHALLENGE_ONLY",cpp)]:
  if len(g)>=3:
   assoc[name]={"support_vs_probability_spearman":float(spearmanr(g.support_similarity,g.ensemble_probability).statistic),"support_vs_confidence_spearman":float(spearmanr(g.support_similarity,g.d1_logit_margin).statistic)}
 c.atomic_json(rep/"CPP_CHALLENGE_ASSOCIATIONS.json",assoc)
 # Figures
 groups=[g for g in [hard,cpp] if len(g)];labels=["Hard negative" if g is hard else "CPP challenge" for g in groups]
 if groups:
  fig,ax=plt.subplots(figsize=(7,4.6));ax.boxplot([g.ensemble_probability.to_numpy(float) for g in groups],tick_labels=labels,showfliers=False);ax.axhline(float(dl["deployment_decision_policy"]["threshold"]),ls="--",lw=1);ax.set_ylabel("Frozen deployment ensemble probability");ax.set_title("Frozen T4 deployment probabilities by challenge evidence class");save(fig,rep/"FIG_CPP_CHALLENGE_PROBABILITY_BY_CATEGORY")
  vals=[float(g.predicted_positive.mean()) for g in groups];fig,ax=plt.subplots(figsize=(7,4.6));ax.bar(labels,vals);ax.set_ylim(0,1);ax.set_ylabel("Predicted-positive fraction");ax.set_title("Frozen predicted-positive burden");save(fig,rep/"FIG_CPP_CHALLENGE_PREDICTED_POSITIVE_FRACTION")
  fig,ax=plt.subplots(figsize=(7,4.6))
  for g,l in zip(groups,labels):ax.scatter(g.support_similarity,g.ensemble_probability,s=24,label=l,alpha=.75)
  ax.axhline(float(dl["deployment_decision_policy"]["threshold"]),ls="--",lw=1);ax.set_xlabel("Full-development 2+3-mer support similarity");ax.set_ylabel("Frozen ensemble probability");ax.set_title("Challenge probability versus development support");ax.legend();save(fig,rep/"FIG_CPP_CHALLENGE_PROBABILITY_VS_SUPPORT")
  fig,ax=plt.subplots(figsize=(7,4.6));ax.boxplot([g.d1_logit_margin.to_numpy(float) for g in groups],tick_labels=labels,showfliers=False);ax.set_ylabel("Frozen D1 logit-margin confidence");ax.set_title("Decision-margin confidence by challenge evidence class");save(fig,rep/"FIG_CPP_CHALLENGE_MARGIN_BY_CATEGORY")
 audit={"stage":c.STAGE,"status":"PASS","completed_local":datetime.now().astimezone().isoformat(timespec="seconds"),"scientific_decision":"CHALLENGE_STRESS_TEST_COMPLETE_NO_TUNING","hard_negative_count":len(hard),"cpp_challenge_only_count":len(cpp),"hard_negative_metrics_claim":"predicted-positive fraction is false-positive rate only for HARD_NEGATIVE_CONFIRMED","cpp_claim_guardrail":"CPP_CHALLENGE_ONLY results are descriptive and are not classification error rates","deployment_anchor_changed":False,"challenge_tuning_performed":False,"protected_benchmark_accessed":False}
 c.atomic_json(root/c.ANALYSIS_AUDIT_REL,audit)
 assets=[p for p in rep.iterdir() if p.is_file() and p.name!="Q1_ASSET_MANIFEST.json"]
 c.atomic_json(rep/"Q1_ASSET_MANIFEST.json",{"stage":c.STAGE,"asset_count":len(assets),"assets":{p.name:{"sha256":c.sha256_file(p),"bytes":p.stat().st_size} for p in sorted(assets)},"figures":"PNG 600 DPI + vector PDF + SVG","protected_benchmark_accessed":False})
 print("ATTEMPT5 HARD-NEGATIVE/CPP CHALLENGE ANALYSIS/Q1: PASS")
 if len(hard):
  print(f"Confirmed hard negatives    : {len(hard)} | FPR={hard.predicted_positive.mean():.4f}")
 if len(cpp):
  print(f"CPP challenge-only          : {len(cpp)} | predicted-positive fraction={cpp.predicted_positive.mean():.4f} [descriptive]")
 print("Scientific decision        : CHALLENGE_STRESS_TEST_COMPLETE_NO_TUNING")
 print("Deployment anchor changed  : NO")
 print("Protected benchmark        : NOT ACCESSED")
if __name__=="__main__":main()
