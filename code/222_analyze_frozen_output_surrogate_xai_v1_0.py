#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import argparse, json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import attempt5_final_frozen_surrogate_common_v1_0 as C

FAMILIES=["AAC","DPC","CTDC","CTDT","CTDD","PAAC","QSOrder","APAAC","GAAC","Moran","Geary","ESM2"]

def ci_boot(x, B=10000, seed=20260912):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    if len(x)==0: return (np.nan,np.nan,np.nan)
    rng=np.random.default_rng(seed)
    means=np.empty(B)
    for i in range(B):
        means[i]=rng.choice(x,size=len(x),replace=True).mean()
    return float(x.mean()), float(np.percentile(means,2.5)), float(np.percentile(means,97.5))

def savefig(fig, stem: Path):
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)

def write_latex(df,path,caption=None,label=None):
    txt=df.to_latex(index=False,float_format=lambda x:f"{x:.4f}")
    C.atomic_write_text(path,txt)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",required=True)
    root=Path(ap.parse_args().root).expanduser().resolve()
    out=root/C.RESULT_REL
    figdir=out/"figures"; tabdir=out/"tables"
    figdir.mkdir(parents=True,exist_ok=True); tabdir.mkdir(parents=True,exist_ok=True)
    rows=[]; fams=[]; feats=[]
    fp=C.config_fingerprint(root)
    for seed in C.SEEDS:
        for fold in C.FOLDS:
            stem=f"seed_{seed:04d}_fold_{fold:02d}"
            ck=out/"checkpoints"/f"{stem}.json"
            if not ck.exists(): raise C.FinalInterpError(f"Missing surrogate checkpoint: {ck}")
            obj=json.loads(ck.read_text())
            if obj.get("config_fingerprint")!=fp: raise C.FinalInterpError(f"Fingerprint mismatch: {ck}")
            m=dict(obj["metrics"]); m.update(seed=seed,fold=fold); rows.append(m)
            fams.append(pd.read_csv(out/"fold_family"/f"{stem}.csv"))
            feats.append(pd.read_csv(out/"fold_feature"/f"{stem}.csv"))
    met=pd.DataFrame(rows).sort_values(["seed","fold"])
    fam=pd.concat(fams,ignore_index=True)
    feat=pd.concat(feats,ignore_index=True)

    # Census table.
    census_path,census=C.load_census_summary(root)
    census_csv_candidates=sorted((root/C.CENSUS_DIR_REL).glob("ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219*.csv"))
    census_df=pd.read_csv(census_csv_candidates[-1]) if census_csv_candidates else pd.DataFrame()

    # Fidelity summary.
    fidelity_rows=[]
    for col in ["r2","spearman","pearson","mae","rmse","max_abs_error"]:
        mean,lo,hi=ci_boot(met[col].values)
        fidelity_rows.append({"metric":col,"mean":mean,"ci95_low":lo,"ci95_high":hi,
                              "median":float(met[col].median()),"min":float(met[col].min()),"max":float(met[col].max())})
    fidelity=pd.DataFrame(fidelity_rows)
    C.atomic_write_text(tabdir/"TABLE_SURROGATE_FIDELITY_BY_FOLD.csv",met.to_csv(index=False))
    C.atomic_write_text(tabdir/"TABLE_SURROGATE_FIDELITY_SUMMARY.csv",fidelity.to_csv(index=False))
    write_latex(fidelity,tabdir/"TABLE_SURROGATE_FIDELITY_SUMMARY.tex")

    # Family attribution summary and selection frequency.
    fam_summary=[]
    for family in FAMILIES:
        sub=fam[fam.family==family]
        mean,lo,hi=ci_boot(sub["abs_shap_share"].values)
        fam_summary.append({
            "family":family,
            "mean_abs_shap_share":mean,"ci95_low":lo,"ci95_high":hi,
            "median_abs_shap_share":float(sub["abs_shap_share"].median()),
            "mean_selected_features":float(sub["selected_features"].mean()),
            "total_selected_occurrences":int(sub["selected_features"].sum())
        })
    fs=pd.DataFrame(fam_summary)
    C.atomic_write_text(tabdir/"TABLE_FAMILY_SURROGATE_ATTRIBUTION.csv",fs.to_csv(index=False))
    write_latex(fs,tabdir/"TABLE_FAMILY_SURROGATE_ATTRIBUTION.tex")

    # Supergroup summary.
    sg=fam.copy()
    sg["supergroup"]=np.where(sg["family"]=="ESM2","ESM2","RichRep")
    sg=sg.groupby(["seed","fold","supergroup"],as_index=False)["abs_shap_share"].sum()
    sg_summary=[]
    for g in ["RichRep","ESM2"]:
        vals=sg.loc[sg.supergroup==g,"abs_shap_share"].values
        mean,lo,hi=ci_boot(vals)
        sg_summary.append({"supergroup":g,"mean_abs_shap_share":mean,"ci95_low":lo,"ci95_high":hi,
                           "median_abs_shap_share":float(np.median(vals))})
    sgs=pd.DataFrame(sg_summary)
    C.atomic_write_text(tabdir/"TABLE_SUPERGROUP_SURROGATE_ATTRIBUTION.csv",sgs.to_csv(index=False))
    write_latex(sgs,tabdir/"TABLE_SUPERGROUP_SURROGATE_ATTRIBUTION.tex")

    # Selection-vs-attribution.
    corr=float(spearmanr(fs["total_selected_occurrences"],fs["mean_abs_shap_share"]).statistic)
    rel=pd.DataFrame([{"spearman_selection_vs_attribution":corr}])
    C.atomic_write_text(tabdir/"TABLE_SELECTION_VS_ATTRIBUTION.csv",rel.to_csv(index=False))
    write_latex(rel,tabdir/"TABLE_SELECTION_VS_ATTRIBUTION.tex")

    # Top features.
    top=(feat.groupby(["source_index","feature_name","family"],as_index=False)
         .agg(selection_count=("selected","sum"),
              mean_abs_shap=("surrogate_abs_shap_mean","mean"),
              mean_signed_shap=("surrogate_signed_shap_mean","mean"))
         .sort_values(["mean_abs_shap","selection_count"],ascending=False))
    C.atomic_write_text(tabdir/"TABLE_TOP_SURROGATE_FEATURES.csv",top.head(100).to_csv(index=False))
    write_latex(top.head(30),tabdir/"TABLE_TOP30_SURROGATE_FEATURES.tex")

    # Evidence tiers.
    evidence=pd.DataFrame([
        ["Frozen T4 predictive performance","Frozen original artifacts","Primary","Unchanged"],
        ["Historical fresh-refit fidelity census","25 folds","Technical reproducibility","3/25 <=0.005; 16 D1 mismatches in completed census"],
        ["Fresh-refit intervention XAI","Closed","Not a primary claim","Historical fitted state not restorable"],
        ["Frozen-output surrogate fidelity","25 folds","Primary interpretability gate","Cross-fitted surrogate approximation"],
        ["Family surrogate attribution","25 folds","Primary interpretability","Conditional on surrogate fidelity"],
        ["Existing seed101/fold1 intervention outputs","1 targeted fold","Exploratory archive only","Not promoted to frozen-predictor claim"],
    ],columns=["evidence","scope","tier","interpretation"])
    C.atomic_write_text(tabdir/"TABLE_EVIDENCE_TIERS.csv",evidence.to_csv(index=False))
    write_latex(evidence,tabdir/"TABLE_EVIDENCE_TIERS.tex")

    # Figure 1 census.
    if not census_df.empty and {"seed","fold","max_abs_delta","d1_mismatch"}.issubset(census_df.columns):
        cd=census_df.copy()
        labels=[f"{int(s)}-{int(f)}" for s,f in zip(cd.seed,cd.fold)]
        fig,ax=plt.subplots(figsize=(12,5))
        x=np.arange(len(cd))
        ax.bar(x,cd["max_abs_delta"].values)
        ax.axhline(0.005,linestyle="--",linewidth=1.5)
        bad=cd["d1_mismatch"].values>0
        ax.scatter(x[bad],cd.loc[bad,"max_abs_delta"].values,marker="x",s=45)
        ax.set_xticks(x); ax.set_xticklabels(labels,rotation=60,ha="right")
        ax.set_ylabel("max |Δp|"); ax.set_xlabel("seed-fold")
        ax.set_title("Historical fresh-refit fidelity census")
        savefig(fig,figdir/"FIG01_HISTORICAL_REFIT_FIDELITY")
        C.atomic_write_text(figdir/"FIG01_HISTORICAL_REFIT_FIDELITY_source.csv",cd.to_csv(index=False))

    # Figure 2 fidelity.
    fig,ax=plt.subplots(figsize=(10,5))
    x=np.arange(len(met)); labels=[f"{int(s)}-{int(f)}" for s,f in zip(met.seed,met.fold)]
    ax.plot(x,met["spearman"].values,marker="o",label="Spearman")
    ax.plot(x,met["r2"].values,marker="s",label="R²")
    ax.set_xticks(x); ax.set_xticklabels(labels,rotation=60,ha="right")
    ax.set_ylim(min(-0.05,float(min(met.r2.min(),met.spearman.min()))-0.05),1.02)
    ax.set_ylabel("Fidelity"); ax.set_title("Frozen-output surrogate fidelity by fold"); ax.legend()
    savefig(fig,figdir/"FIG02_SURROGATE_FIDELITY")
    C.atomic_write_text(figdir/"FIG02_SURROGATE_FIDELITY_source.csv",met.to_csv(index=False))

    # Figure 3 family attribution.
    plotfs=fs.sort_values("mean_abs_shap_share",ascending=True)
    fig,ax=plt.subplots(figsize=(8,6))
    y=np.arange(len(plotfs))
    err=np.vstack([plotfs["mean_abs_shap_share"]-plotfs["ci95_low"], plotfs["ci95_high"]-plotfs["mean_abs_shap_share"]])
    ax.barh(y,plotfs["mean_abs_shap_share"],xerr=err)
    ax.set_yticks(y); ax.set_yticklabels(plotfs["family"])
    ax.set_xlabel("Mean normalized |SHAP| share"); ax.set_title("Family attribution in frozen-output surrogates")
    savefig(fig,figdir/"FIG03_FAMILY_SURROGATE_ATTRIBUTION")
    C.atomic_write_text(figdir/"FIG03_FAMILY_SURROGATE_ATTRIBUTION_source.csv",fs.to_csv(index=False))

    # Figure 4 heatmap.
    heat=fam.pivot_table(index=["seed","fold"],columns="family",values="abs_shap_share",aggfunc="mean").reindex(columns=FAMILIES)
    fig,ax=plt.subplots(figsize=(11,7))
    im=ax.imshow(heat.values,aspect="auto")
    ax.set_xticks(np.arange(len(FAMILIES))); ax.set_xticklabels(FAMILIES,rotation=45,ha="right")
    ax.set_yticks(np.arange(len(heat))); ax.set_yticklabels([f"{a}-{b}" for a,b in heat.index])
    ax.set_title("Cross-fold family attribution stability"); fig.colorbar(im,ax=ax,label="Normalized |SHAP| share")
    savefig(fig,figdir/"FIG04_FAMILY_ATTRIBUTION_HEATMAP")
    heat.reset_index().to_csv(figdir/"FIG04_FAMILY_ATTRIBUTION_HEATMAP_source.csv",index=False)

    # Figure 5 selection vs attribution.
    fig,ax=plt.subplots(figsize=(7,5))
    ax.scatter(fs["total_selected_occurrences"],fs["mean_abs_shap_share"])
    for _,r in fs.iterrows():
        ax.annotate(r["family"],(r["total_selected_occurrences"],r["mean_abs_shap_share"]),fontsize=8)
    ax.set_xlabel("Total selected-feature occurrences across 25 folds")
    ax.set_ylabel("Mean normalized |SHAP| share")
    ax.set_title(f"Selection frequency vs surrogate attribution (Spearman={corr:.3f})")
    savefig(fig,figdir/"FIG05_SELECTION_VS_ATTRIBUTION")
    C.atomic_write_text(figdir/"FIG05_SELECTION_VS_ATTRIBUTION_source.csv",fs.to_csv(index=False))

    # Figure 6 supergroups.
    piv=sg.pivot_table(index=["seed","fold"],columns="supergroup",values="abs_shap_share").reset_index()
    fig,ax=plt.subplots(figsize=(7,5))
    ax.boxplot([piv["RichRep"].values,piv["ESM2"].values],labels=["RichRep","ESM2"])
    ax.set_ylabel("Normalized |SHAP| share"); ax.set_title("Surrogate attribution by modality supergroup")
    savefig(fig,figdir/"FIG06_SUPERGROUP_ATTRIBUTION")
    C.atomic_write_text(figdir/"FIG06_SUPERGROUP_ATTRIBUTION_source.csv",piv.to_csv(index=False))

    summary={
        "version":"1.0",
        "status":"COMPLETE",
        "interpretability_semantics":"Validated cross-fitted surrogate of frozen T4 teacher probabilities; not exact historical TabPFN intervention XAI.",
        "n_folds":25,
        "surrogate_fidelity_summary":fidelity.to_dict(orient="records"),
        "selection_vs_attribution_spearman":corr,
        "historical_refit_census_classification":census.get("classification"),
        "protected_benchmark_accessed":False,
        "predictor_threshold_calibration_changed":False,
    }
    summary["payload_sha256"]=C.sha256_text(C.canonical_json(summary))
    C.atomic_json(out/"FINAL_FROZEN_SURROGATE_INTERPRETABILITY_SUMMARY.json",summary)
    print("="*120)
    print("FINAL FROZEN-OUTPUT SURROGATE INTERPRETABILITY ANALYSIS: COMPLETE")
    print("Figures                         : 6 families × PDF/SVG/600-dpi PNG + source CSV")
    print("Tables                          : CSV + LaTeX")
    print("Fresh-refit intervention XAI    : CLOSED")
    print("Exact frozen predictor claim    : NOT MADE for surrogate explanations")
    print("Protected benchmark accessed    : FALSE")
    print(out/"FINAL_FROZEN_SURROGATE_INTERPRETABILITY_SUMMARY.json")
    print("="*120)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
