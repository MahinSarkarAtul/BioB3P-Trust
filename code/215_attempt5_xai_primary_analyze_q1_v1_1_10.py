#!/usr/bin/env python3
from __future__ import annotations

"""BioB3P-Trust XAI v1.1.10 Q1-grade primary analysis and visualization.

Core attribution/reliability statistics use all 25 frozen outer folds. Centered
faithfulness uses fold 1 from all five frozen seeds. Empirical-donor robustness
and family permutation-Shapley are targeted secondary audits on seed101/fold1,
locked from runtime metadata before scientific-value analysis. No protected data are accessed.  Figures are emitted as vector PDF
and SVG plus 600-dpi PNG, and every plot has a companion source-data CSV.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import attempt5_xai_common_v1_1_10 as C

TABLE_SPECS = {
    "scope": ("TABLE_XAI_Q1_00A_EVIDENCE_TIER_ALLOCATION.csv", "TABLE_XAI_Q1_00A_EVIDENCE_TIER_ALLOCATION.tex", "Prospectively locked tiered XAI replication allocation and inferential scope."),
    "estimands": ("TABLE_XAI_Q1_00_ESTIMANDS_CONTROLS.csv", "TABLE_XAI_Q1_00_ESTIMANDS_CONTROLS.tex", "Locked XAI estimands, controls, and claim boundaries."),
    "super": ("TABLE_XAI_Q1_01_SUPERGROUP_IMPORTANCE.csv", "TABLE_XAI_Q1_01_SUPERGROUP_IMPORTANCE.tex", "Exact RichRep-versus-ESM2 two-player Shapley decomposition."),
    "family": ("TABLE_XAI_Q1_02_FAMILY_IMPORTANCE.csv", "TABLE_XAI_Q1_02_FAMILY_IMPORTANCE.tex", "Cross-fitted 12-family attribution with unique-peptide bootstrap intervals."),
    "class": ("TABLE_XAI_Q1_03_FAMILY_IMPORTANCE_BY_CLASS.csv", "TABLE_XAI_Q1_03_FAMILY_IMPORTANCE_BY_CLASS.tex", "Class-conditional family attribution."),
    "faith": ("TABLE_XAI_Q1_04_CENTERED_FAITHFULNESS.csv", "TABLE_XAI_Q1_04_CENTERED_FAITHFULNESS.tex", "Centered perturbation faithfulness with random and least-relevant controls."),
    "donfaith": ("TABLE_XAI_Q1_05_DONOR_FAITHFULNESS.csv", "TABLE_XAI_Q1_05_DONOR_FAITHFULNESS.tex", "Targeted secondary empirical outer-training donor replacement faithfulness (seed101/fold1)."),
    "method": ("TABLE_XAI_Q1_06_METHOD_AGREEMENT.csv", "TABLE_XAI_Q1_06_METHOD_AGREEMENT.tex", "Targeted secondary cross-method explanation agreement (seed101/fold1)."),
    "shapconv": ("TABLE_XAI_Q1_07_SHAPLEY_CONVERGENCE.csv", "TABLE_XAI_Q1_07_SHAPLEY_CONVERGENCE.tex", "Targeted prespecified 8-versus-16 path permutation-Shapley convergence."),
    "stability_summary": ("TABLE_XAI_Q1_08_FIVE_SEED_STABILITY_SUMMARY.csv", "TABLE_XAI_Q1_08_FIVE_SEED_STABILITY_SUMMARY.tex", "Five-seed explanation stability summary."),
    "support": ("TABLE_XAI_Q1_09_SUPPORT_STRATA.csv", "TABLE_XAI_Q1_09_SUPPORT_STRATA.tex", "Faithfulness and concentration across training-support strata."),
    "assoc": ("TABLE_XAI_Q1_10_SUPPORT_ASSOCIATIONS.csv", "TABLE_XAI_Q1_10_SUPPORT_ASSOCIATIONS.tex", "Predeclared support-aware reliability associations."),
    "selection": ("TABLE_XAI_Q1_11_SELECTION_VS_ATTRIBUTION.csv", "TABLE_XAI_Q1_11_SELECTION_VS_ATTRIBUTION.tex", "MI-selection frequency versus predictive attribution."),
    "error_profile": ("TABLE_XAI_Q1_12_ERROR_CONDITIONAL_PROFILE.csv", "TABLE_XAI_Q1_12_ERROR_CONDITIONAL_PROFILE.tex", "Descriptive correct-versus-error explanation profile."),
    "triangulation": ("TABLE_XAI_Q1_13_METHOD_TRIANGULATION.csv", "TABLE_XAI_Q1_13_METHOD_TRIANGULATION.tex", "Targeted secondary family-level triangulation across centered occlusion, empirical donors, and permutation-Shapley."),
    "execution": ("TABLE_XAI_Q1_S01_EXECUTION_INTEGRITY.csv", "TABLE_XAI_Q1_S01_EXECUTION_INTEGRITY.tex", "Per-fold historical fidelity and execution-acceleration integrity."),
}


def _verify_run_complete(root: Path, protocol: dict, amendment: dict):
    p=C.require(root/C.PRIMARY_RUN_COMPLETE_REL,"v1.1.10 primary run-complete lock")
    o=C.read_json(p); C.verify_self_hash(o,"run_complete_payload_sha256")
    if o.get("status")!="PASS" or o.get("completed_folds")!=25 or o.get("faithfulness_audit_folds")!=5 or o.get("donor_targeted_folds")!=1 or o.get("shapley_targeted_folds")!=1:
        raise C.XAIError("Primary streamlined run scope is not PASS")
    if o.get("protocol_lock_payload_sha256")!=protocol["protocol_lock_payload_sha256"]: raise C.XAIError("Primary run/protocol lock binding drift")
    if o.get("streamline_amendment_payload_sha256")!=amendment["amendment_payload_sha256"]: raise C.XAIError("Primary run/runtime-scope amendment binding drift")
    if o.get("protected_benchmark_accessed") is not False or o.get("predictive_model_changed") is not False: raise C.XAIError("Primary run safety flags invalid")
    for rel,w in o.get("aggregate_artifact_sha256",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w: raise C.XAIError(f"Primary aggregate hash drift: {rel}")
    return o


def load_all(root: Path, protocol: dict, amendment: dict):
    run=_verify_run_complete(root,protocol,amendment)
    A=pd.read_csv(C.require(root/C.PRIMARY_ATTR_V110_REL)); U=pd.read_csv(C.require(root/C.PRIMARY_SUPER_V110_REL)); F=pd.read_csv(C.require(root/C.PRIMARY_FAITH_V110_REL))
    D=pd.read_csv(C.require(root/C.PRIMARY_DONOR_V110_REL)); DF=pd.read_csv(C.require(root/C.PRIMARY_DONOR_FAITH_V110_REL)); S=pd.read_csv(C.require(root/C.PRIMARY_SHAP_V110_REL)); B=pd.read_csv(C.require(root/C.PRIMARY_BASELINE_V110_REL))
    audit=run.get("audit_heldout_instance_counts",{}); ap=int(audit.get("faith_primary",-1)); ad=int(audit.get("donor",-1)); ash=int(audit.get("shapley",-1))
    exp={"A":682*5*12,"U":682*5*2,"F":ap*7*13,"D":ad*C.DONOR_REPS*12,"DF":ad*len(C.DONOR_FAITH_REPS)*3*13,"S":ash*12,"B":682*5}
    got={"A":len(A),"U":len(U),"F":len(F),"D":len(D),"DF":len(DF),"S":len(S),"B":len(B)}
    if got!=exp: raise C.XAIError(f"Primary XAI analysis cardinality drift got={got} expected={exp}")
    if A.duplicated(["seed","row_index","group"]).any() or U.duplicated(["seed","row_index","supergroup"]).any() or S.duplicated(["seed","row_index","group"]).any(): raise C.XAIError("Duplicate primary XAI key")
    if set(F.seed.unique())!=set(C.SEEDS) or set(F.outer_fold.unique())!={1}: raise C.XAIError("Faithfulness evidence is not five-seed fold-1 audit")
    for df,name in [(D,"donor"),(DF,"donor_faithfulness"),(S,"Shapley")]:
        if set(df.seed.unique())!={C.TARGETED_AUDIT_SEED} or set(df.outer_fold.unique())!={C.TARGETED_AUDIT_FOLD}: raise C.XAIError(f"{name} evidence is not targeted seed101/fold1 audit")
    return run,A,U,F,D,DF,S,B


def _row_seed_average(df,value,keys=("row_index","group")):
    return df.groupby(list(keys),as_index=False)[value].mean()

def family_tables(A):
    row=A.groupby(["row_index","label","group"],as_index=False).agg(abs_attr=("abs_decision_directed_contribution","mean"),signed_attr=("decision_directed_contribution","mean"))
    sel=A.groupby(["seed","outer_fold","group"],as_index=False).agg(selected=("group_selected_features","first"))
    rows=[];classrows=[]
    for gi,gn in enumerate(C.GROUP_NAMES):
        spec=next(g for g in C.GROUPS if g["name"]==gn);q=row[row.group==gn];m,lo,hi=C.bootstrap_mean_ci(q.abs_attr,seed=C.BOOT_SEED+gi);s,slo,shi=C.bootstrap_mean_ci(q.signed_attr,seed=C.BOOT_SEED+100+gi);ms=float(sel[sel.group==gn].selected.mean())
        rows.append({"group":gn,"supergroup":spec["supergroup"],"available_dimensions":spec["available_dim"],"mean_selected_dimensions_across_25_models":ms,"selection_rate_within_family":ms/spec["available_dim"],"mean_abs_decision_logit_attribution":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"mean_signed_decision_directed_attribution":s,"signed_bootstrap95_low":slo,"signed_bootstrap95_high":shi,"descriptive_abs_effect_per_selected_dimension":m/max(ms,1e-12)})
        for lab,name in [(1,"BBBP_positive"),(0,"BBBP_negative")]:
            z=q[q.label==lab];cm,cl,ch=C.bootstrap_mean_ci(z.abs_attr,seed=C.BOOT_SEED+1000+gi*2+lab);cs,csl,csh=C.bootstrap_mean_ci(z.signed_attr,seed=C.BOOT_SEED+1100+gi*2+lab);classrows.append({"group":gn,"class_scope":name,"unique_peptides":len(z),"mean_abs_decision_logit_attribution":cm,"bootstrap95_low":cl,"bootstrap95_high":ch,"mean_signed_decision_directed_attribution":cs,"signed_bootstrap95_low":csl,"signed_bootstrap95_high":csh})
    return pd.DataFrame(rows).sort_values("mean_abs_decision_logit_attribution",ascending=False).reset_index(drop=True),pd.DataFrame(classrows)

def supergroup_table(U):
    r=U.groupby(["row_index","label","supergroup"],as_index=False).agg(abs_shap=("abs_exact_two_player_shapley","mean"),signed_shap=("exact_two_player_shapley_decision_directed","mean"),occl=("direct_occlusion_decision_directed","mean"),eff=("efficiency_residual","mean"),selected=("selected_features","mean"))
    rows=[]
    for si,sg in enumerate(["RichRep","ESM2"]):
        for scope,mask in [("class_balanced_all",np.ones(len(r),bool)),("BBBP_positive",r.label.to_numpy()==1),("BBBP_negative",r.label.to_numpy()==0)]:
            q=r[(r.supergroup==sg)&mask];m,lo,hi=C.bootstrap_mean_ci(q.abs_shap,seed=C.BOOT_SEED+2000+si*10+len(rows));s,slo,shi=C.bootstrap_mean_ci(q.signed_shap,seed=C.BOOT_SEED+2100+si*10+len(rows));rows.append({"supergroup":sg,"class_scope":scope,"unique_peptides":len(q),"mean_selected_dimensions":float(q.selected.mean()),"mean_abs_exact_two_player_shapley":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"mean_signed_decision_directed_shapley":s,"signed_bootstrap95_low":slo,"signed_bootstrap95_high":shi,"mean_direct_occlusion_decision_directed":float(q.occl.mean()),"max_abs_efficiency_residual":float(np.abs(q.eff).max())})
    out=pd.DataFrame(rows)
    if float(out.max_abs_efficiency_residual.max())>1e-8:raise C.XAIError("Exact two-player Shapley efficiency failure")
    return out

def canonical_faith_seed(F):
    # Make the final-step statistic independent of CSV concatenation/order.
    # The scientific estimand is unchanged: AOPC over steps 1..12 and the
    # prespecified cumulative drop at the largest step.
    z=F[F.step>0].sort_values(["seed","row_index","strategy","step"],kind="mergesort")
    q=z.groupby(["seed","row_index","strategy"],as_index=False).agg(aopc=("decision_logit_drop","mean"),final_drop=("decision_logit_drop","last"))
    rand=q[q.strategy.str.startswith("Random_")].groupby(["seed","row_index"],as_index=False).agg(aopc=("aopc","mean"),final_drop=("final_drop","mean"));rand["strategy"]="RandomMean"
    fixed=q[~q.strategy.str.startswith("Random_")].copy();return pd.concat([fixed,rand],ignore_index=True)

def _paired_stats(rowpivot,a,b,seed):
    d=rowpivot[a]-rowpivot[b];mean,lo,hi=C.bootstrap_mean_ci(d,seed=seed)
    xa=np.asarray(rowpivot[a],float); xb=np.asarray(rowpivot[b],float)
    try:
        p=float(wilcoxon(xa,xb,zero_method="wilcox",alternative="greater").pvalue)
    except ValueError as e:
        # Exact all-zero paired differences contain no evidence for the
        # prespecified one-sided alternative; use p=1 so Holm correction
        # remains finite and deterministic. Any other ValueError is a failure.
        if np.allclose(xa-xb,0.0,rtol=0.0,atol=0.0):
            p=1.0
        else:
            raise C.XAIError(f"Wilcoxon failed for {a} vs {b}: {e}") from e
    sd=float(np.std(d,ddof=1));dz=float(np.mean(d)/sd) if sd>0 else math.nan
    return mean,lo,hi,p,dz

def faithfulness_table(F):
    seedq=canonical_faith_seed(F);row=seedq.groupby(["row_index","strategy"],as_index=False).agg(aopc=("aopc","mean"),final_drop=("final_drop","mean"));piv=row.pivot(index="row_index",columns="strategy",values="aopc")
    comps=[]
    for i,(a,b) in enumerate([("MoDSF","RandomMean"),("MoDSF","LRF")]):
        m,lo,hi,p,dz=_paired_stats(piv,a,b,C.BOOT_SEED+3000+i);comps.append({"row_type":"paired_primary","comparison":f"{a}_minus_{b}","mean_AOPC_or_difference":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"wilcoxon_one_sided_p":p,"paired_standardized_mean_difference":dz,"unique_peptides":len(piv)})
    adj=C.holm_adjust([r["wilcoxon_one_sided_p"] for r in comps])
    for r,a in zip(comps,adj):r["holm_adjusted_p"]=float(a)
    for i,s in enumerate(["MoDSF","RandomMean","LRF","MOF"]):
        m,lo,hi=C.bootstrap_mean_ci(piv[s],seed=C.BOOT_SEED+3020+i);comps.append({"row_type":"strategy_descriptive","comparison":f"{s}_AOPC","mean_AOPC_or_difference":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"wilcoxon_one_sided_p":math.nan,"paired_standardized_mean_difference":math.nan,"holm_adjusted_p":math.nan,"unique_peptides":len(piv)})
    return pd.DataFrame(comps),seedq,row

def donor_faith_table(DF):
    z=DF[DF.step>0].groupby(["seed","row_index","donor_rep","strategy"],as_index=False).agg(aopc=("decision_logit_drop","mean"))
    seed=z.groupby(["seed","row_index","strategy"],as_index=False).agg(aopc=("aopc","mean"));row=seed.groupby(["row_index","strategy"],as_index=False).agg(aopc=("aopc","mean"));piv=row.pivot(index="row_index",columns="strategy",values="aopc")
    rows=[]
    for i,(a,b) in enumerate([("MoDSF","Random"),("MoDSF","LRF")]):
        m,lo,hi,p,dz=_paired_stats(piv,a,b,C.BOOT_SEED+3100+i);rows.append({"row_type":"paired_secondary","comparison":f"{a}_minus_{b}","mean_AOPC_or_difference":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"wilcoxon_one_sided_p":p,"paired_standardized_mean_difference":dz,"unique_peptides":len(piv)})
    adj=C.holm_adjust([r["wilcoxon_one_sided_p"] for r in rows])
    for r,a in zip(rows,adj):r["holm_adjusted_p"]=float(a)
    for i,s in enumerate(["MoDSF","Random","LRF"]):
        m,lo,hi=C.bootstrap_mean_ci(piv[s],seed=C.BOOT_SEED+3120+i);rows.append({"row_type":"strategy_descriptive","comparison":f"{s}_AOPC","mean_AOPC_or_difference":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"wilcoxon_one_sided_p":math.nan,"paired_standardized_mean_difference":math.nan,"holm_adjusted_p":math.nan,"unique_peptides":len(piv)})
    return pd.DataFrame(rows),seed,row

def _corr_cos(v1,v2):
    a=np.asarray(v1,float);b=np.asarray(v2,float);r=spearmanr(np.abs(a),np.abs(b)).statistic;r=0. if not np.isfinite(r) else float(r);den=np.linalg.norm(a)*np.linalg.norm(b);co=float(np.dot(a,b)/den) if den else 1.;return r,co

def method_agreement(A,D,S):
    c=A[["seed","row_index","group","decision_directed_contribution"]].rename(columns={"decision_directed_contribution":"center"})
    d=D.groupby(["seed","row_index","group"],as_index=False).agg(donor=("donor_decision_directed_contribution","mean"))
    s=S[["seed","row_index","group","shapley16_decision_directed"]].rename(columns={"shapley16_decision_directed":"shap"})
    pairs=[("centered_occlusion_vs_empirical_donor",c.merge(d,on=["seed","row_index","group"]),"center","donor"),("centered_occlusion_vs_permutation_shapley",c.merge(s,on=["seed","row_index","group"]),"center","shap"),("empirical_donor_vs_permutation_shapley",d.merge(s,on=["seed","row_index","group"]),"donor","shap")]
    rows=[]
    for pi,(name,z,a,b) in enumerate(pairs):
        inst=[]
        for (seed,r),g in z.groupby(["seed","row_index"]):
            if len(g)!=12:raise C.XAIError(f"Method agreement group count !=12 for {name} {seed}/{r}")
            rho,co=_corr_cos(g.set_index("group").loc[C.GROUP_NAMES,a],g.set_index("group").loc[C.GROUP_NAMES,b]);inst.append({"row_index":int(r),"rho":rho,"cosine":co})
        rr=pd.DataFrame(inst).groupby("row_index",as_index=False).mean(numeric_only=True)
        for metric in ["rho","cosine"]:
            m,lo,hi=C.bootstrap_mean_ci(rr[metric],seed=C.BOOT_SEED+3200+pi*10+(metric=="cosine"));rows.append({"methods":name,"metric":"absolute-rank Spearman" if metric=="rho" else "signed-vector cosine","mean":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"seed_level_instances":len(inst),"unique_peptides":len(rr)})
    return pd.DataFrame(rows)

def shapley_convergence(S):
    inst=[]
    for (seed,r),g in S.groupby(["seed","row_index"]):
        g=g.set_index("group").loc[C.GROUP_NAMES];a=g.shapley8_decision_directed.to_numpy(float);b=g.shapley16_decision_directed.to_numpy(float);rho,co=_corr_cos(a,b);l1=float(np.sum(np.abs(a-b))/max(np.sum(np.abs(b)),1e-12));inst.append({"row_index":int(r),"rho":rho,"cosine":co,"relative_l1_difference":l1,"max_abs_group_difference":float(np.max(np.abs(a-b))),"max_abs_efficiency_residual8":float(np.max(np.abs(g.efficiency_residual8))),"max_abs_efficiency_residual16":float(np.max(np.abs(g.efficiency_residual16)))})
    rr=pd.DataFrame(inst).groupby("row_index",as_index=False).mean(numeric_only=True);rows=[]
    for i,(col,label) in enumerate([("rho","absolute-rank Spearman 8-vs-16"),("cosine","signed cosine 8-vs-16"),("relative_l1_difference","relative L1 difference"),("max_abs_group_difference","max absolute group difference")]):
        m,lo,hi=C.bootstrap_mean_ci(rr[col],seed=C.BOOT_SEED+3300+i);rows.append({"metric":label,"mean":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"unique_peptides":len(rr)})
    rows.append({"metric":"max absolute Shapley efficiency residual (16 paths)","mean":float(rr.max_abs_efficiency_residual16.max()),"bootstrap95_low":math.nan,"bootstrap95_high":math.nan,"unique_peptides":len(rr)})
    return pd.DataFrame(rows),rr

def stability_table(A,support):
    ap=A.pivot_table(index=["row_index","seed"],columns="group",values="abs_decision_directed_contribution",aggfunc="first").reset_index();err=A.groupby(["row_index","seed"],as_index=False).error.first();labs=A.groupby("row_index",as_index=False).label.first();sup=support[["row_index","seed","support_similarity"]]
    rows=[]
    for r,g in ap.groupby("row_index"):
        G=g.sort_values("seed")[C.GROUP_NAMES].to_numpy(float)
        if G.shape!=(5,12):raise C.XAIError(f"Five-seed explanation matrix drift row={r}: {G.shape}")
        st=C.pairwise_explanation_stability(G);ent=[];eff=[];top=[]
        for seed,gg in A[A.row_index==r].groupby("seed"):
            v=gg.set_index("group").loc[C.GROUP_NAMES,"decision_directed_contribution"].to_numpy(float);h,e,t=C.explanation_entropy(v);ent.append(h);eff.append(e);top.append(t)
        er=err[err.row_index==r].error.to_numpy(float);sr=sup[sup.row_index==r].support_similarity.to_numpy(float)
        rows.append({"row_index":int(r),"label":int(labs[labs.row_index==r].label.iloc[0]),**st,"mean_explanation_entropy":float(np.mean(ent)),"mean_effective_groups":float(np.mean(eff)),"mean_top3_attribution_share":float(np.mean(top)),"mean_support_similarity":float(np.mean(sr)),"error_frequency_across_5_seeds":float(np.mean(er)),"any_error_across_5_seeds":int(np.max(er))})
    return pd.DataFrame(rows)

def support_analysis(A,faith_seed,stab,support):
    inst=[]
    for (seed,r),g in A.groupby(["seed","row_index"]):
        v=g.set_index("group").loc[C.GROUP_NAMES,"decision_directed_contribution"].to_numpy(float);h,e,t=C.explanation_entropy(v)
        inst.append({"seed":int(seed),"row_index":int(r),"label":int(g.label.iloc[0]),"entropy":h,"effective_groups":e,"top3_share":t,"error":int(g.error.iloc[0])})
    V=pd.DataFrame(inst); morf=faith_seed[faith_seed.strategy=="MoDSF"][["seed","row_index","aopc"]]
    M=V.merge(morf,on=["seed","row_index"],how="inner").merge(support[["seed","row_index","support_similarity","similarity_stratum"]],on=["seed","row_index"],how="inner")
    if len(M)==0: raise C.XAIError("Five-seed faithfulness/support audit merge is empty")
    order=["S1_LOW","S2_MIDLOW","S3_MIDHIGH","S4_HIGH"]; rows=[]
    for i,st in enumerate(order):
        q=M[M.similarity_stratum==st].groupby("row_index",as_index=False).agg(aopc=("aopc","mean"),entropy=("entropy","mean"),effective_groups=("effective_groups","mean"),top3_share=("top3_share","mean"),support_similarity=("support_similarity","mean"),error=("error","mean"))
        if len(q)==0:
            rows.append({"similarity_stratum":st,"unique_peptides":0,"mean_support_similarity":math.nan,"mean_error_fraction":math.nan,"MoDSF_AOPC_mean":math.nan,"MoDSF_AOPC_boot95_low":math.nan,"MoDSF_AOPC_boot95_high":math.nan,"explanation_entropy_mean":math.nan,"entropy_boot95_low":math.nan,"entropy_boot95_high":math.nan,"effective_groups_mean":math.nan,"top3_attribution_share_mean":math.nan,"evidence_tier":"FIVE_SEED_FAITHFULNESS_AUDIT"}); continue
        a,al,ah=C.bootstrap_mean_ci(q.aopc,seed=C.BOOT_SEED+3400+i); h,hl,hh=C.bootstrap_mean_ci(q.entropy,seed=C.BOOT_SEED+3410+i)
        rows.append({"similarity_stratum":st,"unique_peptides":len(q),"mean_support_similarity":float(q.support_similarity.mean()),"mean_error_fraction":float(q.error.mean()),"MoDSF_AOPC_mean":a,"MoDSF_AOPC_boot95_low":al,"MoDSF_AOPC_boot95_high":ah,"explanation_entropy_mean":h,"entropy_boot95_low":hl,"entropy_boot95_high":hh,"effective_groups_mean":float(q.effective_groups.mean()),"top3_attribution_share_mean":float(q.top3_share.mean()),"evidence_tier":"FIVE_SEED_FAITHFULNESS_AUDIT"})
    # Primary reliability association remains ALL-25-FOLD because it depends only on core attributions + frozen support.
    pr,pl,ph=C.bootstrap_spearman_ci(stab.mean_support_similarity,stab.mean_pair_cosine,seed=C.BOOT_SEED+3500); pval=float(spearmanr(stab.mean_support_similarity,stab.mean_pair_cosine).pvalue)
    assoc=[{"role":"PRIMARY","evidence_tier":"CORE_25_FOLD","x":"mean_support_similarity","y":"mean_pair_cosine_stability","spearman_rho":pr,"bootstrap95_low":pl,"bootstrap95_high":ph,"p_value":pval,"holm_adjusted_p":math.nan,"n_unique_peptides":len(stab)}]
    sec=[]; rowm=M.groupby("row_index",as_index=False).agg(MoDSF_AOPC=("aopc","mean")); ss=stab.merge(rowm,on="row_index",how="left")
    for xcol,ycol,tier in [("mean_support_similarity","mean_pair_spearman","CORE_25_FOLD"),("mean_support_similarity","mean_top3_jaccard","CORE_25_FOLD"),("mean_support_similarity","mean_explanation_entropy","CORE_25_FOLD"),("mean_support_similarity","mean_top3_attribution_share","CORE_25_FOLD"),("mean_support_similarity","MoDSF_AOPC","FIVE_SEED_FAITHFULNESS_AUDIT"),("error_frequency_across_5_seeds","mean_pair_cosine","CORE_25_FOLD")]:
        zz=ss[[xcol,ycol]].dropna()
        if len(zz)<3:
            rr=pp=math.nan
        else:
            sr=spearmanr(zz[xcol],zz[ycol]); rr=float(sr.statistic); pp=float(sr.pvalue)
        sec.append({"role":"SECONDARY","evidence_tier":tier,"x":xcol,"y":ycol,"spearman_rho":rr,"bootstrap95_low":math.nan,"bootstrap95_high":math.nan,"p_value":pp,"n_unique_peptides":len(zz)})
    finite=[z["p_value"] for z in sec if np.isfinite(z["p_value"])]
    adjiter=iter(C.holm_adjust(finite)) if finite else iter([])
    for z in sec: z["holm_adjusted_p"]=float(next(adjiter)) if np.isfinite(z["p_value"]) else math.nan
    assoc.extend(sec)
    auc,aucl,auch=C.bootstrap_binary_auc_ci(stab.any_error_across_5_seeds,1-stab.mean_pair_cosine,seed=C.BOOT_SEED+3550)
    assoc.append({"role":"DESCRIPTIVE","evidence_tier":"CORE_25_FOLD","x":"1_minus_mean_pair_cosine","y":"any_error_across_5_seeds","spearman_rho":math.nan,"bootstrap95_low":math.nan,"bootstrap95_high":math.nan,"p_value":math.nan,"holm_adjusted_p":math.nan,"n_unique_peptides":len(stab),"error_detection_auroc":auc,"error_detection_auroc_bootstrap95_low":aucl,"error_detection_auroc_bootstrap95_high":auch})
    return pd.DataFrame(rows),pd.DataFrame(assoc),M

def selection_table(family):
    z=family.copy();z["selected_dimension_instances_across_25_models"]=z.mean_selected_dimensions_across_25_models*25;return z[["group","available_dimensions","mean_selected_dimensions_across_25_models","selection_rate_within_family","mean_abs_decision_logit_attribution","bootstrap95_low","bootstrap95_high","descriptive_abs_effect_per_selected_dimension","selected_dimension_instances_across_25_models"]]

def _canonical_curve(F):
    fixed=F[~F.strategy.str.startswith("Random_")].groupby(["strategy","step"],as_index=False).remaining_directed_margin.mean();r=F[F.strategy.str.startswith("Random_")].groupby(["seed","row_index","step"],as_index=False).remaining_directed_margin.mean().groupby("step",as_index=False).remaining_directed_margin.mean();r["strategy"]="RandomMean";return pd.concat([fixed,r],ignore_index=True)
def _donor_curve(DF):return DF.groupby(["strategy","step"],as_index=False).remaining_directed_margin.mean()


def evidence_scope_table(runlock: dict, amendment: dict) -> pd.DataFrame:
    a=runlock["audit_heldout_instance_counts"]
    return pd.DataFrame([
        {"evidence_tier":"CORE_25_FOLD","outer_folds":"25 (5 seeds x 5 folds)","heldout_instances":3410,"methods":"baseline; 12-family centered attribution; exact RichRep-vs-ESM2 two-player Shapley","primary_use":"global attribution; class/error profiles; five-seed stability; MI-selection comparison; support-aware reliability","selection_rule":"all outer folds"},
        {"evidence_tier":"FIVE_SEED_FAITHFULNESS_AUDIT","outer_folds":"5 (outer fold 1 of each frozen seed)","heldout_instances":int(a["faith_primary"]),"methods":"MoDSF; 4 deterministic random controls; LRF; MOF","primary_use":"quantitative centered faithfulness","selection_rule":"prospectively fixed fold==1; never outcome-selected"},
        {"evidence_tier":"TARGETED_DONOR_AUDIT","outer_folds":"seed101/fold1 only","heldout_instances":int(a["donor"]),"methods":"4 training-donor replacements; canonical donor-rep-1 faithfulness MoDSF/Random/LRF","primary_use":"secondary baseline-sensitivity / empirical counterfactual robustness","selection_rule":"runtime-scope amendment locked without reading scientific values"},
        {"evidence_tier":"TARGETED_FAMILY_SHAPLEY_AUDIT","outer_folds":"seed101/fold1 only","heldout_instances":int(a["shapley"]),"methods":"16 antithetic shared-coalition paths; 8-vs-16 convergence","primary_use":"secondary family-Shapley approximation validation and cross-method triangulation","selection_rule":"runtime-scope amendment locked without reading scientific values"},
    ])


def estimands_table(protocol: dict) -> pd.DataFrame:
    rows=[]
    for i,item in enumerate(protocol.get("frozen_xai_stack",[]),1):
        rows.append({"item_order":i,"locked_component":item,"role":"frozen pre-result XAI protocol"})
    rows.extend([
        {"item_order":len(rows)+1,"locked_component":"Model-faithful explanation evidence is not biological causality.","role":"claim boundary"},
        {"item_order":len(rows)+2,"locked_component":"Absolute best/first/pioneer claims are forbidden.","role":"claim boundary"},
        {"item_order":len(rows)+3,"locked_component":"Protected 85+85 XAI is confirmatory only after primary conclusions freeze.","role":"data-use boundary"},
        {"item_order":len(rows)+4,"locked_component":"TabPFN value-function context is the fixed compact primary cohort selected by v1.1.7.1.","role":"execution/value-function boundary"},
    ])
    return pd.DataFrame(rows)


def stability_summary_table(stab: pd.DataFrame) -> pd.DataFrame:
    metrics=[("mean_pair_cosine","signed-vector cosine"),("mean_pair_spearman","absolute-rank Spearman"),("mean_top3_jaccard","top-3 Jaccard"),("mean_explanation_entropy","explanation entropy"),("mean_effective_groups","effective groups"),("mean_top3_attribution_share","top-3 attribution share")]
    out=[]
    for i,(col,label) in enumerate(metrics):
        m,lo,hi=C.bootstrap_mean_ci(stab[col],seed=C.BOOT_SEED+6000+i)
        out.append({"metric":label,"mean":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"unique_peptides":len(stab)})
    return pd.DataFrame(out)


def error_profile_table(A: pd.DataFrame) -> pd.DataFrame:
    q=A.groupby(["row_index","error","group"],as_index=False).agg(abs_attr=("abs_decision_directed_contribution","mean"),signed_attr=("decision_directed_contribution","mean"))
    out=[]
    for gi,gn in enumerate(C.GROUP_NAMES):
        for err,label in [(0,"correct"),(1,"error")]:
            z=q[(q.group==gn)&(q.error==err)]
            if len(z)==0:
                out.append({"group":gn,"prediction_scope":label,"unique_peptides":0,"mean_abs_attribution":math.nan,"bootstrap95_low":math.nan,"bootstrap95_high":math.nan,"mean_signed_attribution":math.nan})
                continue
            m,lo,hi=C.bootstrap_mean_ci(z.abs_attr,seed=C.BOOT_SEED+6100+gi*2+err)
            out.append({"group":gn,"prediction_scope":label,"unique_peptides":len(z),"mean_abs_attribution":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"mean_signed_attribution":float(z.signed_attr.mean())})
    return pd.DataFrame(out)


def triangulation_table(A: pd.DataFrame,D: pd.DataFrame,S: pd.DataFrame) -> pd.DataFrame:
    c=A.groupby("group",as_index=False).abs_decision_directed_contribution.mean().rename(columns={"abs_decision_directed_contribution":"centered_mean_abs"})
    d=D.assign(_v=np.abs(D.donor_decision_directed_contribution)).groupby("group",as_index=False)._v.mean().rename(columns={"_v":"donor_mean_abs"})
    s=S.groupby("group",as_index=False).abs_shapley16.mean().rename(columns={"abs_shapley16":"shapley_mean_abs"})
    z=c.merge(d,on="group",how="left").merge(s,on="group",how="left")
    for col in ["centered_mean_abs","donor_mean_abs","shapley_mean_abs"]:
        z[col.replace("_mean_abs","_rank")]=z[col].rank(ascending=False,method="average")
    z["consensus_rank_mean"]=z[["centered_rank","donor_rank","shapley_rank"]].mean(axis=1)
    z["consensus_rank_sd"]=z[["centered_rank","donor_rank","shapley_rank"]].std(axis=1,ddof=1)
    z["supergroup"]=[next(g["supergroup"] for g in C.GROUPS if g["name"]==x) for x in z.group]
    return z.sort_values(["consensus_rank_mean","group"]).reset_index(drop=True)


def execution_integrity_table(root: Path) -> pd.DataFrame:
    rows=[]
    for seed in C.SEEDS:
        for fold in range(1,6):
            p=C.fold_paths(root,seed,fold); a=C.read_json(C.require(p["audit"])); C.verify_self_hash(a,"fold_audit_payload_sha256")
            ab=a.get("acceleration_bridge",{})
            rows.append({"seed":seed,"outer_fold":fold,"evidence_tier":a.get("evidence_tier"),"faithfulness_audit_fold":bool(a.get("faithfulness_audit_fold",False)),"targeted_donor_fold":bool(a.get("targeted_donor_fold",False)),"targeted_shapley_fold":bool(a.get("targeted_shapley_fold",False)),"xai_rows":a["xai_rows"],"donor_audit_rows":a.get("donor_audit_rows",0),"shapley_audit_rows":a.get("shapley_audit_rows",0),"execution_model":a["execution_model"],
                         "historical_reproduction_max_abs_delta":a["historical_model_fidelity"]["max_abs_probability_delta"],
                         "fixed_context_vs_official_max_abs_delta":a["historical_fixed_context_vs_official_max_abs_delta"],
                         "fixed_context_exact_d1_agreement_n":a["historical_fixed_context_exact_d1_agreement_n"],
                         "fixed_context_repeat_max_abs_delta":a["historical_fixed_context_repeat_max_abs_delta"],
                         "acceleration_status":ab.get("status"),"acceleration_baseline_max_abs_delta":ab.get("baseline_max_abs_probability_delta",math.nan),
                         "acceleration_effect_max_abs_difference":ab.get("effect_max_abs_difference",math.nan),"acceleration_effect_spearman":ab.get("effect_spearman",math.nan)})
    return pd.DataFrame(rows)


def _curve_ci_centered(F: pd.DataFrame) -> pd.DataFrame:
    fixed=F[~F.strategy.str.startswith("Random_")].groupby(["seed","row_index","strategy","step"],as_index=False).remaining_directed_margin.mean()
    rnd=F[F.strategy.str.startswith("Random_")].groupby(["seed","row_index","step"],as_index=False).remaining_directed_margin.mean(); rnd["strategy"]="RandomMean"
    q=pd.concat([fixed,rnd],ignore_index=True).groupby(["row_index","strategy","step"],as_index=False).remaining_directed_margin.mean()
    out=[]
    order=["MoDSF","RandomMean","LRF","MOF"]
    for si,st in enumerate(order):
        for step in range(13):
            z=q[(q.strategy==st)&(q.step==step)]
            m,lo,hi=C.bootstrap_mean_ci(z.remaining_directed_margin,seed=C.BOOT_SEED+7000+si*100+step)
            out.append({"strategy":st,"step":step,"fraction_perturbed":step/12,"mean_remaining_directed_margin":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"unique_peptides":len(z)})
    return pd.DataFrame(out)


def _curve_ci_donor(DF: pd.DataFrame) -> pd.DataFrame:
    q=DF.groupby(["seed","row_index","strategy","step"],as_index=False).remaining_directed_margin.mean().groupby(["row_index","strategy","step"],as_index=False).remaining_directed_margin.mean()
    out=[]
    for si,st in enumerate(["MoDSF","Random","LRF"]):
        for step in range(13):
            z=q[(q.strategy==st)&(q.step==step)]
            m,lo,hi=C.bootstrap_mean_ci(z.remaining_directed_margin,seed=C.BOOT_SEED+7300+si*100+step)
            out.append({"strategy":st,"step":step,"fraction_replaced":step/12,"mean_remaining_directed_margin":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"unique_peptides":len(z)})
    return pd.DataFrame(out)


def _write_source(root: Path,name: str,df: pd.DataFrame):
    p=root/C.REPORT_SOURCE_REL/name; C.atomic_csv(p,df); return p


def _figure(root: Path,stem: str,df: pd.DataFrame,plotter):
    import matplotlib.pyplot as plt
    src=_write_source(root,f"{stem}_source.csv",df)
    fig=plotter(plt,df)
    hashes=C.save_q1_figure(fig,root/C.REPORT_FIG_REL/stem); plt.close(fig)
    return {"source":str(src.relative_to(root)),"source_sha256":C.sha256_file(src),"figure_sha256":{str(Path(k).relative_to(root)):v for k,v in hashes.items()}}


def make_figures(root: Path,superdf,family,classdf,F,DF,method,shaprr,stab,suptab,selection,errorprof,triang):
    C.configure_q1_plotting(); manifest={}
    famcolors={g:c for g,c in zip(C.GROUP_NAMES,["#0072B2","#56B4E9","#009E73","#E69F00","#D55E00","#CC79A7","#8C564B","#9467BD","#17BECF","#BCBD22","#FF7F0E","#5E3C99"])}

    q=superdf[superdf.class_scope=="class_balanced_all"].copy()
    def p1(plt,d):
        fig,ax=plt.subplots(figsize=(7.2,5.2)); colors=[C.PALETTE[x] for x in d.supergroup]
        ax.bar(d.supergroup,d.mean_abs_exact_two_player_shapley,color=colors,edgecolor="white",linewidth=1.2)
        ax.errorbar(d.supergroup,d.mean_abs_exact_two_player_shapley,yerr=np.vstack([d.mean_abs_exact_two_player_shapley-d.bootstrap95_low,d.bootstrap95_high-d.mean_abs_exact_two_player_shapley]),fmt="none",ecolor=C.PALETTE["dark"],capsize=5,lw=1.5)
        ax.set_ylabel("Mean |exact 2-player Shapley|\n(decision logit)"); ax.set_title("Multimodal evidence decomposition: RichRep vs ESM2")
        return fig
    manifest["FIG_X1_SUPERGROUP_SHAPLEY"]=_figure(root,"FIG_X1_SUPERGROUP_SHAPLEY",q,p1)

    q=family.sort_values("mean_abs_decision_logit_attribution").copy()
    def p2(plt,d):
        fig,ax=plt.subplots(figsize=(9.2,7.2)); cols=[famcolors[x] for x in d.group]
        ax.barh(d.group,d.mean_abs_decision_logit_attribution,color=cols,alpha=.92)
        ax.errorbar(d.mean_abs_decision_logit_attribution,d.group,xerr=np.vstack([d.mean_abs_decision_logit_attribution-d.bootstrap95_low,d.bootstrap95_high-d.mean_abs_decision_logit_attribution]),fmt="none",ecolor="#222222",capsize=3,lw=1.1)
        ax.set_xlabel("Mean absolute decision-directed attribution (logit)"); ax.set_title("Cross-fitted importance across 12 feature families")
        return fig
    manifest["FIG_X2_FAMILY_ATTRIBUTION"]=_figure(root,"FIG_X2_FAMILY_ATTRIBUTION",q,p2)

    q=classdf.copy()
    def p3(plt,d):
        piv=d.pivot(index="class_scope",columns="group",values="mean_abs_decision_logit_attribution").loc[["BBBP_positive","BBBP_negative"],C.GROUP_NAMES]
        fig,ax=plt.subplots(figsize=(12.5,3.8)); im=ax.imshow(piv.to_numpy(),aspect="auto",cmap="magma")
        ax.set_xticks(range(12)); ax.set_xticklabels(C.GROUP_NAMES,rotation=42,ha="right"); ax.set_yticks([0,1]); ax.set_yticklabels(["BBBP+","BBBP−"])
        ax.set_title("Class-conditional attribution landscape"); fig.colorbar(im,ax=ax,label="Mean absolute attribution (logit)")
        return fig
    manifest["FIG_X3_CLASS_CONDITIONAL_HEATMAP"]=_figure(root,"FIG_X3_CLASS_CONDITIONAL_HEATMAP",q,p3)

    curve=_curve_ci_centered(F)
    def p4(plt,d):
        fig,ax=plt.subplots(figsize=(8.6,6.2)); cm={"MoDSF":C.PALETTE["MoDSF"],"RandomMean":C.PALETTE["RandomMean"],"LRF":C.PALETTE["LRF"],"MOF":C.PALETTE["MOF"]}
        for st in ["MoDSF","RandomMean","LRF","MOF"]:
            g=d[d.strategy==st].sort_values("step"); ax.plot(g.step,g.mean_remaining_directed_margin,marker="o",ms=4,lw=2.2,label=st,color=cm[st]); ax.fill_between(g.step,g.bootstrap95_low,g.bootstrap95_high,alpha=.14,color=cm[st])
        ax.axhline(0,color="#222222",lw=1); ax.set_xlabel("Feature families perturbed (of 12)"); ax.set_ylabel("Evidence remaining for original decision\n(decision-logit margin)"); ax.set_title("Five-seed audit: quantitative centered-perturbation faithfulness"); ax.legend(ncol=2,frameon=False)
        return fig
    manifest["FIG_X4_CENTERED_FAITHFULNESS"]=_figure(root,"FIG_X4_CENTERED_FAITHFULNESS",curve,p4)

    dcurve=_curve_ci_donor(DF)
    def p5(plt,d):
        fig,ax=plt.subplots(figsize=(8.6,6.2)); cm={"MoDSF":C.PALETTE["MoDSF"],"Random":C.PALETTE["Random"],"LRF":C.PALETTE["LRF"]}
        for st in ["MoDSF","Random","LRF"]:
            g=d[d.strategy==st].sort_values("step"); ax.plot(g.step,g.mean_remaining_directed_margin,marker="o",ms=4,lw=2.2,label=st,color=cm[st]); ax.fill_between(g.step,g.bootstrap95_low,g.bootstrap95_high,alpha=.14,color=cm[st])
        ax.axhline(0,color="#222222",lw=1); ax.set_xlabel("Feature families replaced by outer-training donor"); ax.set_ylabel("Evidence remaining for original decision\n(decision-logit margin)"); ax.set_title("Targeted audit: empirical training-donor faithfulness"); ax.legend(frameon=False)
        return fig
    manifest["FIG_X5_DONOR_FAITHFULNESS"]=_figure(root,"FIG_X5_DONOR_FAITHFULNESS",dcurve,p5)

    q=method[method.metric=="absolute-rank Spearman"].copy()
    def p6(plt,d):
        fig,ax=plt.subplots(figsize=(9.5,5.5)); labels=[x.replace("_vs_","\nvs\n").replace("_"," ") for x in d.methods]; colors=["#0072B2","#D55E00","#009E73"]
        ax.bar(range(len(d)),d["mean"],color=colors[:len(d)],alpha=.9); ax.errorbar(range(len(d)),d["mean"],yerr=np.vstack([d["mean"]-d.bootstrap95_low,d.bootstrap95_high-d["mean"]]),fmt="none",ecolor="#222222",capsize=5)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(labels); ax.set_ylabel("Mean |rank| Spearman ρ"); ax.set_ylim(-.05,1.05); ax.set_title("Targeted audit: agreement across complementary XAI methods")
        return fig
    manifest["FIG_X6_CROSS_METHOD_AGREEMENT"]=_figure(root,"FIG_X6_CROSS_METHOD_AGREEMENT",q,p6)

    q=shaprr.copy()
    def p7(plt,d):
        fig,ax=plt.subplots(figsize=(8.3,5.5)); ax.hist(d.rho,bins=14,color="#5E3C99",alpha=.85,edgecolor="white"); ax.axvline(d.rho.mean(),color="#D55E00",lw=2,label=f"mean={d.rho.mean():.3f}")
        ax.set_xlabel("Per-peptide |rank| Spearman: 8 vs 16 paths"); ax.set_ylabel("Unique peptides"); ax.set_title("Targeted audit: permutation-Shapley convergence"); ax.legend(frameon=False)
        return fig
    manifest["FIG_X7_SHAPLEY_CONVERGENCE"]=_figure(root,"FIG_X7_SHAPLEY_CONVERGENCE",q,p7)

    q=stab.copy()
    def p8(plt,d):
        fig,ax=plt.subplots(figsize=(8.3,6.1)); sc=ax.scatter(d.mean_support_similarity,d.mean_pair_cosine,c=d.error_frequency_across_5_seeds,cmap="viridis_r",s=32,alpha=.78,edgecolors="none"); ax.set_xlabel("Mean nearest-training support similarity"); ax.set_ylabel("Five-seed signed-vector cosine stability"); ax.set_title("Support-aware explanation reliability"); fig.colorbar(sc,ax=ax,label="Misclassification frequency across 5 seeds")
        return fig
    manifest["FIG_X8_SUPPORT_VS_STABILITY"]=_figure(root,"FIG_X8_SUPPORT_VS_STABILITY",q,p8)

    order=["S1_LOW","S2_MIDLOW","S3_MIDHIGH","S4_HIGH"]; q=suptab.set_index("similarity_stratum").loc[order].reset_index()
    def p9(plt,d):
        fig,ax=plt.subplots(figsize=(8.3,5.5)); colors=["#CC79A7","#E69F00","#56B4E9","#009E73"]
        ax.bar(d.similarity_stratum,d.MoDSF_AOPC_mean,color=colors); ax.errorbar(d.similarity_stratum,d.MoDSF_AOPC_mean,yerr=np.vstack([d.MoDSF_AOPC_mean-d.MoDSF_AOPC_boot95_low,d.MoDSF_AOPC_boot95_high-d.MoDSF_AOPC_mean]),fmt="none",ecolor="#222222",capsize=5)
        ax.set_ylabel("MoDSF AOPC (decision-logit drop)"); ax.set_xlabel("Frozen training-support stratum"); ax.set_title("Five-seed audit: faithfulness across support strata")
        return fig
    manifest["FIG_X9_FAITHFULNESS_BY_SUPPORT"]=_figure(root,"FIG_X9_FAITHFULNESS_BY_SUPPORT",q,p9)

    q=stab[["row_index","error_frequency_across_5_seeds","mean_pair_cosine"]].copy(); q["instability"]=1-q.mean_pair_cosine
    def p10(plt,d):
        fig,ax=plt.subplots(figsize=(8.4,5.6)); levels=sorted(d.error_frequency_across_5_seeds.unique()); vals=[d.loc[np.isclose(d.error_frequency_across_5_seeds,v),"instability"].to_numpy() for v in levels]
        bp=ax.boxplot(vals,tick_labels=[f"{v:.1f}" for v in levels],patch_artist=True,showfliers=False); colors=["#009E73","#56B4E9","#E69F00","#D55E00","#CC79A7","#5E3C99"]
        for b,c in zip(bp["boxes"],colors): b.set_facecolor(c); b.set_alpha(.65)
        ax.set_xlabel("Fraction of seeds misclassifying peptide"); ax.set_ylabel("Explanation instability (1 − cosine stability)"); ax.set_title("Explanation instability and repeated prediction error")
        return fig
    manifest["FIG_X10_INSTABILITY_VS_ERROR"]=_figure(root,"FIG_X10_INSTABILITY_VS_ERROR",q,p10)

    q=selection.copy()
    def p11(plt,d):
        fig,ax=plt.subplots(figsize=(8.6,6.3)); colors=[famcolors[x] for x in d.group]; sc=ax.scatter(d.selection_rate_within_family,d.mean_abs_decision_logit_attribution,s=70,c=colors,alpha=.9)
        for r in d.itertuples(): ax.annotate(r.group,(r.selection_rate_within_family,r.mean_abs_decision_logit_attribution),xytext=(4,4),textcoords="offset points",fontsize=9)
        ax.set_xlabel("Mean MI-selected fraction within family"); ax.set_ylabel("Mean absolute predictive attribution"); ax.set_title("Feature selection frequency is not attribution importance")
        return fig
    manifest["FIG_X11_SELECTION_VS_ATTRIBUTION"]=_figure(root,"FIG_X11_SELECTION_VS_ATTRIBUTION",q,p11)

    q=errorprof.copy()
    def p12(plt,d):
        piv=d.pivot(index="prediction_scope",columns="group",values="mean_abs_attribution").reindex(index=["correct","error"],columns=C.GROUP_NAMES)
        fig,ax=plt.subplots(figsize=(12.5,3.8)); im=ax.imshow(piv.to_numpy(),aspect="auto",cmap="plasma"); ax.set_xticks(range(12)); ax.set_xticklabels(C.GROUP_NAMES,rotation=42,ha="right"); ax.set_yticks([0,1]); ax.set_yticklabels(["Correct","Error"]); ax.set_title("Descriptive explanation profiles for correct and erroneous decisions"); fig.colorbar(im,ax=ax,label="Mean absolute attribution")
        return fig
    manifest["FIG_X12_ERROR_CONDITIONAL_PROFILE"]=_figure(root,"FIG_X12_ERROR_CONDITIONAL_PROFILE",q,p12)

    q=triang.copy()
    def p13(plt,d):
        arr=d.set_index("group").loc[C.GROUP_NAMES,["centered_rank","donor_rank","shapley_rank"]].to_numpy(float)
        fig,ax=plt.subplots(figsize=(7.8,8.2)); im=ax.imshow(arr,aspect="auto",cmap="viridis_r",vmin=1,vmax=12); ax.set_xticks([0,1,2]); ax.set_xticklabels(["Centered\nocclusion","Training\ndonor","Permutation\nShapley"]); ax.set_yticks(range(12)); ax.set_yticklabels(C.GROUP_NAMES); ax.set_title("Targeted audit: family-rank triangulation across XAI value functions"); fig.colorbar(im,ax=ax,label="Rank (1 = strongest)")
        return fig
    manifest["FIG_X13_METHOD_TRIANGULATION"]=_figure(root,"FIG_X13_METHOD_TRIANGULATION",q,p13)

    return manifest


def write_tables(root: Path,tables: dict[str,pd.DataFrame]):
    (root/C.REPORT_TABLE_REL).mkdir(parents=True,exist_ok=True)
    for key,df in tables.items():
        csv,tex,caption=TABLE_SPECS[key]; C.atomic_csv(root/C.REPORT_TABLE_REL/csv,df); C.write_latex(df,root/C.REPORT_TABLE_REL/tex,caption,f"tab:xai-{key.replace('_','-')}")


def write_figure_guide(root: Path,fig_manifest: dict):
    text="""# BioB3P-Trust v1.1.10 manuscript figure guide

Core attribution/reliability panels use all 25 folds. Centered faithfulness uses five prospectively fixed fold-1 seed audits. Donor robustness and family permutation-Shapley are explicitly targeted secondary audits on seed101/fold1 after a runtime-only amendment that did not inspect scientific values. PDF/SVG are vector masters; PNG is 600 dpi; companion CSV files are the plotting source of truth.

## Recommended main-text figures
1. FIG_X1_SUPERGROUP_SHAPLEY — exact multimodal RichRep vs ESM2 decomposition (25-fold core).
2. FIG_X2_FAMILY_ATTRIBUTION — global 12-family evidence landscape (25-fold core).
3. FIG_X4_CENTERED_FAITHFULNESS — five-seed quantitative faithfulness versus random/LRF/MOF controls.
4. FIG_X8_SUPPORT_VS_STABILITY — support-aware explanation reliability (25-fold core).
5. FIG_X6_CROSS_METHOD_AGREEMENT — targeted secondary triangulation.
6. FIG_X7_SHAPLEY_CONVERGENCE — targeted 8-vs-16 family-Shapley convergence.

## Strong supplementary/secondary figures
FIG_X3 class-conditional heatmap; FIG_X5 targeted donor faithfulness; FIG_X9 support-stratified faithfulness; FIG_X10 error/instability; FIG_X11 MI-selection vs attribution; FIG_X12 error-conditional profiles; FIG_X13 targeted method-rank triangulation.

Claim boundary: these are model-faithful predictive explanations, not biological-causal mechanisms. Targeted donor/Shapley results must not be generalized as five-seed population estimates.
"""
    C.atomic_text(root/C.REPORT_V110_REL/"MANUSCRIPT_FIGURE_GUIDE.md",text)


def self_test():
    z=pd.DataFrame({"seed":[1]*7,"row_index":[0]*7,"strategy":["MoDSF","LRF","MOF","Random_1","Random_2","Random_3","Random_4"],"step":[1]*7,"decision_logit_drop":range(7),"remaining_directed_margin":range(7)})
    q=canonical_faith_seed(pd.concat([z.assign(step=1),z.assign(step=2)],ignore_index=True)); assert "RandomMean" in set(q.strategy)
    assert len(TABLE_SPECS)>=15
    print("ATTEMPT5 XAI v1.1.10 Q1 ANALYSIS SELF-TEST: PASS")
    print("Output formats : CSV + LaTeX tables; PDF + SVG + 600-dpi PNG figures")
    print("Protected route: ABSENT")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve(); protocol=C.load_literature_protocol_lock(root); amendment=C.load_streamline_amendment(root); C.assert_primary_before_protected(root)
    runlock,A,U,F,D,DF,S,B=load_all(root,protocol,amendment); support=C.validate_similarity_support(root)
    family,classdf=family_tables(A); superdf=supergroup_table(U); faith,faith_seed,faith_row=faithfulness_table(F); donfaith,don_seed,don_row=donor_faith_table(DF)
    method=method_agreement(A,D,S); shapconv,shaprr=shapley_convergence(S); stab=stability_table(A,support); suptab,assoc,_=support_analysis(A,faith_seed,stab,support); selection=selection_table(family)
    stabsum=stability_summary_table(stab); errorprof=error_profile_table(A); triang=triangulation_table(A,D,S); execution=execution_integrity_table(root); estimands=estimands_table(protocol); scope=evidence_scope_table(runlock,amendment)
    tables={"scope":scope,"estimands":estimands,"super":superdf,"family":family,"class":classdf,"faith":faith,"donfaith":donfaith,"method":method,"shapconv":shapconv,"stability_summary":stabsum,"support":suptab,"assoc":assoc,"selection":selection,"error_profile":errorprof,"triangulation":triang,"execution":execution}
    write_tables(root,tables)
    # Detailed row-level reliability tables are source data, not compressed into LaTeX.
    _write_source(root,"SOURCE_FIVE_SEED_RELIABILITY_PER_PEPTIDE.csv",stab); _write_source(root,"SOURCE_SHAPLEY_CONVERGENCE_PER_PEPTIDE.csv",shaprr)
    fig_manifest=make_figures(root,superdf,family,classdf,F,DF,method,shaprr,stab,suptab,selection,errorprof,triang); write_figure_guide(root,fig_manifest)

    # Bind every report artifact before protected confirmation.
    report_files=sorted(p for p in (root/C.REPORT_V110_REL).rglob("*") if p.is_file() and p!=root/C.PRIMARY_Q1_V110_REL)
    artifacts={str(p.relative_to(root)):C.sha256_file(p) for p in report_files}
    f1=faith[faith.comparison=="MoDSF_minus_RandomMean"].iloc[0]; f2=faith[faith.comparison=="MoDSF_minus_LRF"].iloc[0]; d1=donfaith[donfaith.comparison=="MoDSF_minus_Random"].iloc[0]; prim=assoc[assoc.role=="PRIMARY"].iloc[0]
    closure={"stage":"ATTEMPT5_XAI_PRIMARY_Q1_ANALYSIS","version":C.VERSION,"status":"PASS","scientific_decision":"PRIMARY_STREAMLINED_CROSSFITTED_XAI_COMPLETE_NO_MODEL_CHANGE",
             "protocol_lock_payload_sha256":protocol["protocol_lock_payload_sha256"],"streamline_amendment_payload_sha256":amendment["amendment_payload_sha256"],"run_complete_payload_sha256":runlock["run_complete_payload_sha256"],
             "primary_unique_peptides":682,"core_heldout_explanation_instances":3410,"audit_heldout_instance_counts":runlock["audit_heldout_instance_counts"],"fixed_context_execution_route":C.EXPECTED_EXECUTION_ROUTE,"evidence_allocation":"25-fold core + five-seed centered faithfulness + targeted donor and family-Shapley secondary audits",
             "primary_faithfulness":{"MoDSF_minus_RandomMean_AOPC":float(f1.mean_AOPC_or_difference),"bootstrap95":[float(f1.bootstrap95_low),float(f1.bootstrap95_high)],"holm_p":float(f1.holm_adjusted_p),
                                      "MoDSF_minus_LRF_AOPC":float(f2.mean_AOPC_or_difference),"bootstrap95_LRF":[float(f2.bootstrap95_low),float(f2.bootstrap95_high)],"holm_p_LRF":float(f2.holm_adjusted_p)},
             "donor_baseline_robustness":{"MoDSF_minus_Random_AOPC":float(d1.mean_AOPC_or_difference),"bootstrap95":[float(d1.bootstrap95_low),float(d1.bootstrap95_high)]},
             "primary_support_association":{"rho":float(prim.spearman_rho),"bootstrap95":[float(prim.bootstrap95_low),float(prim.bootstrap95_high)],"p_value":float(prim.p_value)},
             "method_agreement_records":method.to_dict("records"),"shapley_convergence_records":shapconv.to_dict("records"),
             "claim_boundary":["Model-faithful explanation evidence is not biological causality.","Primary estimand is class-balanced cross-fitted development attribution, not population feature importance.","No XAI result may change the frozen T4+D1 predictor.","Absolute best/first/pioneer claims are not permitted by the pre-result literature lock."],
             "q1_artifact_sha256":artifacts,"figure_manifest":fig_manifest,"protected_xai_used":False,"predictive_model_changed":False,"threshold_changed":False,"calibration_changed":False}
    closure["closure_payload_sha256"]=C.canonical_hash(closure); C.atomic_json(root/C.PRIMARY_Q1_V110_REL,closure)
    print("="*120); print("ATTEMPT5 XAI v1.1.10 PRIMARY Q1 ANALYSIS: PASS"); print("Unique peptides / core held-out instances: 682 / 3,410"); print("Audit held-out counts           :",runlock["audit_heldout_instance_counts"])
    print(f"MoDSF - RandomMean AOPC              : {float(f1.mean_AOPC_or_difference):+.6f}  95% CI [{float(f1.bootstrap95_low):+.6f}, {float(f1.bootstrap95_high):+.6f}]")
    print(f"MoDSF - LRF AOPC                     : {float(f2.mean_AOPC_or_difference):+.6f}  95% CI [{float(f2.bootstrap95_low):+.6f}, {float(f2.bootstrap95_high):+.6f}]")
    print(f"Support vs cosine stability rho      : {float(prim.spearman_rho):+.4f}"); print("Q1 figure families                   : 13 (PDF + SVG + 600-dpi PNG + source CSV)")
    print("Protected XAI used                   : FALSE"); print("Predictor changed                    : FALSE"); print("Closure payload_sha256               :",closure["closure_payload_sha256"])
    print("Next: python code/216_attempt5_freeze_xai_primary_conclusions_v1_1_10.py --root ~/BioB3P_Trust"); return 0


if __name__=="__main__": raise SystemExit(main())
