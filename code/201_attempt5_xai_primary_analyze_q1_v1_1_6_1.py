#!/usr/bin/env python3
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
import attempt5_xai_common_v1_1_6_1 as C

TABLES={
 "super":("TABLE_XAI_Q1_SUPERGROUP_IMPORTANCE.csv","TABLE_XAI_Q1_SUPERGROUP_IMPORTANCE.tex"),
 "family":("TABLE_XAI_Q1_FAMILY_IMPORTANCE.csv","TABLE_XAI_Q1_FAMILY_IMPORTANCE.tex"),
 "class":("TABLE_XAI_Q1_FAMILY_IMPORTANCE_BY_CLASS.csv","TABLE_XAI_Q1_FAMILY_IMPORTANCE_BY_CLASS.tex"),
 "faith":("TABLE_XAI_Q1_CENTERED_FAITHFULNESS.csv","TABLE_XAI_Q1_CENTERED_FAITHFULNESS.tex"),
 "donfaith":("TABLE_XAI_Q1_DONOR_FAITHFULNESS.csv","TABLE_XAI_Q1_DONOR_FAITHFULNESS.tex"),
 "method":("TABLE_XAI_Q1_METHOD_AGREEMENT.csv","TABLE_XAI_Q1_METHOD_AGREEMENT.tex"),
 "shapconv":("TABLE_XAI_Q1_SHAPLEY_CONVERGENCE.csv","TABLE_XAI_Q1_SHAPLEY_CONVERGENCE.tex"),
 "stability":("TABLE_XAI_Q1_EXPLANATION_STABILITY.csv","TABLE_XAI_Q1_EXPLANATION_STABILITY.tex"),
 "support":("TABLE_XAI_Q1_SUPPORT_STRATA.csv","TABLE_XAI_Q1_SUPPORT_STRATA.tex"),
 "assoc":("TABLE_XAI_Q1_SUPPORT_ASSOCIATIONS.csv","TABLE_XAI_Q1_SUPPORT_ASSOCIATIONS.tex"),
 "selection":("TABLE_XAI_Q1_SELECTION_VS_ATTRIBUTION.csv","TABLE_XAI_Q1_SELECTION_VS_ATTRIBUTION.tex"),
}

def _artifact_check(root,seed,fold,locksha):
    o=C.xai_fold_output_paths(root,seed,fold);a=C.read_json(C.require(o["audit"]));C.verify_self_hash(a,"fold_audit_payload_sha256")
    protocol=C.load_protocol(root);pre=C.load_verified_preflight(root);can=C.load_verified_canary(root)
    if a.get("status")!="PASS" or a.get("protocol_lock_payload_sha256")!=locksha:raise C.XAIError(f"Fold audit invalid {seed}/{fold}")
    if a.get("amendment_payload_sha256")!=protocol["technical_amendment_v1_1_6_1"]["amendment_payload_sha256"]:raise C.XAIError(f"Fold amendment binding drift {seed}/{fold}")
    if a.get("preflight_payload_sha256")!=pre["preflight_payload_sha256"] or a.get("canary_payload_sha256")!=can["canary_payload_sha256"]:raise C.XAIError(f"Fold preflight/canary binding drift {seed}/{fold}")
    if float(a.get("historical_model_fidelity",{}).get("max_abs_probability_delta",float("inf")))>C.HIST_PRIMARY_REQUIRED_TOL:raise C.XAIError(f"Fold historical fidelity drift {seed}/{fold}")
    if float(a.get("fold_query_context_invariance",{}).get("max_abs_delta",float("inf")))>C.QUERY_CONTEXT_TOL:raise C.XAIError(f"Fold query-context gate drift {seed}/{fold}")
    for rel,w in a.get("artifacts",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w:raise C.XAIError(f"Fold artifact drift: {rel}")
    return o,a

def load_all(root,lock):
    A=[];U=[];F=[];D=[];DF=[];S=[]
    for seed in C.SEEDS:
        for fold in range(1,6):
            o,a=_artifact_check(root,seed,fold,lock["lock_payload_sha256"])
            A.append(pd.read_csv(o["attrib"]));U.append(pd.read_csv(o["super"]));F.append(pd.read_csv(o["faith"]));D.append(pd.read_csv(o["donor"]));DF.append(pd.read_csv(o["donor_faith"]));S.append(pd.read_csv(o["shap"]))
    A=pd.concat(A,ignore_index=True);U=pd.concat(U,ignore_index=True);F=pd.concat(F,ignore_index=True);D=pd.concat(D,ignore_index=True);DF=pd.concat(DF,ignore_index=True);S=pd.concat(S,ignore_index=True)
    exp={"A":682*5*12,"U":682*5*2,"F":682*5*(3+C.RANDOM_REPS)*13,"D":136*5*C.DONOR_REPS*12,"DF":136*5*C.DONOR_REPS*3*13,"S":64*5*12}
    got={"A":len(A),"U":len(U),"F":len(F),"D":len(D),"DF":len(DF),"S":len(S)}
    if got!=exp:raise C.XAIError(f"Primary XAI cardinality drift: got={got} expected={exp}")
    if A.duplicated(["seed","row_index","group"]).any() or U.duplicated(["seed","row_index","supergroup"]).any() or S.duplicated(["seed","row_index","group"]).any():raise C.XAIError("Duplicate primary XAI key")
    return A,U,F,D,DF,S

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
    q=F[F.step>0].groupby(["seed","row_index","strategy"],as_index=False).agg(aopc=("decision_logit_drop","mean"),final_drop=("decision_logit_drop","last"))
    rand=q[q.strategy.str.startswith("Random_")].groupby(["seed","row_index"],as_index=False).agg(aopc=("aopc","mean"),final_drop=("final_drop","mean"));rand["strategy"]="RandomMean"
    fixed=q[~q.strategy.str.startswith("Random_")].copy();return pd.concat([fixed,rand],ignore_index=True)

def _paired_stats(rowpivot,a,b,seed):
    d=rowpivot[a]-rowpivot[b];mean,lo,hi=C.bootstrap_mean_ci(d,seed=seed)
    xa=np.asarray(rowpivot[a],float); xb=np.asarray(rowpivot[b],float)
    try:
        p=float(wilcoxon(xa,xb,zero_method="wilcox",alternative="greater").pvalue)
    except ValueError as e:
        # Only the mathematically degenerate all-zero paired-difference case is
        # allowed to become NaN.  Any other ValueError is an implementation failure.
        if np.allclose(xa-xb,0.0,rtol=0.0,atol=0.0):
            p=math.nan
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
    s=S[["seed","row_index","group","shapley32_decision_directed"]].rename(columns={"shapley32_decision_directed":"shap"})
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
        g=g.set_index("group").loc[C.GROUP_NAMES];a=g.shapley16_decision_directed.to_numpy(float);b=g.shapley32_decision_directed.to_numpy(float);rho,co=_corr_cos(a,b);l1=float(np.sum(np.abs(a-b))/max(np.sum(np.abs(b)),1e-12));inst.append({"row_index":int(r),"rho":rho,"cosine":co,"relative_l1_difference":l1,"max_abs_group_difference":float(np.max(np.abs(a-b))),"max_abs_efficiency_residual16":float(np.max(np.abs(g.efficiency_residual16))),"max_abs_efficiency_residual32":float(np.max(np.abs(g.efficiency_residual32)))})
    rr=pd.DataFrame(inst).groupby("row_index",as_index=False).mean(numeric_only=True);rows=[]
    for i,(col,label) in enumerate([("rho","absolute-rank Spearman 16-vs-32"),("cosine","signed cosine 16-vs-32"),("relative_l1_difference","relative L1 difference"),("max_abs_group_difference","max absolute group difference")]):
        m,lo,hi=C.bootstrap_mean_ci(rr[col],seed=C.BOOT_SEED+3300+i);rows.append({"metric":label,"mean":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"unique_peptides":len(rr)})
    rows.append({"metric":"max absolute Shapley efficiency residual (32 paths)","mean":float(rr.max_abs_efficiency_residual32.max()),"bootstrap95_low":math.nan,"bootstrap95_high":math.nan,"unique_peptides":len(rr)})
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
        v=g.set_index("group").loc[C.GROUP_NAMES,"decision_directed_contribution"].to_numpy(float);h,e,t=C.explanation_entropy(v);inst.append({"seed":int(seed),"row_index":int(r),"label":int(g.label.iloc[0]),"entropy":h,"effective_groups":e,"top3_share":t,"error":int(g.error.iloc[0])})
    V=pd.DataFrame(inst);morf=faith_seed[faith_seed.strategy=="MoDSF"][["seed","row_index","aopc"]];M=V.merge(morf,on=["seed","row_index"]).merge(support[["seed","row_index","support_similarity","similarity_stratum"]],on=["seed","row_index"])
    order=["S1_LOW","S2_MIDLOW","S3_MIDHIGH","S4_HIGH"];rows=[]
    for i,s in enumerate(order):
        q=M[M.similarity_stratum==s].groupby("row_index",as_index=False).agg(aopc=("aopc","mean"),entropy=("entropy","mean"),effective_groups=("effective_groups","mean"),top3_share=("top3_share","mean"),support_similarity=("support_similarity","mean"),error=("error","mean"));a,al,ah=C.bootstrap_mean_ci(q.aopc,seed=C.BOOT_SEED+3400+i);h,hl,hh=C.bootstrap_mean_ci(q.entropy,seed=C.BOOT_SEED+3410+i);rows.append({"similarity_stratum":s,"unique_peptides":len(q),"mean_support_similarity":float(q.support_similarity.mean()),"mean_error_fraction":float(q.error.mean()),"MoDSF_AOPC_mean":a,"MoDSF_AOPC_boot95_low":al,"MoDSF_AOPC_boot95_high":ah,"explanation_entropy_mean":h,"entropy_boot95_low":hl,"entropy_boot95_high":hh,"effective_groups_mean":float(q.effective_groups.mean()),"top3_attribution_share_mean":float(q.top3_share.mean())})
    # Primary association is prospectively singled out.
    pr,pl,ph=C.bootstrap_spearman_ci(stab.mean_support_similarity,stab.mean_pair_cosine,seed=C.BOOT_SEED+3500);pval=float(spearmanr(stab.mean_support_similarity,stab.mean_pair_cosine).pvalue)
    assoc=[{"role":"PRIMARY","x":"mean_support_similarity","y":"mean_pair_cosine_stability","spearman_rho":pr,"bootstrap95_low":pl,"bootstrap95_high":ph,"p_value":pval,"holm_adjusted_p":math.nan}]
    # Secondary association family receives Holm adjustment.
    sec=[]
    rowm=M.groupby("row_index",as_index=False).agg(MoDSF_AOPC=("aopc","mean"))
    ss=stab.merge(rowm,on="row_index",how="left")
    for xcol,ycol in [("mean_support_similarity","mean_pair_spearman"),("mean_support_similarity","mean_top3_jaccard"),("mean_support_similarity","mean_explanation_entropy"),("mean_support_similarity","mean_top3_attribution_share"),("mean_support_similarity","MoDSF_AOPC"),("error_frequency_across_5_seeds","mean_pair_cosine")]:
        r,p=spearmanr(ss[xcol],ss[ycol]);sec.append({"role":"SECONDARY","x":xcol,"y":ycol,"spearman_rho":float(r),"bootstrap95_low":math.nan,"bootstrap95_high":math.nan,"p_value":float(p)})
    adj=C.holm_adjust([z["p_value"] for z in sec])
    for z,a in zip(sec,adj):z["holm_adjusted_p"]=float(a)
    assoc.extend(sec)
    auc,aucl,auch=C.bootstrap_binary_auc_ci(stab.any_error_across_5_seeds,1-stab.mean_pair_cosine,seed=C.BOOT_SEED+3550)
    assoc.append({"role":"DESCRIPTIVE","x":"1_minus_mean_pair_cosine","y":"any_error_across_5_seeds","spearman_rho":math.nan,"bootstrap95_low":math.nan,"bootstrap95_high":math.nan,"p_value":math.nan,"holm_adjusted_p":math.nan,"error_detection_auroc":auc,"error_detection_auroc_bootstrap95_low":aucl,"error_detection_auroc_bootstrap95_high":auch})
    return pd.DataFrame(rows),pd.DataFrame(assoc),M

def selection_table(family):
    z=family.copy();z["selected_dimension_instances_across_25_models"]=z.mean_selected_dimensions_across_25_models*25;return z[["group","available_dimensions","mean_selected_dimensions_across_25_models","selection_rate_within_family","mean_abs_decision_logit_attribution","bootstrap95_low","bootstrap95_high","descriptive_abs_effect_per_selected_dimension","selected_dimension_instances_across_25_models"]]

def _canonical_curve(F):
    fixed=F[~F.strategy.str.startswith("Random_")].groupby(["strategy","step"],as_index=False).remaining_directed_margin.mean();r=F[F.strategy.str.startswith("Random_")].groupby(["seed","row_index","step"],as_index=False).remaining_directed_margin.mean().groupby("step",as_index=False).remaining_directed_margin.mean();r["strategy"]="RandomMean";return pd.concat([fixed,r],ignore_index=True)
def _donor_curve(DF):return DF.groupby(["strategy","step"],as_index=False).remaining_directed_margin.mean()

def make_figures(root,superdf,family,classdf,F,DF,method,shaprr,stab,suptab):
    import matplotlib.pyplot as plt
    C.configure_plot();R=root/C.REPORT_REL
    # X1 supergroups
    q=superdf[superdf.class_scope=="class_balanced_all"]
    fig,ax=plt.subplots(figsize=(7,5));ax.bar(q.supergroup,q.mean_abs_exact_two_player_shapley);ax.errorbar(q.supergroup,q.mean_abs_exact_two_player_shapley,yerr=np.vstack([q.mean_abs_exact_two_player_shapley-q.bootstrap95_low,q.bootstrap95_high-q.mean_abs_exact_two_player_shapley]),fmt="none",capsize=4);ax.set_ylabel("Mean |exact 2-group Shapley| (decision logit)");ax.set_title("X1. RichRep vs ESM2 Evidence Contribution");C.save_fig(fig,R/"FIG_X1_SUPERGROUP_EXACT_SHAPLEY");plt.close(fig)
    # X2 family importance
    q=family.sort_values("mean_abs_decision_logit_attribution");fig,ax=plt.subplots(figsize=(9,7));ax.barh(q.group,q.mean_abs_decision_logit_attribution);ax.errorbar(q.mean_abs_decision_logit_attribution,q.group,xerr=np.vstack([q.mean_abs_decision_logit_attribution-q.bootstrap95_low,q.bootstrap95_high-q.mean_abs_decision_logit_attribution]),fmt="none",capsize=3);ax.set_xlabel("Mean absolute decision-logit attribution");ax.set_title("X2. Class-Balanced Cross-Fitted Family Attribution");C.save_fig(fig,R/"FIG_X2_FAMILY_ATTRIBUTION");plt.close(fig)
    # X3 class conditional heatmap
    piv=classdf.pivot(index="class_scope",columns="group",values="mean_abs_decision_logit_attribution").loc[["BBBP_positive","BBBP_negative"],C.GROUP_NAMES];fig,ax=plt.subplots(figsize=(12,3.6));im=ax.imshow(piv.to_numpy(),aspect="auto");ax.set_xticks(range(12));ax.set_xticklabels(C.GROUP_NAMES,rotation=45,ha="right");ax.set_yticks([0,1]);ax.set_yticklabels(["BBBP+","BBBP−"]);ax.set_title("X3. Class-Conditional Attribution Magnitude");fig.colorbar(im,ax=ax,label="Mean absolute decision-logit attribution");C.save_fig(fig,R/"FIG_X3_CLASS_CONDITIONAL_ATTRIBUTION");plt.close(fig)
    # X4 centered faithfulness
    curve=_canonical_curve(F);fig,ax=plt.subplots(figsize=(8,6));
    for s in ["MoDSF","RandomMean","LRF","MOF"]:
        g=curve[curve.strategy==s].sort_values("step");ax.plot(g.step,g.remaining_directed_margin,marker="o",label=s)
    ax.axhline(0,linewidth=1);ax.set_xlabel("Number of feature families perturbed");ax.set_ylabel("Mean evidence for original decision (logit margin)");ax.set_title("X4. Centered Perturbation Faithfulness");ax.legend();C.save_fig(fig,R/"FIG_X4_CENTERED_FAITHFULNESS");plt.close(fig)
    # X5 donor faithfulness
    curve=_donor_curve(DF);fig,ax=plt.subplots(figsize=(8,6));
    for s in ["MoDSF","Random","LRF"]:
        g=curve[curve.strategy==s].sort_values("step");ax.plot(g.step,g.remaining_directed_margin,marker="o",label=s)
    ax.axhline(0,linewidth=1);ax.set_xlabel("Number of feature families replaced");ax.set_ylabel("Mean evidence for original decision (logit margin)");ax.set_title("X5. Empirical-Donor Faithfulness Robustness");ax.legend();C.save_fig(fig,R/"FIG_X5_DONOR_FAITHFULNESS");plt.close(fig)
    # X6 method agreement
    q=method[method.metric=="absolute-rank Spearman"];fig,ax=plt.subplots(figsize=(9,5));ax.bar(range(len(q)),q["mean"]);ax.errorbar(range(len(q)),q["mean"],yerr=np.vstack([q["mean"]-q.bootstrap95_low,q.bootstrap95_high-q["mean"]]),fmt="none",capsize=4);ax.set_xticks(range(len(q)));ax.set_xticklabels([s.replace("_vs_","\nvs\n").replace("_"," ") for s in q.methods],rotation=0);ax.set_ylabel("Mean absolute-rank Spearman ρ");ax.set_title("X6. Cross-Method Explanation Agreement");C.save_fig(fig,R/"FIG_X6_METHOD_AGREEMENT");plt.close(fig)
    # X7 Shapley convergence
    fig,ax=plt.subplots(figsize=(8,5));ax.hist(shaprr.rho,bins=12);ax.set_xlabel("Per-peptide |rank| Spearman: 16 vs 32 paths");ax.set_ylabel("Unique peptides");ax.set_title("X7. Permutation-Shapley Convergence");C.save_fig(fig,R/"FIG_X7_SHAPLEY_CONVERGENCE");plt.close(fig)
    # X8 support stability
    fig,ax=plt.subplots(figsize=(8,6));ax.scatter(stab.mean_support_similarity,stab.mean_pair_cosine,s=18,alpha=.6);ax.set_xlabel("Mean nearest-training support similarity");ax.set_ylabel("Cross-seed explanation cosine stability");ax.set_title("X8. Support-Aware Explanation Reliability");C.save_fig(fig,R/"FIG_X8_SUPPORT_VS_STABILITY");plt.close(fig)
    # X9 faith by support
    order=["S1_LOW","S2_MIDLOW","S3_MIDHIGH","S4_HIGH"];q=suptab.set_index("similarity_stratum").loc[order].reset_index();fig,ax=plt.subplots(figsize=(8,5));ax.bar(q.similarity_stratum,q.MoDSF_AOPC_mean);ax.errorbar(q.similarity_stratum,q.MoDSF_AOPC_mean,yerr=np.vstack([q.MoDSF_AOPC_mean-q.MoDSF_AOPC_boot95_low,q.MoDSF_AOPC_boot95_high-q.MoDSF_AOPC_mean]),fmt="none",capsize=4);ax.set_ylabel("MoDSF AOPC (decision-logit drop)");ax.set_xlabel("Frozen support stratum");ax.set_title("X9. Explanation Faithfulness Across Training Support");ax.tick_params(axis="x",rotation=15);C.save_fig(fig,R/"FIG_X9_FAITHFULNESS_BY_SUPPORT");plt.close(fig)
    # X10 error frequency vs instability
    fig,ax=plt.subplots(figsize=(8,5));levels=sorted(stab.error_frequency_across_5_seeds.unique());vals=[1-stab.loc[np.isclose(stab.error_frequency_across_5_seeds,v),"mean_pair_cosine"] for v in levels];ax.boxplot(vals,labels=[f"{v:.1f}" for v in levels],showfliers=False);ax.set_xlabel("Fraction of seeds misclassifying peptide");ax.set_ylabel("Explanation instability (1 − cosine stability)");ax.set_title("X10. Explanation Instability vs Error Frequency");C.save_fig(fig,R/"FIG_X10_INSTABILITY_VS_ERROR_FREQUENCY");plt.close(fig)
    # X11 selection vs attribution
    fig,ax=plt.subplots(figsize=(8,6));ax.scatter(family.selection_rate_within_family,family.mean_abs_decision_logit_attribution,s=45)
    for r in family.itertuples():ax.annotate(r.group,(r.selection_rate_within_family,r.mean_abs_decision_logit_attribution),fontsize=9)
    ax.set_xlabel("Mean selected fraction within family");ax.set_ylabel("Mean absolute decision-logit attribution");ax.set_title("X11. Feature Selection Frequency vs Predictive Attribution");C.save_fig(fig,R/"FIG_X11_SELECTION_VS_ATTRIBUTION");plt.close(fig)

def write_tables(root,tables):
    R=root/C.REPORT_REL;R.mkdir(parents=True,exist_ok=True)
    specs={
      "super":("Q1 Table X1. Exact two-supergroup RichRep-versus-ESM2 attribution under held-out cross-fitted development models.","tab:xai-supergroups"),
      "family":("Q1 Table X2. Class-balanced cross-fitted feature-family attribution with unique-peptide bootstrap intervals.","tab:xai-families"),
      "class":("Q1 Table X3. Class-conditional feature-family attribution for BBBP-positive and BBBP-negative peptides.","tab:xai-class"),
      "faith":("Q1 Table X4. Centered perturbation faithfulness; paired inference uses unique peptides after averaging the five held-out seed explanations.","tab:xai-faith"),
      "donfaith":("Q1 Table X5. Empirical outer-training donor perturbation robustness using fixed donor trajectories.","tab:xai-donor-faith"),
      "method":("Q1 Table X6. Agreement among centered occlusion, empirical-donor replacement and group permutation-Shapley explanations.","tab:xai-method"),
      "shapconv":("Q1 Table X7. Convergence of the prespecified group permutation-Shapley audit.","tab:xai-shapconv"),
      "stability":("Q1 Table X8. Unique-peptide five-seed explanation stability and error frequency.","tab:xai-stability"),
      "support":("Q1 Table X9. Explanation properties across fold-specific S1-S4 training-support strata; a peptide may occupy different strata across repeated outer splits.","tab:xai-support"),
      "assoc":("Q1 Table X10. Predeclared support-aware explanation-reliability associations.","tab:xai-assoc"),
      "selection":("Q1 Table X11. MI-selection frequency versus predictive attribution; selection frequency is not interpreted as importance.","tab:xai-selection"),
    }
    for k,df in tables.items():
        csv,tex=TABLES[k];C.atomic_csv(R/csv,df);C.write_latex(df,R/tex,*specs[k])

def self_test():
    z=pd.DataFrame({"seed":[1,1,1,1,1,1,1],"row_index":[0]*7,"strategy":["MoDSF","LRF","MOF","Random_1","Random_2","Random_3","Random_4"],"step":[1]*7,"decision_logit_drop":range(7),"final_drop":range(7)})
    # canonical random aggregation path should retain one RandomMean row.
    q=canonical_faith_seed(pd.concat([z.assign(step=1),z.assign(step=2)],ignore_index=True));assert "RandomMean" in set(q.strategy)
    print("ATTEMPT5 XAI v1.1.6.1 Q1 ANALYSIS SELF-TEST: PASS")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test();return 0
    root=a.root.expanduser().resolve();lock=C.load_protocol(root);pre=C.load_verified_preflight(root);can=C.load_verified_canary(root);support=C.validate_similarity_support(root);A,U,F,D,DF,S=load_all(root,lock)
    C.atomic_csv(root/C.PRIMARY_ATTR_REL,A);C.atomic_csv(root/C.PRIMARY_SUPER_REL,U);C.atomic_csv(root/C.PRIMARY_FAITH_REL,F);C.atomic_csv(root/C.PRIMARY_DONOR_REL,D);C.atomic_csv(root/C.PRIMARY_DONOR_FAITH_REL,DF);C.atomic_csv(root/C.PRIMARY_SHAP_REL,S)
    family,classdf=family_tables(A);superdf=supergroup_table(U);faith,faith_seed,faith_row=faithfulness_table(F);donfaith,don_seed,don_row=donor_faith_table(DF);method=method_agreement(A,D,S);shapconv,shaprr=shapley_convergence(S);stab=stability_table(A,support);suptab,assoc,_=support_analysis(A,faith_seed,stab,support);selection=selection_table(family)
    tables={"super":superdf,"family":family,"class":classdf,"faith":faith,"donfaith":donfaith,"method":method,"shapconv":shapconv,"stability":stab,"support":suptab,"assoc":assoc,"selection":selection};write_tables(root,tables);make_figures(root,superdf,family,classdf,F,DF,method,shaprr,stab,suptab)
    # Bind every Q1 table/figure in the primary closure before protected confirmation.
    report_files=sorted(p for p in (root/C.REPORT_REL).rglob("*") if p.is_file() and p!=root/C.PRIMARY_Q1_V116_REL)
    artifacts={str(p.relative_to(root)):C.sha256_file(p) for p in report_files}
    f1=faith[faith.comparison=="MoDSF_minus_RandomMean"].iloc[0];f2=faith[faith.comparison=="MoDSF_minus_LRF"].iloc[0];d1=donfaith[donfaith.comparison=="MoDSF_minus_Random"].iloc[0];prim=assoc[assoc.role=="PRIMARY"].iloc[0]
    closure={"stage":C.STAGE,"version":C.VERSION,"status":"PASS","scientific_decision":"PRIMARY_CROSSFITTED_XAI_COMPLETE_NO_MODEL_CHANGE","protocol_lock_payload_sha256":lock["lock_payload_sha256"],"amendment_payload_sha256":lock["technical_amendment_v1_1_6_1"]["amendment_payload_sha256"],"preflight_payload_sha256":pre["preflight_payload_sha256"],"canary_payload_sha256":can["canary_payload_sha256"],"primary_unique_peptides":682,"heldout_explanation_instances":3410,"primary_faithfulness":{"MoDSF_minus_RandomMean_AOPC":float(f1.mean_AOPC_or_difference),"bootstrap95":[float(f1.bootstrap95_low),float(f1.bootstrap95_high)],"holm_p":float(f1.holm_adjusted_p),"MoDSF_minus_LRF_AOPC":float(f2.mean_AOPC_or_difference),"MoDSF_minus_LRF_bootstrap95":[float(f2.bootstrap95_low),float(f2.bootstrap95_high)],"MoDSF_minus_LRF_holm_p":float(f2.holm_adjusted_p)},"donor_baseline_robustness":{"MoDSF_minus_Random_AOPC":float(d1.mean_AOPC_or_difference),"bootstrap95":[float(d1.bootstrap95_low),float(d1.bootstrap95_high)]},"primary_support_association":{"rho":float(prim.spearman_rho),"bootstrap95":[float(prim.bootstrap95_low),float(prim.bootstrap95_high)],"p_value":float(prim.p_value)},"method_agreement_records":method.to_dict("records"),"shapley_convergence_records":shapconv.to_dict("records"),"claim_boundary":["Model-faithful explanation evidence is not biological causality.","Primary estimand is class-balanced cross-fitted development attribution, not population feature importance.","No XAI result may change the frozen T4+D1 predictor."],"q1_artifact_sha256":artifacts,"protected_xai_used":False,"predictive_model_changed":False}
    closure["closure_payload_sha256"]=C.canonical_hash(closure);C.atomic_json(root/C.PRIMARY_Q1_V116_REL,closure)
    print("="*108);print("ATTEMPT5 XAI v1.1.6.1 PRIMARY Q1 ANALYSIS: PASS");print("Unique peptides / held-out instances: 682 / 3,410");print(f"MoDSF - RandomMean AOPC: {float(f1.mean_AOPC_or_difference):+.6f}  95% CI [{float(f1.bootstrap95_low):+.6f}, {float(f1.bootstrap95_high):+.6f}]");print(f"MoDSF - LRF AOPC       : {float(f2.mean_AOPC_or_difference):+.6f}  95% CI [{float(f2.bootstrap95_low):+.6f}, {float(f2.bootstrap95_high):+.6f}]");print(f"Support vs cosine stability rho: {float(prim.spearman_rho):+.4f}");print("Protected XAI used: FALSE");print("Predictor changed: FALSE");print("Next: python code/202_attempt5_freeze_xai_primary_conclusions_v1_1_6_1.py")
    return 0
if __name__=="__main__":raise SystemExit(main())
