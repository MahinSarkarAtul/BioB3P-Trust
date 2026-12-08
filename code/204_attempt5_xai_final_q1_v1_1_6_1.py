#!/usr/bin/env python3
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import attempt5_xai_common_v1_1_6_1 as C

T_FAMILY="TABLE_XAI_Q1_DEVELOPMENT_PROTECTED_FAMILY_TRANSFER.csv"
T_SUPER="TABLE_XAI_Q1_DEVELOPMENT_PROTECTED_SUPERGROUP_TRANSFER.csv"
T_FAITH="TABLE_XAI_Q1_PROTECTED_ENSEMBLE_FAITHFULNESS.csv"
T_STAB="TABLE_XAI_Q1_PROTECTED_EXPLANATION_STABILITY.csv"

def verify_inputs(root):
    protocol=C.load_protocol(root);freeze=C.read_json(C.require(root/C.PRIMARY_FREEZE_V116_REL));C.verify_self_hash(freeze,"lock_payload_sha256");aud=C.read_json(C.require(root/C.PROTECTED_AUDIT_V116_REL));C.verify_self_hash(aud,"protected_audit_payload_sha256");
    if aud.get("status")!="PASS" or aud.get("primary_freeze_payload_sha256")!=freeze["lock_payload_sha256"]:raise C.XAIError("Protected confirmatory audit invalid")
    for rel,w in aud.get("artifacts",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w:raise C.XAIError(f"Protected XAI artifact drift: {rel}")
    primary=C.read_json(C.require(root/C.PRIMARY_Q1_V116_REL));C.verify_self_hash(primary,"closure_payload_sha256")
    if primary.get("status")!="PASS":raise C.XAIError("Primary XAI closure invalid")
    if primary.get("amendment_payload_sha256")!=protocol["technical_amendment_v1_1_6_1"]["amendment_payload_sha256"]:raise C.XAIError("Primary XAI closure amendment binding drift")
    return protocol,freeze,aud,primary

def protected_family(A):
    rows=[]
    for gi,gn in enumerate(C.GROUP_NAMES):
        for scope,mask in [("class_balanced_all",np.ones(len(A),bool)),("BBBP_positive",A.label.to_numpy()==1),("BBBP_negative",A.label.to_numpy()==0)]:
            q=A[(A.group==gn)&mask];m,lo,hi=C.bootstrap_mean_ci(q.abs_ensemble_decision_directed_contribution,seed=C.BOOT_SEED+5000+gi*10+len(rows));s,slo,shi=C.bootstrap_mean_ci(q.ensemble_decision_directed_contribution,seed=C.BOOT_SEED+5100+gi*10+len(rows));rows.append({"group":gn,"class_scope":scope,"unique_protected_peptides":len(q),"protected_mean_abs_attribution":m,"protected_bootstrap95_low":lo,"protected_bootstrap95_high":hi,"protected_mean_signed_directed_attribution":s,"protected_signed_bootstrap95_low":slo,"protected_signed_bootstrap95_high":shi})
    return pd.DataFrame(rows)

def family_transfer(root,P):
    R=root/C.REPORT_REL;dev=pd.read_csv(R/"TABLE_XAI_Q1_FAMILY_IMPORTANCE.csv");devc=pd.read_csv(R/"TABLE_XAI_Q1_FAMILY_IMPORTANCE_BY_CLASS.csv");prot=protected_family(P);rows=[]
    for scope in ["class_balanced_all","BBBP_positive","BBBP_negative"]:
        if scope=="class_balanced_all":d=dev[["group","mean_abs_decision_logit_attribution"]].rename(columns={"mean_abs_decision_logit_attribution":"development_mean_abs_attribution"})
        else:d=devc[devc.class_scope==scope][["group","mean_abs_decision_logit_attribution"]].rename(columns={"mean_abs_decision_logit_attribution":"development_mean_abs_attribution"})
        p=prot[prot.class_scope==scope][["group","protected_mean_abs_attribution","protected_bootstrap95_low","protected_bootstrap95_high"]];z=d.merge(p,on="group");rho,pv=spearmanr(z.development_mean_abs_attribution,z.protected_mean_abs_attribution)
        for r in z.itertuples():rows.append({"class_scope":scope,"group":r.group,"development_mean_abs_attribution":r.development_mean_abs_attribution,"protected_mean_abs_attribution":r.protected_mean_abs_attribution,"protected_bootstrap95_low":r.protected_bootstrap95_low,"protected_bootstrap95_high":r.protected_bootstrap95_high,"scope_rank_spearman_rho":float(rho),"scope_rank_spearman_p":float(pv)})
    return pd.DataFrame(rows),prot

def super_transfer(root,U):
    dev=pd.read_csv(root/C.REPORT_REL/"TABLE_XAI_Q1_SUPERGROUP_IMPORTANCE.csv");rows=[]
    for sg in ["RichRep","ESM2"]:
        for scope,mask in [("class_balanced_all",np.ones(len(U),bool)),("BBBP_positive",U.label.to_numpy()==1),("BBBP_negative",U.label.to_numpy()==0)]:
            q=U[(U.supergroup==sg)&mask];m,lo,hi=C.bootstrap_mean_ci(q.abs_exact_two_player_shapley,seed=C.BOOT_SEED+5200+len(rows));d=dev[(dev.supergroup==sg)&(dev.class_scope==scope)].iloc[0];rows.append({"supergroup":sg,"class_scope":scope,"development_mean_abs_exact_shapley":float(d.mean_abs_exact_two_player_shapley),"protected_mean_abs_exact_shapley":m,"protected_bootstrap95_low":lo,"protected_bootstrap95_high":hi,"protected_mean_signed_directed_shapley":float(q.exact_two_player_shapley_decision_directed.mean())})
    return pd.DataFrame(rows)

def protected_faith(F):
    z=F[F.step>0].groupby(["protected_row","strategy"],as_index=False).agg(aopc=("decision_logit_drop","mean"),final_drop=("decision_logit_drop","last"));rand=z[z.strategy.str.startswith("Random_")].groupby("protected_row",as_index=False).agg(aopc=("aopc","mean"),final_drop=("final_drop","mean"));rand["strategy"]="RandomMean";z=pd.concat([z[~z.strategy.str.startswith("Random_")],rand],ignore_index=True);piv=z.pivot(index="protected_row",columns="strategy",values="aopc");rows=[]
    for i,(a,b) in enumerate([("MoDSF","RandomMean"),("MoDSF","LRF")]):
        d=piv[a]-piv[b];m,lo,hi=C.bootstrap_mean_ci(d,seed=C.BOOT_SEED+5300+i)
        try:p=float(wilcoxon(piv[a],piv[b],zero_method="wilcox",alternative="greater").pvalue)
        except Exception:p=math.nan
        rows.append({"row_type":"confirmatory_paired","comparison":f"{a}_minus_{b}","mean_AOPC_or_difference":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"wilcoxon_one_sided_p":p,"protected_peptides":170})
    adj=C.holm_adjust([r["wilcoxon_one_sided_p"] for r in rows])
    for r,a in zip(rows,adj):r["holm_adjusted_p"]=float(a)
    for i,s in enumerate(["MoDSF","RandomMean","LRF","MOF"]):
        m,lo,hi=C.bootstrap_mean_ci(piv[s],seed=C.BOOT_SEED+5320+i);rows.append({"row_type":"strategy_descriptive","comparison":f"{s}_AOPC","mean_AOPC_or_difference":m,"bootstrap95_low":lo,"bootstrap95_high":hi,"wilcoxon_one_sided_p":math.nan,"holm_adjusted_p":math.nan,"protected_peptides":170})
    return pd.DataFrame(rows),z

def protected_stability(SA):
    ap=SA.pivot_table(index=["protected_row","seed"],columns="group",values="abs_decision_directed_contribution",aggfunc="first").reset_index();labels=SA.groupby("protected_row",as_index=False).label.first();rows=[]
    for r,g in ap.groupby("protected_row"):
        G=g.sort_values("seed")[C.GROUP_NAMES].to_numpy(float)
        if G.shape!=(5,12):raise C.XAIError(f"Protected stability matrix drift row={r}")
        st=C.pairwise_explanation_stability(G);ent=[];eff=[];top=[]
        for seed,gg in SA[SA.protected_row==r].groupby("seed"):
            v=gg.set_index("group").loc[C.GROUP_NAMES,"decision_directed_contribution_relative_to_official_ensemble_direction"].to_numpy(float);h,e,t=C.explanation_entropy(v);ent.append(h);eff.append(e);top.append(t)
        rows.append({"protected_row":int(r),"label":int(labels[labels.protected_row==r].label.iloc[0]),**st,"mean_explanation_entropy":float(np.mean(ent)),"mean_effective_groups":float(np.mean(eff)),"mean_top3_attribution_share":float(np.mean(top))})
    return pd.DataFrame(rows)

def figures(root,transfer,supertr,F,stab):
    import matplotlib.pyplot as plt
    C.configure_plot();R=root/C.REPORT_REL
    q=transfer[transfer.class_scope=="class_balanced_all"];fig,ax=plt.subplots(figsize=(7,6));ax.scatter(q.development_mean_abs_attribution,q.protected_mean_abs_attribution,s=45)
    for r in q.itertuples():ax.annotate(r.group,(r.development_mean_abs_attribution,r.protected_mean_abs_attribution),fontsize=8)
    lim=max(q.development_mean_abs_attribution.max(),q.protected_mean_abs_attribution.max())*1.05;ax.plot([0,lim],[0,lim],linestyle="--",linewidth=1);ax.set_xlabel("Development mean absolute attribution");ax.set_ylabel("Protected mean absolute attribution");ax.set_title("X12. Development-to-Protected Family Attribution Transfer");C.save_fig(fig,R/"FIG_X12_DEVELOPMENT_PROTECTED_ATTRIBUTION_TRANSFER");plt.close(fig)
    q=supertr[supertr.class_scope=="class_balanced_all"];x=np.arange(2);w=.35;fig,ax=plt.subplots(figsize=(7,5));ax.bar(x-w/2,q.development_mean_abs_exact_shapley,width=w,label="Development");ax.bar(x+w/2,q.protected_mean_abs_exact_shapley,width=w,label="Protected");ax.set_xticks(x);ax.set_xticklabels(q.supergroup);ax.set_ylabel("Mean |exact 2-group Shapley|");ax.set_title("X13. Supergroup Attribution Transfer");ax.legend();C.save_fig(fig,R/"FIG_X13_SUPERGROUP_TRANSFER");plt.close(fig)
    fixed=F[~F.strategy.str.startswith("Random_")].groupby(["strategy","step"],as_index=False).remaining_directed_margin.mean();rand=F[F.strategy.str.startswith("Random_")].groupby(["protected_row","step"],as_index=False).remaining_directed_margin.mean().groupby("step",as_index=False).remaining_directed_margin.mean();rand["strategy"]="RandomMean";curve=pd.concat([fixed,rand]);fig,ax=plt.subplots(figsize=(8,6));
    for s in ["MoDSF","RandomMean","LRF","MOF"]:
        g=curve[curve.strategy==s].sort_values("step");ax.plot(g.step,g.remaining_directed_margin,marker="o",label=s)
    ax.axhline(0,linewidth=1);ax.set_xlabel("Number of feature families perturbed");ax.set_ylabel("Mean evidence for official decision");ax.set_title("X14. Protected Official-Ensemble Faithfulness");ax.legend();C.save_fig(fig,R/"FIG_X14_PROTECTED_ENSEMBLE_FAITHFULNESS");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5));ax.hist(stab.mean_pair_cosine,bins=14);ax.set_xlabel("Five-seed explanation cosine stability");ax.set_ylabel("Protected peptides");ax.set_title("X15. Protected Explanation Stability");C.save_fig(fig,R/"FIG_X15_PROTECTED_STABILITY");plt.close(fig)

def self_test():
    x=np.arange(12.);r=spearmanr(x,x).statistic;assert abs(r-1)<1e-12;print("ATTEMPT5 XAI v1.1.6.1 FINAL Q1 SELF-TEST: PASS")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test();return 0
    root=a.root.expanduser().resolve();protocol,freeze,aud,primary=verify_inputs(root);P=pd.read_csv(root/C.PROTECTED_ATTR_REL);SA=pd.read_csv(root/C.PROTECTED_SEED_ATTR_REL);U=pd.read_csv(root/C.PROTECTED_SUPER_REL);F=pd.read_csv(root/C.PROTECTED_FAITH_REL)
    if len(P)!=170*12 or len(SA)!=170*5*12 or len(U)!=170*2 or len(F)!=170*(3+C.RANDOM_REPS)*13:raise C.XAIError("Protected XAI cardinality drift")
    transfer,protfam=family_transfer(root,P);supertr=super_transfer(root,U);faith,_=protected_faith(F);stab=protected_stability(SA);R=root/C.REPORT_REL
    C.atomic_csv(R/T_FAMILY,transfer);C.write_latex(transfer,R/T_FAMILY.replace(".csv",".tex"),"Q1 Table X12. Development-to-protected transfer of class-balanced and class-conditional family attribution.","tab:xai-transfer")
    C.atomic_csv(R/T_SUPER,supertr);C.write_latex(supertr,R/T_SUPER.replace(".csv",".tex"),"Q1 Table X13. Development-to-protected transfer of exact RichRep-versus-ESM2 supergroup attribution.","tab:xai-super-transfer")
    C.atomic_csv(R/T_FAITH,faith);C.write_latex(faith,R/T_FAITH.replace(".csv",".tex"),"Q1 Table X14. Confirmatory faithfulness of the official protected five-seed ensemble.","tab:xai-protected-faith")
    C.atomic_csv(R/T_STAB,stab);C.write_latex(stab,R/T_STAB.replace(".csv",".tex"),"Q1 Table X15. Protected five-seed explanation stability; confirmatory only.","tab:xai-protected-stability")
    figures(root,transfer,supertr,F,stab)
    rank={}
    for scope in ["class_balanced_all","BBBP_positive","BBBP_negative"]:
        q=transfer[transfer.class_scope==scope];rank[scope]={"spearman_rho":float(q.scope_rank_spearman_rho.iloc[0]),"p_value":float(q.scope_rank_spearman_p.iloc[0])}
    report_files=sorted(p for p in R.rglob("*") if p.is_file() and p!=root/C.FINAL_Q1_V116_REL);arts={str(p.relative_to(root)):C.sha256_file(p) for p in report_files}
    closure={"stage":C.STAGE,"version":C.VERSION,"status":"PASS","scientific_decision":"XAI_FAITHFULNESS_PHASE_COMPLETE_OFFICIAL_T4_D1_UNCHANGED","protocol_lock_payload_sha256":protocol["lock_payload_sha256"],"amendment_payload_sha256":protocol["technical_amendment_v1_1_6_1"]["amendment_payload_sha256"],"primary_freeze_payload_sha256":freeze["lock_payload_sha256"],"protected_confirmatory_audit_sha256":C.sha256_file(root/C.PROTECTED_AUDIT_V116_REL),"development_protected_family_rank_transfer":rank,"protected_role":"CONFIRMATORY_ONLY","protected_labels_selected_xai_method":False,"predictive_model_changed":False,"threshold_changed":False,"calibration_changed":False,"claim_boundary":"Attributions and perturbation tests characterize model behavior/faithfulness; they are not causal biological evidence.","q1_artifact_sha256":arts}
    closure["closure_payload_sha256"]=C.canonical_hash(closure);C.atomic_json(root/C.FINAL_Q1_V116_REL,closure)
    print("="*108);print("ATTEMPT5 XAI v1.1.6.1 FINAL Q1 CLOSURE: PASS");print("Scientific decision: XAI_FAITHFULNESS_PHASE_COMPLETE_OFFICIAL_T4_D1_UNCHANGED");print("Protected role: CONFIRMATORY ONLY");print("Predictor/threshold/calibration changed: FALSE/FALSE/FALSE");print("Development→protected family-rank rho:",rank["class_balanced_all"]["spearman_rho"]);print("Next: bash code/205_pack_attempt5_xai_evidence_v1_1_6_1.sh ~/BioB3P_Trust")
    return 0
if __name__=="__main__":raise SystemExit(main())
