#!/usr/bin/env python3
from __future__ import annotations
import argparse, gc, math, signal, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import attempt5_xai_common_v1_1_3 as C

STOP=False
def _signal(signum,frame):
    global STOP;STOP=True;print("\n[SAFE PAUSE REQUESTED] Current fold will finish and save atomically.",flush=True)

def _rows_for_fold(cohort:set[int],va:np.ndarray)->np.ndarray:
    vs=set(map(int,va));return np.asarray(sorted(r for r in cohort if r in vs),dtype=int)

def centered_attributions(bio,bundle,model,view,base,threshold,threshold_hex,rows,seed,fold):
    groups=C.local_group_columns(view.selected);base_l=C.logit(base);tlog=float(C.logit([threshold])[0]);margin=base_l-tlog;direction=np.where(margin>=0,1.,-1.);pred=(base>=threshold).astype(np.int8)
    rec=[]
    for gn in C.GROUP_NAMES:
        cols=groups[gn];xm=np.array(view.val,copy=True)
        if len(cols):xm[:,cols]=0.
        pm=bio.predict_pos(model,xm);dl=base_l-C.logit(pm);directed=direction*dl
        gdef=next(g for g in C.GROUPS if g["name"]==gn)
        for j,r in enumerate(rows):
            rec.append({"seed":seed,"outer_fold":fold,"row_index":int(r),"row_id":str(bundle.manifest.iloc[int(r)].row_id),"label":int(bundle.y[int(r)]),"threshold_full_precision":threshold,"threshold_hex":threshold_hex,"baseline_probability":float(base[j]),"baseline_logit":float(base_l[j]),"baseline_decision_margin":float(margin[j]),"baseline_prediction":int(pred[j]),"error":int(pred[j]!=bundle.y[int(r)]),"group":gn,"supergroup":gdef["supergroup"],"available_dimensions":int(gdef["available_dim"]),"group_selected_features":int(len(cols)),"center_mask_probability":float(pm[j]),"delta_positive_logit":float(dl[j]),"decision_directed_contribution":float(directed[j]),"abs_decision_directed_contribution":float(abs(directed[j]))})
    return pd.DataFrame(rec)

def exact_supergroups(bio,bundle,model,view,base,threshold,threshold_hex,rows,seed,fold):
    sup=C.local_supergroup_columns(view.selected);full_l=C.logit(base);tlog=float(C.logit([threshold])[0]);direction=np.where(full_l-tlog>=0,1.,-1.)
    zero=np.zeros_like(view.val);p0=bio.predict_pos(model,zero);l0=C.logit(p0)
    rich=np.zeros_like(view.val);rich[:,sup["RichRep"]]=view.val[:,sup["RichRep"]];pr=bio.predict_pos(model,rich);lr=C.logit(pr)
    esm=np.zeros_like(view.val);esm[:,sup["ESM2"]]=view.val[:,sup["ESM2"]];pe=bio.predict_pos(model,esm);le=C.logit(pe)
    phi_r=.5*((lr-l0)+(full_l-le));phi_e=.5*((le-l0)+(full_l-lr));eff=phi_r+phi_e-(full_l-l0)
    rec=[]
    for j,r in enumerate(rows):
        for gn,phi,occl,sel in [("RichRep",phi_r,full_l-le,len(sup["RichRep"])),("ESM2",phi_e,full_l-lr,len(sup["ESM2"]))]:
            rec.append({"seed":seed,"outer_fold":fold,"row_index":int(r),"row_id":str(bundle.manifest.iloc[int(r)].row_id),"label":int(bundle.y[int(r)]),"threshold_full_precision":threshold,"threshold_hex":threshold_hex,"baseline_probability":float(base[j]),"supergroup":gn,"selected_features":int(sel),"exact_two_player_shapley_positive_logit":float(phi[j]),"exact_two_player_shapley_decision_directed":float(direction[j]*phi[j]),"abs_exact_two_player_shapley":float(abs(phi[j])),"direct_occlusion_positive_logit":float(occl[j]),"direct_occlusion_decision_directed":float(direction[j]*occl[j]),"empty_baseline_probability":float(p0[j]),"rich_only_probability":float(pr[j]),"esm_only_probability":float(pe[j]),"efficiency_residual":float(eff[j])})
    return pd.DataFrame(rec)

def _orders(vals:np.ndarray,seed:int,row:int):
    out={"MoDSF":np.argsort(-vals,kind="mergesort"),"LRF":np.argsort(np.abs(vals),kind="mergesort"),"MOF":np.argsort(vals,kind="mergesort")}
    for q in range(C.RANDOM_REPS):out[f"Random_{q+1}"]=np.random.default_rng(C.stable_int("xai-random",seed,row,q)).permutation(len(C.GROUP_NAMES))
    return out

def centered_faithfulness(bio,model,view,base,threshold,rows,attrib,seed,fold):
    groups=C.local_group_columns(view.selected);base_l=C.logit(base);tlog=float(C.logit([threshold])[0]);direction=np.where(base_l-tlog>=0,1.,-1.);base_directed=np.abs(base_l-tlog)
    piv=attrib.pivot(index="row_index",columns="group",values="decision_directed_contribution").loc[list(map(int,rows)),C.GROUP_NAMES]
    all_orders={int(r):_orders(piv.loc[int(r)].to_numpy(float),seed,int(r)) for r in rows};rec=[]
    strategies=["MoDSF","LRF","MOF"]+[f"Random_{q+1}" for q in range(C.RANDOM_REPS)]
    for strategy in strategies:
        big=[];meta=[]
        for j,r in enumerate(rows):
            order=all_orders[int(r)][strategy];rec.append({"seed":seed,"outer_fold":fold,"row_index":int(r),"strategy":strategy,"step":0,"fraction_masked":0.,"masked_groups":"","probability":float(base[j]),"remaining_directed_margin":float(base_directed[j]),"decision_logit_drop":0.})
            cur=view.val[j].copy()
            for k,gi in enumerate(order,1):
                gn=C.GROUP_NAMES[int(gi)];cols=groups[gn]
                if len(cols):cur[cols]=0.
                big.append(cur.copy());meta.append((j,int(r),k,order))
        pp=bio.predict_pos(model,np.asarray(big,np.float32))
        for p,(j,r,k,order) in zip(pp,meta):
            rem=float(direction[j]*(float(C.logit([p])[0])-tlog));rec.append({"seed":seed,"outer_fold":fold,"row_index":r,"strategy":strategy,"step":k,"fraction_masked":k/len(C.GROUP_NAMES),"masked_groups":"|".join(C.GROUP_NAMES[int(i)] for i in order[:k]),"probability":float(p),"remaining_directed_margin":rem,"decision_logit_drop":float(base_directed[j]-rem)})
    return pd.DataFrame(rec)

def donor_rows_for_query(ntrain:int,seed:int,row:int)->np.ndarray:
    if ntrain<C.DONOR_REPS:raise C.XAIError("Training fold smaller than donor count")
    return np.random.default_rng(C.stable_int("xai-donors",seed,row)).choice(ntrain,size=C.DONOR_REPS,replace=False)

def donor_single_group(bio,bundle,model,view,base,threshold,rows,donor_set,seed,fold,tr):
    groups=C.local_group_columns(view.selected);base_l=C.logit(base);tlog=float(C.logit([threshold])[0]);direction=np.where(base_l-tlog>=0,1.,-1.);big=[];meta=[]
    for j,r in enumerate(rows):
        if int(r) not in donor_set:continue
        donors=donor_rows_for_query(len(view.train),seed,int(r))
        for di,dpos in enumerate(donors,1):
            for gn in C.GROUP_NAMES:
                cols=groups[gn];xm=view.val[j].copy()
                if len(cols):xm[cols]=view.train[int(dpos),cols]
                big.append(xm);meta.append((j,int(r),gn,di,int(dpos)))
    if not big:return pd.DataFrame()
    pp=bio.predict_pos(model,np.asarray(big,np.float32));rec=[]
    for p,(j,r,gn,di,dpos) in zip(pp,meta):
        dl=float(base_l[j]-float(C.logit([p])[0]));rec.append({"seed":seed,"outer_fold":fold,"row_index":r,"group":gn,"donor_rep":di,"donor_row_index":int(tr[dpos]),"baseline_probability":float(base[j]),"donor_probability":float(p),"donor_delta_positive_logit":dl,"donor_decision_directed_contribution":float(direction[j]*dl)})
    return pd.DataFrame(rec)

def donor_faithfulness(bio,model,view,base,threshold,rows,donor_set,attrib,seed,fold,tr):
    groups=C.local_group_columns(view.selected);base_l=C.logit(base);tlog=float(C.logit([threshold])[0]);direction=np.where(base_l-tlog>=0,1.,-1.);base_directed=np.abs(base_l-tlog);piv=attrib.pivot(index="row_index",columns="group",values="decision_directed_contribution").loc[list(map(int,rows)),C.GROUP_NAMES];rec=[];big=[];meta=[]
    for j,r in enumerate(rows):
        if int(r) not in donor_set:continue
        vals=piv.loc[int(r)].to_numpy(float);donors=donor_rows_for_query(len(view.train),seed,int(r))
        for di,dpos in enumerate(donors,1):
            strategies={"MoDSF":np.argsort(-vals,kind="mergesort"),"LRF":np.argsort(np.abs(vals),kind="mergesort"),"Random":np.random.default_rng(C.stable_int("xai-donor-random",seed,int(r),di)).permutation(len(C.GROUP_NAMES))}
            for strategy,order in strategies.items():
                rec.append({"seed":seed,"outer_fold":fold,"row_index":int(r),"donor_rep":di,"donor_row_index":int(tr[int(dpos)]),"strategy":strategy,"step":0,"fraction_masked":0.,"replaced_groups":"","probability":float(base[j]),"remaining_directed_margin":float(base_directed[j]),"decision_logit_drop":0.})
                cur=view.val[j].copy()
                for k,gi in enumerate(order,1):
                    gn=C.GROUP_NAMES[int(gi)];cols=groups[gn]
                    if len(cols):cur[cols]=view.train[int(dpos),cols]
                    big.append(cur.copy());meta.append((j,int(r),di,int(dpos),strategy,k,order))
    if big:
        pp=bio.predict_pos(model,np.asarray(big,np.float32))
        for p,(j,r,di,dpos,strategy,k,order) in zip(pp,meta):
            rem=float(direction[j]*(float(C.logit([p])[0])-tlog));rec.append({"seed":seed,"outer_fold":fold,"row_index":r,"donor_rep":di,"donor_row_index":int(tr[dpos]),"strategy":strategy,"step":k,"fraction_masked":k/len(C.GROUP_NAMES),"replaced_groups":"|".join(C.GROUP_NAMES[int(i)] for i in order[:k]),"probability":float(p),"remaining_directed_margin":rem,"decision_logit_drop":float(base_directed[j]-rem)})
    return pd.DataFrame(rec)

def permutation_shapley(bio,bundle,model,view,base,threshold,rows,shap_set,seed,fold):
    groups=C.local_group_columns(view.selected);chosen=[(j,int(r)) for j,r in enumerate(rows) if int(r) in shap_set];rec=[]
    for j,r in chosen:
        original=view.val[j].copy();zero=np.zeros_like(original);p0=float(bio.predict_pos(model,zero[None,:])[0]);l0=float(C.logit([p0])[0]);full_l=float(C.logit([base[j]])[0]);tlog=float(C.logit([threshold])[0]);direction=1. if full_l-tlog>=0 else -1.
        rng=np.random.default_rng(C.stable_int("xai-shapley",seed,r));perms=[]
        for _ in range(C.SHAPLEY_PATHS//2):
            p=rng.permutation(len(C.GROUP_NAMES));perms.extend([p,p[::-1].copy()])
        if len(perms)!=C.SHAPLEY_PATHS:raise C.XAIError("Shapley path count drift")
        states=[];names=[]
        for perm in perms:
            cur=zero.copy()
            for gi in perm:
                gn=C.GROUP_NAMES[int(gi)];cols=groups[gn]
                if len(cols):cur[cols]=original[cols]
                states.append(cur.copy());names.append(gn)
        ll=C.logit(bio.predict_pos(model,np.asarray(states,np.float32)));contrib={g:[] for g in C.GROUP_NAMES};q=0
        for _perm in perms:
            prev=l0
            for _ in range(len(C.GROUP_NAMES)):
                gn=names[q];now=float(ll[q]);q+=1;contrib[gn].append(now-prev);prev=now
        sums16=0.;sums32=0.;rows0=[]
        for gn in C.GROUP_NAMES:
            a=np.asarray(contrib[gn],float);m16=float(a[:C.SHAPLEY_HALF_PATHS].mean());m32=float(a.mean());sums16+=m16;sums32+=m32;rows0.append({"seed":seed,"outer_fold":fold,"row_index":r,"row_id":str(bundle.manifest.iloc[r].row_id),"label":int(bundle.y[r]),"group":gn,"paths_half":C.SHAPLEY_HALF_PATHS,"paths_full":C.SHAPLEY_PATHS,"shapley16_positive_logit":m16,"shapley32_positive_logit":m32,"shapley16_decision_directed":float(direction*m16),"shapley32_decision_directed":float(direction*m32),"shapley_path_sd":float(a.std(ddof=1)),"zero_baseline_probability":p0,"baseline_probability":float(base[j]),"full_minus_empty_logit":float(full_l-l0)})
        residual16=sums16-(full_l-l0);residual32=sums32-(full_l-l0)
        for z in rows0:z["efficiency_residual16"]=float(residual16);z["efficiency_residual32"]=float(residual32)
        rec.extend(rows0)
    return pd.DataFrame(rec)

def run_fold(root,bio,bundle,ck,primary_set,donor_set,shap_set,seed,fold,canary=False):
    splits=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(bundle.y)),bundle.y));tr,va=splits[fold-1];rows=_rows_for_fold(primary_set,va)
    if canary:
        sh=[r for r in rows if int(r) in shap_set][:2];dn=[r for r in rows if int(r) in donor_set and int(r) not in set(sh)][:2];rest=[r for r in rows if int(r) not in set(sh+dn)];rows=np.asarray((list(map(int,sh))+list(map(int,dn))+list(map(int,rest)))[:6],int)
    if not len(rows):raise C.XAIError(f"No XAI rows seed={seed} fold={fold}")
    start=time.time();view,model,base,ref,threshold,threshold_hex,fitmeta=C.reconstruct_fold_model(bio,bundle,ck,root,seed,fold,tr,va,rows)
    attrib=centered_attributions(bio,bundle,model,view,base,threshold,threshold_hex,rows,seed,fold);superdf=exact_supergroups(bio,bundle,model,view,base,threshold,threshold_hex,rows,seed,fold);faith=centered_faithfulness(bio,model,view,base,threshold,rows,attrib,seed,fold);donor=donor_single_group(bio,bundle,model,view,base,threshold,rows,donor_set,seed,fold,tr);donfaith=donor_faithfulness(bio,model,view,base,threshold,rows,donor_set,attrib,seed,fold,tr);shap=permutation_shapley(bio,bundle,model,view,base,threshold,rows,shap_set,seed,fold);elapsed=time.time()-start
    sel=np.asarray(view.selected,int);selhash=C.sha256_text(",".join(map(str,sel.tolist())));counts={gn:int(len(cols)) for gn,cols in C.local_group_columns(sel).items()}
    del model,view;gc.collect()
    try:
        import torch;torch.cuda.empty_cache()
    except Exception:pass
    if canary:return {"elapsed_seconds":elapsed,"rows":len(rows),"attribution_rows":len(attrib),"supergroup_rows":len(superdf),"faithfulness_rows":len(faith),"donor_rows":len(donor),"donor_faithfulness_rows":len(donfaith),"shapley_rows":len(shap),"baseline_max_abs_vs_authoritative_T4":fitmeta["max_abs_probability_delta"],"baseline_mean_abs_vs_authoritative_T4":fitmeta["mean_abs_probability_delta"]}
    out=C.xai_fold_output_paths(root,seed,fold);C.atomic_csv(out["attrib"],attrib);C.atomic_csv(out["super"],superdf);C.atomic_csv(out["faith"],faith);C.atomic_csv(out["donor"],donor);C.atomic_csv(out["donor_faith"],donfaith);C.atomic_csv(out["shap"],shap)
    arts={str(out[k].relative_to(root)):C.sha256_file(out[k]) for k in ("attrib","super","faith","donor","donor_faith","shap")}
    aud={"stage":C.STAGE,"version":C.VERSION,"status":"PASS","protocol_lock_payload_sha256":C.load_protocol(root)["lock_payload_sha256"],"technical_amendment_payload_sha256":C.verify_amendment(root)["amendment_payload_sha256"],"dynamic_import_amendment_payload_sha256":C.verify_patch(root)["amendment_payload_sha256"],"seed":seed,"outer_fold":fold,"xai_rows":int(len(rows)),"threshold_full_precision":threshold,"threshold_hex":threshold_hex,"fit_reproduction":fitmeta,"selected_global_indices_sha256":selhash,"selected_family_counts":counts,"elapsed_seconds":elapsed,"artifacts":arts,"frozen_model_reconstruction_refit":True,"new_model_development_or_selection":False,"reconstruction_role":"exact-contract historical Stage4B3C/D T4 outer-fold reconstruction under TabPFN 7.1.1 solely for perturbation XAI; no parameter choice is changed","protected_data_accessed_by_this_fold":False,"predictive_model_change":False}
    C.atomic_json(out["audit"],aud);return aud

def verify_existing(root,seed,fold,locksha):
    out=C.xai_fold_output_paths(root,seed,fold)
    if not out["audit"].is_file():return None
    a=C.read_json(out["audit"])
    if a.get("status")!="PASS" or a.get("protocol_lock_payload_sha256")!=locksha or a.get("technical_amendment_payload_sha256")!=C.verify_amendment(root)["amendment_payload_sha256"] or a.get("dynamic_import_amendment_payload_sha256")!=C.verify_patch(root)["amendment_payload_sha256"]:raise C.XAIError(f"Existing fold audit invalid {seed}/{fold}")
    for rel,w in a.get("artifacts",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w:raise C.XAIError(f"Existing fold artifact drift: {rel}")
    return a

def self_test():
    vals=np.array([2.,-8.,.1]);ords=_orders(vals,101,7);assert ords["MoDSF"][0]==0 and ords["LRF"][0]==2 and ords["MOF"][0]==1;assert len([k for k in ords if k.startswith("Random_")])==4
    d=donor_rows_for_query(100,101,7);assert len(set(d))==C.DONOR_REPS
    print("ATTEMPT5 XAI v1.1.3 PRIMARY RUNNER SELF-TEST: PASS")
    print("MoDSF/LRF/MOF semantics          : PASS")
    print("4 deterministic random controls : PASS")
    print("Fixed donor trajectories         : PASS")

def parse_ints(s):return [int(v) for v in s.split(",") if v.strip()]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT);ap.add_argument("--seeds",default="101,202,303,404,505");ap.add_argument("--folds",default="1,2,3,4,5");ap.add_argument("--canary",action="store_true");ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test();return 0
    root=a.root.expanduser().resolve();lock=C.load_protocol(root);bio,bundle,env,ck=C.load_bio(root);primary=pd.read_csv(C.require(root/C.PRIMARY_COHORT_REL));donor=pd.read_csv(C.require(root/C.DONOR_COHORT_REL));shap=pd.read_csv(C.require(root/C.SHAPLEY_COHORT_REL));primary_set=set(primary.row_index.astype(int));donor_set=set(donor.row_index.astype(int));shap_set=set(shap.row_index.astype(int));signal.signal(signal.SIGINT,_signal);signal.signal(signal.SIGTERM,_signal)
    if a.canary:
        p=root/C.AUDIT_REL/"ATTEMPT5_XAI_RUNTIME_CANARY_v1.1.3.json";p.parent.mkdir(parents=True,exist_ok=True)
        amendment=C.verify_amendment(root);patch=C.verify_patch(root)
        if p.exists():
            old=C.read_json(p)
            if old.get("status")!="PASS" or old.get("technical_amendment_payload_sha256")!=amendment["amendment_payload_sha256"] or old.get("dynamic_import_amendment_payload_sha256")!=patch["amendment_payload_sha256"]:
                raise C.XAIError("Existing v1.1.3 canary is not reusable")
            info=old
        else:
            info=run_fold(root,bio,bundle,ck,primary_set,donor_set,shap_set,101,1,True)
            C.atomic_json(p,{"stage":C.STAGE,"version":"1.1.3","status":"PASS","role":"RUNTIME_AND_REPRODUCTION_ONLY_NO_SCIENTIFIC_XAI_CONCLUSION","technical_amendment_payload_sha256":amendment["amendment_payload_sha256"],"dynamic_import_amendment_payload_sha256":patch["amendment_payload_sha256"],**info,"protected_access":False})
        print("="*108);print("ATTEMPT5 XAI v1.1.3 HISTORICAL-RUNTIME CANARY: PASS");print(f"Rows: {info['rows']} | elapsed: {info['elapsed_seconds']/60:.2f} min");print(f"max|rebuilt T4 - authoritative T4 OOF| = {info['baseline_max_abs_vs_authoritative_T4']:.6g}");print("Scientific XAI conclusion: NONE");print("STOP HERE and inspect the canary before full execution.");return 0
    seeds=parse_ints(a.seeds);folds=parse_ints(a.folds)
    if not set(seeds)<=set(C.SEEDS) or not set(folds)<={1,2,3,4,5}:raise ValueError("Invalid seed/fold subset")
    total=len(seeds)*len(folds);done=0;t0=time.time();times=[]
    for seed in seeds:
        for fold in folds:
            old=verify_existing(root,seed,fold,lock["lock_payload_sha256"])
            if old is None:aud=run_fold(root,bio,bundle,ck,primary_set,donor_set,shap_set,seed,fold,False);times.append(float(aud["elapsed_seconds"]));tag="PASS"
            else:aud=old;times.append(float(old["elapsed_seconds"]));tag="REUSE"
            done+=1;eta=(total-done)*(sum(times)/len(times));print(f"[{done:02d}/{total:02d}] {tag} seed={seed} fold={fold} rows={aud['xai_rows']} fold={aud['elapsed_seconds']/60:.1f}m elapsed={(time.time()-t0)/60:.1f}m ETA={eta/60:.1f}m",flush=True)
            if STOP:print("\nSAFE PAUSE COMPLETE. Rerun identical command to resume.");return 130
    if set(seeds)==set(C.SEEDS) and set(folds)=={1,2,3,4,5}:print("\nATTEMPT5 XAI v1.1.3 PRIMARY CROSSFITTED EXECUTION: COMPLETE\nProtected XAI used: FALSE\nNext: python code/179_attempt5_xai_primary_analyze_q1_v1_1_3.py")
    else:print("Subset execution complete; no primary aggregation until all 25 folds exist.")
    return 0
if __name__=="__main__":raise SystemExit(main())
