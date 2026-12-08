#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd

import attempt5_xai_common_v1_1_6_1 as C

CKREL = C.RESULT_REL / "protected_confirmatory/checkpoints_v1_1_6_1"
PROTECTED_FIDELITY_TOL = 1e-4


def _freeze(root):
    f=C.read_json(C.require(root/C.PRIMARY_FREEZE_V116_REL,"v1.1.6.1 primary XAI conclusions freeze")); C.verify_self_hash(f,"lock_payload_sha256")
    if f.get("status")!="PRIMARY_XAI_CONCLUSIONS_FROZEN_BEFORE_PROTECTED_CONFIRMATION": raise C.XAIError("Primary XAI conclusions are not frozen")
    for rel,w in f.get("bound_primary_q1_artifact_sha256",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w: raise C.XAIError(f"Primary XAI artifact drift after freeze: {rel}")
    return f


def _save_npz(path:Path,**arr):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
    with tmp.open("wb") as h:
        np.savez_compressed(h,**arr); h.flush(); os.fsync(h.fileno())
    os.replace(tmp,path)


def _paths(root, seed, phase):
    d=root/CKREL; return d/f"seed_{seed:04d}_{phase}.npz", d/f"seed_{seed:04d}_{phase}.json"


def build_seed_model(root,bio,bundle,ck,d,seed,Xp):
    prep=d.load_preprocessor(d.preprocessor_path(root,seed)); Xtr=d.transform_preprocessor(np.asarray(bundle.X_fusion),prep); Xt=d.transform_preprocessor(Xp,prep); selected=np.asarray(prep["selected"],int)
    if Xtr.shape!=(7121,700) or Xt.shape!=(170,700) or len(selected)!=700: raise C.XAIError(f"Protected preprocessor shape drift seed={seed}")
    model_seed=d.stable_seed(seed,0,9901); mix_seed=d.stable_seed(seed,0,9902); bio.seed_all(model_seed); perm=np.random.default_rng(mix_seed).permutation(len(bundle.y))
    model,_=bio.build_tabpfn(ck,model_seed); model.fit(Xtr[perm],bundle.y[perm]); bio.verify_fitted_tabpfn(model)
    return model,Xt,selected,int(model_seed),int(mix_seed),C.historical_index_hash(perm)


def pass1_seed(root,bio,bundle,ck,d,seed,Xp,pred,freeze_sha):
    npz,js=_paths(root,seed,"pass1")
    if npz.is_file() and js.is_file():
        o=C.read_json(js); C.verify_self_hash(o,"pass1_payload_sha256")
        if o.get("status")!="PASS" or o.get("freeze_sha")!=freeze_sha or C.sha256_file(npz)!=o.get("npz_sha256"): raise C.XAIError(f"Protected pass1 checkpoint drift seed={seed}")
        with np.load(npz,allow_pickle=False) as z: return {k:np.asarray(z[k]) for k in z.files},o
    if npz.exists() or js.exists(): raise C.XAIError(f"Partial protected pass1 checkpoint seed={seed}")
    model,Xt,selected,model_seed,mix_seed,perm_sha=build_seed_model(root,bio,bundle,ck,d,seed,Xp)
    context_gate=protected_runtime_context_gate(model,Xt,selected)
    base=bio.predict_pos(model,Xt); expected=pred[f"prob_seed_{seed}"].to_numpy(float); delta=np.abs(base-expected)
    if float(delta.max())>PROTECTED_FIDELITY_TOL: raise C.XAIError(f"Protected seed probability reproduction drift seed={seed}: {delta.max():.6g} > {PROTECTED_FIDELITY_TOL}")
    groups=C.local_group_columns(selected); sup=C.local_supergroup_columns(selected); fam=np.empty((170,12),float)
    for gi,gn in enumerate(C.GROUP_NAMES):
        xm=Xt.copy(); cols=groups[gn]
        if len(cols): xm[:,cols]=0.0
        fam[:,gi]=bio.predict_pos(model,xm)  # intact 170-row protected context
    zero=bio.predict_pos(model,np.zeros_like(Xt)); rich=np.zeros_like(Xt); rich[:,sup["RichRep"]]=Xt[:,sup["RichRep"]]; pr=bio.predict_pos(model,rich)
    esm=np.zeros_like(Xt); esm[:,sup["ESM2"]]=Xt[:,sup["ESM2"]]; pe=bio.predict_pos(model,esm)
    arrays={"base":base.astype(np.float64),"family_mask_probs":fam.astype(np.float64),"zero_probs":zero.astype(np.float64),"rich_only_probs":pr.astype(np.float64),"esm_only_probs":pe.astype(np.float64),"selected":selected.astype(np.int64),"family_selected_counts":np.asarray([len(groups[g]) for g in C.GROUP_NAMES],np.int64)}
    _save_npz(npz,**arrays)
    meta={"status":"PASS","seed":seed,"freeze_sha":freeze_sha,"model_seed":model_seed,"mix_seed":mix_seed,"training_permutation_sha256":perm_sha,"protected_runtime_context_gate":context_gate,"max_abs_probability_delta":float(delta.max()),"mean_abs_probability_delta":float(delta.mean()),"fidelity_tolerance":PROTECTED_FIDELITY_TOL,"npz_sha256":C.sha256_file(npz)}
    meta["pass1_payload_sha256"]=C.canonical_hash(meta); C.atomic_json(js,meta)
    del model,Xt; gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass
    return arrays,meta


def protected_runtime_context_gate(model, Xt, selected):
    """Label-agnostic deployment-runtime numerical gate before protected XAI output."""
    pos=np.asarray([0,17,53,89,127,169],int)
    base=np.asarray(C.predict_intact(model,np.asarray(Xt,np.float32)),float)
    return C.query_context_invariance_gate(model,np.asarray(Xt,np.float32),base,np.asarray(selected,int),pos)


def build_ensemble_attributions(pred,pass1):
    official=pred.ensemble_probability.to_numpy(float); t=C.EXPECTED_THRESHOLD; tlog=float(C.logit([t])[0]); direction=np.where(C.logit(official)-tlog>=0,1.,-1.)
    seed_base=np.stack([pass1[s][0]["base"] for s in C.SEEDS]); recon=seed_base.mean(0); delta=np.abs(recon-official)
    if float(delta.max())>PROTECTED_FIDELITY_TOL: raise C.XAIError(f"Protected ensemble reproduction drift: {delta.max():.6g}")
    hard=(recon>=t).astype(np.int8); stored=pred.predicted_positive.to_numpy(np.int8)
    if not np.array_equal(hard,stored): raise C.XAIError("Protected official ensemble hard decisions not exactly reproduced")
    fammean=np.stack([pass1[s][0]["family_mask_probs"] for s in C.SEEDS]).mean(0); base_l=C.logit(recon); rec=[]; seedrec=[]
    for j in range(170):
        rid=str(pred.iloc[j].record_id) if "record_id" in pred.columns else str(j); lab=int(pred.iloc[j].label)
        for gi,gn in enumerate(C.GROUP_NAMES):
            dl=float(base_l[j]-float(C.logit([fammean[j,gi]])[0])); rec.append({"protected_row":j,"row_id":rid,"label":lab,"official_ensemble_probability":float(recon[j]),"official_prediction":int(hard[j]),"threshold":t,"threshold_hex":C.EXPECTED_THRESHOLD_HEX,"group":gn,"ensemble_center_mask_probability":float(fammean[j,gi]),"ensemble_delta_positive_logit":dl,"ensemble_decision_directed_contribution":float(direction[j]*dl),"abs_ensemble_decision_directed_contribution":float(abs(dl))})
        for seed in C.SEEDS:
            arr=pass1[seed][0]; bl=float(C.logit([arr["base"][j]])[0])
            for gi,gn in enumerate(C.GROUP_NAMES):
                dl=float(bl-float(C.logit([arr["family_mask_probs"][j,gi]])[0])); seedrec.append({"seed":seed,"protected_row":j,"row_id":rid,"label":lab,"group":gn,"seed_probability":float(arr["base"][j]),"group_selected_features":int(arr["family_selected_counts"][gi]),"seed_center_mask_probability":float(arr["family_mask_probs"][j,gi]),"decision_directed_contribution_relative_to_official_ensemble_direction":float(direction[j]*dl),"abs_decision_directed_contribution":float(abs(dl))})
    p0=np.stack([pass1[s][0]["zero_probs"] for s in C.SEEDS]).mean(0); pr=np.stack([pass1[s][0]["rich_only_probs"] for s in C.SEEDS]).mean(0); pe=np.stack([pass1[s][0]["esm_only_probs"] for s in C.SEEDS]).mean(0)
    l0=C.logit(p0); lr=C.logit(pr); le=C.logit(pe); lf=C.logit(recon); phi_r=.5*((lr-l0)+(lf-le)); phi_e=.5*((le-l0)+(lf-lr)); eff=phi_r+phi_e-(lf-l0); superrec=[]
    for j in range(170):
        rid=str(pred.iloc[j].record_id) if "record_id" in pred.columns else str(j); lab=int(pred.iloc[j].label)
        for gn,phi,occl in [("RichRep",phi_r,lf-le),("ESM2",phi_e,lf-lr)]: superrec.append({"protected_row":j,"row_id":rid,"label":lab,"supergroup":gn,"official_ensemble_probability":float(recon[j]),"exact_two_player_shapley_positive_logit":float(phi[j]),"exact_two_player_shapley_decision_directed":float(direction[j]*phi[j]),"abs_exact_two_player_shapley":float(abs(phi[j])),"direct_occlusion_decision_directed":float(direction[j]*occl[j]),"efficiency_residual":float(eff[j])})
    if float(np.max(np.abs(eff)))>1e-8: raise C.XAIError("Protected exact two-player Shapley efficiency failure")
    return pd.DataFrame(rec),pd.DataFrame(seedrec),pd.DataFrame(superrec),recon,direction,float(delta.max())


def protected_orders(A):
    piv=A.pivot(index="protected_row",columns="group",values="ensemble_decision_directed_contribution").loc[:,C.GROUP_NAMES]; orders={}
    for j in range(170):
        v=piv.loc[j].to_numpy(float); d={"MoDSF":np.argsort(-v,kind="mergesort"),"LRF":np.argsort(np.abs(v),kind="mergesort"),"MOF":np.argsort(v,kind="mergesort")}
        for q in range(C.RANDOM_REPS): d[f"Random_{q+1}"]=np.random.default_rng(C.stable_int("xai-protected-random",j,q)).permutation(12)
        orders[j]=d
    return orders


def pass2_seed(root,bio,bundle,ck,d,seed,Xp,orders,freeze_sha):
    npz,js=_paths(root,seed,"pass2")
    strategies=["MoDSF","LRF","MOF"]+[f"Random_{q+1}" for q in range(C.RANDOM_REPS)]
    meta_rows=[(s,k) for s in strategies for k in range(1,13)]; mh=C.canonical_hash(meta_rows)
    if npz.is_file() and js.is_file():
        o=C.read_json(js); C.verify_self_hash(o,"pass2_payload_sha256")
        if o.get("status")!="PASS" or o.get("freeze_sha")!=freeze_sha or o.get("state_metadata_sha256")!=mh or C.sha256_file(npz)!=o.get("npz_sha256"): raise C.XAIError(f"Protected pass2 checkpoint drift seed={seed}")
        with np.load(npz,allow_pickle=False) as z: return np.asarray(z["state_probs"],float),meta_rows,o
    if npz.exists() or js.exists(): raise C.XAIError(f"Partial protected pass2 checkpoint seed={seed}")
    model,Xt,selected,model_seed,mix_seed,perm_sha=build_seed_model(root,bio,bundle,ck,d,seed,Xp); groups=C.local_group_columns(selected); probs=[]
    # Each state preserves the complete 170-row protected query context. All rows are
    # perturbed according to their own frozen order for the same strategy/step.
    for strategy,k in meta_rows:
        X=Xt.copy()
        for j in range(170):
            for gi in orders[j][strategy][:k]:
                cols=groups[C.GROUP_NAMES[int(gi)]]
                if len(cols): X[j,cols]=0.0
        pp=bio.predict_pos(model,X)
        if pp.shape!=(170,): raise C.XAIError("Protected full-context faithfulness probability shape drift")
        probs.append(pp.astype(np.float64))
    probs=np.stack(probs,axis=0)
    _save_npz(npz,state_probs=probs)
    o={"status":"PASS","seed":seed,"freeze_sha":freeze_sha,"state_metadata_sha256":mh,
       "contexts":len(meta_rows),"rows_per_context":170,
       "full_170_row_invocation_preserved":True,
       "simultaneous_row_specific_perturbation_execution":True,
       "runtime_query_equivalence_gate_required":True,
       "model_seed":model_seed,"mix_seed":mix_seed,
       "training_permutation_sha256":perm_sha,"npz_sha256":C.sha256_file(npz)}
    o["pass2_payload_sha256"]=C.canonical_hash(o); C.atomic_json(js,o)
    del model,Xt; gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass
    return probs,meta_rows,o


def build_faith(pred,recon,direction,orders,pass2):
    tlog=float(C.logit([C.EXPECTED_THRESHOLD])[0]); base_directed=np.abs(C.logit(recon)-tlog); meta=pass2[C.SEEDS[0]][1]
    for s in C.SEEDS[1:]:
        if pass2[s][1]!=meta: raise C.XAIError("Protected faithfulness metadata drift across seeds")
    ensemble=np.stack([pass2[s][0] for s in C.SEEDS],axis=0).mean(0)  # context x row
    rec=[]; strategies=["MoDSF","LRF","MOF"]+[f"Random_{q+1}" for q in range(C.RANDOM_REPS)]
    for j in range(170):
        rid=str(pred.iloc[j].record_id) if "record_id" in pred.columns else str(j)
        for strategy in strategies: rec.append({"protected_row":j,"row_id":rid,"label":int(pred.iloc[j].label),"strategy":strategy,"step":0,"fraction_masked":0.,"masked_groups":"","ensemble_probability":float(recon[j]),"remaining_directed_margin":float(base_directed[j]),"decision_logit_drop":0.})
    for ci,(strategy,k) in enumerate(meta):
        for j in range(170):
            p=float(ensemble[ci,j]); rem=float(direction[j]*(float(C.logit([p])[0])-tlog)); masked="|".join(C.GROUP_NAMES[int(i)] for i in orders[j][strategy][:k]); rid=str(pred.iloc[j].record_id) if "record_id" in pred.columns else str(j)
            rec.append({"protected_row":j,"row_id":rid,"label":int(pred.iloc[j].label),"strategy":strategy,"step":k,"fraction_masked":k/12,"masked_groups":masked,"ensemble_probability":p,"remaining_directed_margin":rem,"decision_logit_drop":float(base_directed[j]-rem)})
    return pd.DataFrame(rec)


def self_test():
    v=np.array([4.,-8.,.1]); assert np.argsort(np.abs(v))[0]==2
    print("ATTEMPT5 XAI v1.1.6.1 PROTECTED CONFIRMATORY SELF-TEST: PASS")
    print("Protected faithfulness context: full 170-row context per strategy/step")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve(); protocol=C.load_protocol(root); freeze=_freeze(root); closure=C.load_closure(root)
    # Enforce current deployment runtime (8.4.0) and explicitly reject historical overlay.
    bio,bundle,env,ck=C.load_bio_current(root)
    import attempt5_deployment_challenge_common_v1 as d
    import attempt5_final_protected_common_v1 as fc
    fc.deployment_contract(root)
    pred=pd.read_csv(C.require(root/C.PROTECTED_PRED_REL,"frozen protected predictions")); Xp=np.asarray(np.load(C.require(root/C.PROTECTED_FUSION_REL,"protected Fusion2121"),mmap_mode="r"),float)
    if Xp.shape!=(170,2121) or len(pred)!=170 or int(pred.label.sum())!=85: raise C.XAIError("Protected XAI input universe drift")
    req={"label","ensemble_probability","predicted_positive",*[f"prob_seed_{s}" for s in C.SEEDS]}
    if req-set(pred.columns): raise C.XAIError(f"Protected prediction schema missing {sorted(req-set(pred.columns))}")
    wanted=closure.get("official_protected_result",{}).get("prediction_csv_sha256")
    if wanted and C.sha256_file(root/C.PROTECTED_PRED_REL)!=wanted: raise C.XAIError("Protected prediction CSV drift vs permanent closure")
    freeze_sha=freeze["lock_payload_sha256"]; pass1={}
    for seed in C.SEEDS:
        arr,meta=pass1_seed(root,bio,bundle,ck,d,seed,Xp,pred,freeze_sha); pass1[seed]=(arr,meta); print(f"PASS1 seed={seed} max|Δp|={meta['max_abs_probability_delta']:.6g}")
    A,SA,U,recon,direction,maxens=build_ensemble_attributions(pred,pass1); orders=protected_orders(A); pass2={}
    for seed in C.SEEDS:
        probs,meta,o=pass2_seed(root,bio,bundle,ck,d,seed,Xp,orders,freeze_sha); pass2[seed]=(probs,meta,o); print(f"PASS2 seed={seed} full contexts={len(meta)}")
    F=build_faith(pred,recon,direction,orders,pass2)
    C.atomic_csv(root/C.PROTECTED_ATTR_REL,A); C.atomic_csv(root/C.PROTECTED_SEED_ATTR_REL,SA); C.atomic_csv(root/C.PROTECTED_SUPER_REL,U); C.atomic_csv(root/C.PROTECTED_FAITH_REL,F)
    arts={str(p.relative_to(root)):C.sha256_file(p) for p in [root/C.PROTECTED_ATTR_REL,root/C.PROTECTED_SEED_ATTR_REL,root/C.PROTECTED_SUPER_REL,root/C.PROTECTED_FAITH_REL]}
    context_by_seed={str(seed):{
        "status":pass1[seed][1]["protected_runtime_context_gate"]["status"],
        "tolerance":float(pass1[seed][1]["protected_runtime_context_gate"]["tolerance"]),
        "max_abs_delta":float(pass1[seed][1]["protected_runtime_context_gate"]["max_abs_delta"]),
    } for seed in C.SEEDS}
    if any(v["status"]!="PASS" or v["max_abs_delta"]>C.QUERY_CONTEXT_TOL for v in context_by_seed.values()):
        raise C.XAIError("Protected deployment-runtime query-equivalence gate is not PASS for all five seed models")
    aud={"stage":C.P.STAGE,"version":C.VERSION,"status":"PASS",
         "role":"PROTECTED_CONFIRMATORY_XAI_ONLY_AFTER_PRIMARY_FREEZE",
         "protocol_lock_payload_sha256":protocol["lock_payload_sha256"],
         "amendment_payload_sha256":protocol["technical_amendment_v1_1_6_1"]["amendment_payload_sha256"],
         "primary_freeze_payload_sha256":freeze_sha,
         "rows":170,"positives":85,"negatives":85,"seed_models":5,
         "official_ensemble_reconstruction_max_abs_delta":maxens,
         "official_ensemble_hard_decisions_exact":True,
         "protected_faithfulness_full_170_row_invocation":True,
         "protected_faithfulness_simultaneous_row_specific_perturbations":True,
         "protected_runtime_query_equivalence_gates_by_seed":context_by_seed,
         "protected_runtime_query_equivalence_max_abs_delta":float(max(v["max_abs_delta"] for v in context_by_seed.values())),
         "protected_labels_used_to_select_xai_method":False,
         "protected_xai_used_for_model_change":False,
         "predictive_tuning_performed":False,"artifacts":arts}
    aud["protected_audit_payload_sha256"]=C.canonical_hash(aud); C.atomic_json(root/C.PROTECTED_AUDIT_V116_REL,aud)
    print("="*120); print("ATTEMPT5 XAI v1.1.6.1 PROTECTED CONFIRMATORY XAI: PASS"); print("Rows / class balance: 170 / 85+85"); print(f"Official ensemble reproduction max|Δp|: {maxens:.6g}"); print("Official hard decisions reproduced: 170/170"); print("Protected 170-row invocation preserved: TRUE"); print("Protected runtime context gates: 5/5 PASS"); print("Role: CONFIRMATORY ONLY"); print("XAI method selection/model change: NONE/NONE"); print("Next: python code/204_attempt5_xai_final_q1_v1_1_6_1.py")
    return 0

if __name__=="__main__": raise SystemExit(main())
