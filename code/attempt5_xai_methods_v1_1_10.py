#!/usr/bin/env python3
from __future__ import annotations

"""Frozen v1.1 scientific XAI estimands executed in the v1.1.10 fixed context.

All prediction calls keep the fold-specific primary-XAI cohort at a fixed size
and sorted row order.  Vectorized perturbations are synchronous across the
relevant cohort rows, matching the execution family validated by the v1.1.7.1
bridge.  No protected data are referenced here.
"""

from types import SimpleNamespace
import numpy as np
import pandas as pd

import attempt5_xai_common_v1_1_10 as C


def _row_meta(bundle, row: int) -> tuple[str, int]:
    r = bundle.manifest.iloc[int(row)]
    return str(r.row_id), int(bundle.y[int(row)])


def _validate_context(view, rows, base):
    rows = np.asarray(rows, int); base = np.asarray(base, float)
    if view.val.ndim != 2 or view.val.shape[1] != 700:
        raise C.XAIError(f"Fixed XAI context must be n x 700, got {view.val.shape}")
    if len(rows) != len(view.val) or len(base) != len(rows):
        raise C.XAIError("Fixed-context row/view/baseline alignment drift")
    if len(set(map(int, rows))) != len(rows):
        raise C.XAIError("Duplicate row indices in fixed XAI context")
    return rows, base


def centered_attribution_group(bundle, model, view, base, threshold, threshold_hex, rows, seed, fold, group_name):
    rows, base = _validate_context(view, rows, base)
    if group_name not in C.GROUP_NAMES:
        raise C.XAIError(f"Unknown feature family: {group_name}")
    groups = C.local_group_columns(view.selected); cols = groups[group_name]
    base_l = C.logit(base); tlog = float(C.logit([threshold])[0])
    margin = base_l - tlog; direction = np.where(margin >= 0, 1.0, -1.0)
    pred = (base >= threshold).astype(np.int8)
    xm = np.array(view.val, copy=True)
    if len(cols): xm[:, cols] = 0.0
    pm = C.predict_intact(model, np.asarray(xm, np.float32))
    dl = base_l - C.logit(pm); directed = direction * dl
    gdef = next(g for g in C.GROUPS if g["name"] == group_name)
    rec=[]
    for j,r in enumerate(rows):
        row_id,label=_row_meta(bundle,int(r))
        rec.append({
            "seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"row_id":row_id,"label":label,
            "threshold_full_precision":float(threshold),"threshold_hex":str(threshold_hex),
            "baseline_probability":float(base[j]),"baseline_logit":float(base_l[j]),
            "baseline_decision_margin":float(margin[j]),"baseline_prediction":int(pred[j]),
            "error":int(pred[j]!=label),"group":group_name,"supergroup":gdef["supergroup"],
            "available_dimensions":int(gdef["available_dim"]),"group_selected_features":int(len(cols)),
            "center_mask_probability":float(pm[j]),"delta_positive_logit":float(dl[j]),
            "decision_directed_contribution":float(directed[j]),
            "abs_decision_directed_contribution":float(abs(directed[j])),
            "value_function_context":"fixed_primary_cohort_synchronous_family_intervention",
        })
    return pd.DataFrame(rec)


def exact_supergroups(bundle, model, view, base, threshold, threshold_hex, rows, seed, fold):
    rows, base = _validate_context(view, rows, base)
    sup=C.local_supergroup_columns(view.selected); full_l=C.logit(base); tlog=float(C.logit([threshold])[0])
    direction=np.where(full_l-tlog>=0,1.0,-1.0)
    zero=np.zeros_like(view.val,dtype=np.float32)
    p0=C.predict_intact(model,zero); l0=C.logit(p0)
    rich=np.zeros_like(view.val,dtype=np.float32); rich[:,sup["RichRep"]]=view.val[:,sup["RichRep"]]
    pr=C.predict_intact(model,rich); lr=C.logit(pr)
    esm=np.zeros_like(view.val,dtype=np.float32); esm[:,sup["ESM2"]]=view.val[:,sup["ESM2"]]
    pe=C.predict_intact(model,esm); le=C.logit(pe)
    phi_r=.5*((lr-l0)+(full_l-le)); phi_e=.5*((le-l0)+(full_l-lr)); eff=phi_r+phi_e-(full_l-l0)
    if float(np.max(np.abs(eff),initial=0.0))>2e-8:
        raise C.XAIError(f"Exact two-player Shapley efficiency drift: {np.max(np.abs(eff))}")
    rec=[]
    for j,r in enumerate(rows):
        row_id,label=_row_meta(bundle,int(r))
        for gn,phi,occl,sel in [("RichRep",phi_r,full_l-le,len(sup["RichRep"])),("ESM2",phi_e,full_l-lr,len(sup["ESM2"]))]:
            rec.append({
                "seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"row_id":row_id,"label":label,
                "threshold_full_precision":float(threshold),"threshold_hex":str(threshold_hex),
                "baseline_probability":float(base[j]),"supergroup":gn,"selected_features":int(sel),
                "exact_two_player_shapley_positive_logit":float(phi[j]),
                "exact_two_player_shapley_decision_directed":float(direction[j]*phi[j]),
                "abs_exact_two_player_shapley":float(abs(phi[j])),
                "direct_occlusion_positive_logit":float(occl[j]),
                "direct_occlusion_decision_directed":float(direction[j]*occl[j]),
                "empty_baseline_probability":float(p0[j]),"rich_only_probability":float(pr[j]),
                "esm_only_probability":float(pe[j]),"efficiency_residual":float(eff[j]),
                "value_function_context":"fixed_primary_cohort_synchronous_supergroup_intervention",
            })
    return pd.DataFrame(rec)


def _shared_context_orders(attrib: pd.DataFrame, rows: np.ndarray, seed: int, fold: int) -> dict[str, np.ndarray]:
    """Return one deterministic family order shared by every row in the fixed query context.

    TabPFN predictions are context-sensitive.  Therefore cumulative faithfulness
    must not give different companion rows different feature coalitions in the
    same prediction call.  The primary contextual value function uses one
    shared coalition per step across the fixed cohort.  MoDSF is ranked by the
    mean decision-directed contribution, LRF by mean absolute contribution,
    MOF by mean signed contribution, and the four random controls are fixed per
    seed/fold.
    """
    rows=np.asarray(rows,int)
    piv=attrib.pivot(index="row_index",columns="group",values="decision_directed_contribution").loc[list(map(int,rows)),C.GROUP_NAMES]
    signed=piv.to_numpy(float).mean(axis=0)
    absmean=np.abs(piv.to_numpy(float)).mean(axis=0)
    out={
        "MoDSF":np.argsort(-signed,kind="mergesort"),
        "LRF":np.argsort(absmean,kind="mergesort"),
        "MOF":np.argsort(signed,kind="mergesort"),
    }
    for q in range(C.RANDOM_REPS):
        out[f"Random_{q+1}"]=np.random.default_rng(C.stable_int("xai-random-shared-context",seed,fold,q)).permutation(len(C.GROUP_NAMES))
    return out


def faithfulness_strategy(model, view, base, threshold, rows, attrib, seed, fold, strategy):
    rows,base=_validate_context(view,rows,base)
    allowed=["MoDSF","LRF","MOF"]+[f"Random_{q+1}" for q in range(C.RANDOM_REPS)]
    if strategy not in allowed: raise C.XAIError(f"Unknown faithfulness strategy: {strategy}")
    groups=C.local_group_columns(view.selected);base_l=C.logit(base);tlog=float(C.logit([threshold])[0]);direction=np.where(base_l-tlog>=0,1.,-1.);base_directed=np.abs(base_l-tlog)
    order=_shared_context_orders(attrib,rows,seed,fold)[strategy]
    rec=[]
    for j,r in enumerate(rows):
        rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"strategy":strategy,"step":0,"fraction_masked":0.,"masked_groups":"","probability":float(base[j]),"remaining_directed_margin":float(base_directed[j]),"decision_logit_drop":0.,"value_function_context":"fixed_primary_cohort_shared_coalition_cumulative_intervention"})
    cur=np.array(view.val,copy=True)
    for step in range(1,len(C.GROUP_NAMES)+1):
        gi=int(order[step-1]);gn=C.GROUP_NAMES[gi];cols=groups[gn]
        if len(cols):cur[:,cols]=0.0
        pp=C.predict_intact(model,np.asarray(cur,np.float32));lp=C.logit(pp);rem=direction*(lp-tlog)
        names="|".join(C.GROUP_NAMES[int(i)] for i in order[:step])
        for j,r in enumerate(rows):
            rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"strategy":strategy,"step":int(step),"fraction_masked":step/len(C.GROUP_NAMES),"masked_groups":names,"probability":float(pp[j]),"remaining_directed_margin":float(rem[j]),"decision_logit_drop":float(base_directed[j]-rem[j]),"value_function_context":"fixed_primary_cohort_shared_coalition_cumulative_intervention"})
    return pd.DataFrame(rec)


def donor_rows_for_query(ntrain:int,seed:int,row:int)->np.ndarray:
    if ntrain<C.DONOR_REPS:raise C.XAIError("Training fold smaller than donor count")
    return np.random.default_rng(C.stable_int("xai-donors",seed,row)).choice(ntrain,size=C.DONOR_REPS,replace=False)


def _donor_map(view,rows,donor_set,seed):
    return {int(r):donor_rows_for_query(len(view.train),seed,int(r)) for r in np.asarray(rows,int) if int(r) in donor_set}


def donor_single_rep(model,view,base,threshold,rows,donor_set,seed,fold,tr,donor_rep:int):
    rows,base=_validate_context(view,rows,base);tr=np.asarray(tr,int)
    if donor_rep<1 or donor_rep>C.DONOR_REPS:raise C.XAIError("Invalid donor rep")
    groups=C.local_group_columns(view.selected);base_l=C.logit(base);tlog=float(C.logit([threshold])[0]);direction=np.where(base_l-tlog>=0,1.,-1.)
    targets=[(j,int(r)) for j,r in enumerate(rows) if int(r) in donor_set]
    if not targets:return pd.DataFrame()
    dmap=_donor_map(view,rows,donor_set,seed);di=donor_rep-1;rec=[]
    for gn in C.GROUP_NAMES:
        cols=groups[gn];X=np.array(view.val,copy=True)
        for j,r in targets:
            dpos=int(dmap[r][di]);
            if len(cols):X[j,cols]=view.train[dpos,cols]
        pp=C.predict_intact(model,np.asarray(X,np.float32));lp=C.logit(pp)
        for j,r in targets:
            dpos=int(dmap[r][di]);dl=float(base_l[j]-lp[j])
            rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"group":gn,"donor_rep":int(donor_rep),"donor_row_index":int(tr[dpos]),"baseline_probability":float(base[j]),"donor_probability":float(pp[j]),"donor_delta_positive_logit":dl,"donor_decision_directed_contribution":float(direction[j]*dl),"value_function_context":"fixed_primary_cohort_targeted_training_donor_replacement"})
    return pd.DataFrame(rec)


def donor_faithfulness_rep_strategy(model,view,base,threshold,rows,donor_set,attrib,seed,fold,tr,donor_rep:int,strategy:str):
    rows,base=_validate_context(view,rows,base);tr=np.asarray(tr,int)
    if strategy not in {"MoDSF","LRF","Random"}:raise C.XAIError("Invalid donor faithfulness strategy")
    if donor_rep<1 or donor_rep>C.DONOR_REPS:raise C.XAIError("Invalid donor rep")
    groups=C.local_group_columns(view.selected);base_l=C.logit(base);tlog=float(C.logit([threshold])[0]);direction=np.where(base_l-tlog>=0,1.,-1.);base_directed=np.abs(base_l-tlog)
    targets=[(j,int(r)) for j,r in enumerate(rows) if int(r) in donor_set]
    if not targets:return pd.DataFrame()
    shared=_shared_context_orders(attrib,rows,seed,fold)
    if strategy=="Random":
        order=np.random.default_rng(C.stable_int("xai-donor-random-shared-context",seed,fold,donor_rep)).permutation(len(C.GROUP_NAMES))
    else:
        order=shared[strategy]
    dmap=_donor_map(view,rows,donor_set,seed);di=donor_rep-1;rec=[]
    for j,r in targets:
        dpos=int(dmap[r][di]);rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"donor_rep":int(donor_rep),"donor_row_index":int(tr[dpos]),"strategy":strategy,"step":0,"fraction_masked":0.,"replaced_groups":"","probability":float(base[j]),"remaining_directed_margin":float(base_directed[j]),"decision_logit_drop":0.,"value_function_context":"fixed_primary_cohort_shared_coalition_training_donor_cumulative_replacement"})
    cur={r:view.val[j].copy() for j,r in targets}
    for step in range(1,len(C.GROUP_NAMES)+1):
        gi=int(order[step-1]);gn=C.GROUP_NAMES[gi];cols=groups[gn]
        X=np.array(view.val,copy=True);meta=[]
        for j,r in targets:
            dpos=int(dmap[r][di])
            if len(cols):cur[r][cols]=view.train[dpos,cols]
            X[j]=cur[r];meta.append((j,r,dpos))
        pp=C.predict_intact(model,np.asarray(X,np.float32));lp=C.logit(pp);names="|".join(C.GROUP_NAMES[int(i)] for i in order[:step])
        for j,r,dpos in meta:
            rem=float(direction[j]*(lp[j]-tlog))
            rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"donor_rep":int(donor_rep),"donor_row_index":int(tr[dpos]),"strategy":strategy,"step":int(step),"fraction_masked":step/len(C.GROUP_NAMES),"replaced_groups":names,"probability":float(pp[j]),"remaining_directed_margin":rem,"decision_logit_drop":float(base_directed[j]-rem),"value_function_context":"fixed_primary_cohort_shared_coalition_training_donor_cumulative_replacement"})
    return pd.DataFrame(rec)


def _permutation_for_path(seed:int,fold:int,path_index:int)->np.ndarray:
    """Antithetic shared-coalition path for a fold-specific contextual game."""
    if path_index<1 or path_index>C.SHAPLEY_PATHS:raise C.XAIError("Shapley path index out of range")
    pair=(path_index-1)//2;rng=np.random.default_rng(C.stable_int("xai-shapley-shared-context",seed,fold));p=None
    for _ in range(pair+1):p=rng.permutation(len(C.GROUP_NAMES))
    assert p is not None
    return p if path_index%2==1 else p[::-1].copy()


def shapley_empty_baseline(model,view,rows,shap_set,seed,fold):
    rows=np.asarray(rows,int);chosen=[(j,int(r)) for j,r in enumerate(rows) if int(r) in shap_set]
    zero=np.zeros_like(view.val,dtype=np.float32);p0=C.predict_intact(model,zero);rec=[]
    for j,r in chosen:
        rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"empty_baseline_probability":float(p0[j]),"empty_baseline_logit":float(C.logit([p0[j]])[0]),"value_function_context":"fixed_primary_cohort_all_rows_zero_shared_coalition"})
    return pd.DataFrame(rec)


def permutation_shapley_path(model,view,base,threshold,rows,shap_set,seed,fold,path_index:int,empty_df:pd.DataFrame):
    """One antithetic path for the 12-player fixed-context contextual game.

    Every query row follows the SAME feature-family coalition at every step.
    This is essential for TabPFN: it defines, for each focal row r, a scalar
    contextual value function v_r(S) in which the fixed cohort, row order, and
    coalition S are shared across all query rows.  Therefore each recorded
    marginal increment is a valid permutation-Shapley increment for that
    declared contextual game rather than a mixture of row-specific companion
    perturbations.
    """
    rows,base=_validate_context(view,rows,base);groups=C.local_group_columns(view.selected)
    chosen=[(j,int(r)) for j,r in enumerate(rows) if int(r) in shap_set]
    if not chosen:return pd.DataFrame()
    em=empty_df.set_index("row_index")
    if set(r for _,r in chosen)!=set(map(int,em.index)):raise C.XAIError("Shapley empty-baseline row mismatch")
    perm=_permutation_for_path(seed,fold,path_index)
    cur=np.zeros_like(view.val,dtype=np.float32);prev={r:float(em.loc[r,"empty_baseline_logit"]) for _,r in chosen};rec=[]
    for step in range(1,len(C.GROUP_NAMES)+1):
        gi=int(perm[step-1]);gn=C.GROUP_NAMES[gi];cols=groups[gn]
        if len(cols):cur[:,cols]=view.val[:,cols]
        pp=C.predict_intact(model,np.asarray(cur,np.float32));lp=C.logit(pp)
        for j,r in chosen:
            inc=float(lp[j]-prev[r]);prev[r]=float(lp[j])
            rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"path_index":int(path_index),"step":int(step),"group":gn,"increment_positive_logit":inc,"state_probability":float(pp[j]),"value_function_context":"fixed_primary_cohort_shared_coalition_permutation_path"})
    final_delta=float(np.max(np.abs(pp-base),initial=0.0))
    if final_delta!=0.0:
        raise C.XAIError(f"Shapley final full-coalition repeat drift seed={seed} fold={fold} path={path_index}: {final_delta}")
    return pd.DataFrame(rec)


def aggregate_permutation_shapley(bundle,path_df,empty_df,base,threshold,rows,shap_set,seed,fold):
    rows=np.asarray(rows,int);base=np.asarray(base,float);chosen=[(j,int(r)) for j,r in enumerate(rows) if int(r) in shap_set]
    expected=len(chosen)*C.SHAPLEY_PATHS*len(C.GROUP_NAMES)
    if len(path_df)!=expected:raise C.XAIError(f"Shapley path cardinality drift {len(path_df)} != {expected}")
    if path_df.duplicated(["row_index","path_index","group"]).any():raise C.XAIError("Duplicate Shapley path contribution key")
    em=empty_df.set_index("row_index");rec=[];tlog=float(C.logit([threshold])[0])
    for j,r in chosen:
        z=path_df[path_df.row_index==r];piv=z.pivot(index="path_index",columns="group",values="increment_positive_logit").loc[list(range(1,C.SHAPLEY_PATHS+1)),C.GROUP_NAMES]
        contrib=piv.to_numpy(float);mean16=contrib.mean(0);mean8=contrib[:C.SHAPLEY_HALF_PATHS].mean(0)
        l0=float(em.loc[r,"empty_baseline_logit"]);full_l=float(C.logit([base[j]])[0]);direction=1.0 if full_l-tlog>=0 else -1.0
        path_resid=contrib.sum(1)-(full_l-l0);mx=float(np.max(np.abs(path_resid),initial=0.0))
        if mx>2e-5:raise C.XAIError(f"Permutation-Shapley path efficiency drift seed={seed} fold={fold} row={r}: {mx}")
        row_id,label=_row_meta(bundle,r)
        for gi,gn in enumerate(C.GROUP_NAMES):
            rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"row_id":row_id,"label":label,"group":gn,"baseline_probability":float(base[j]),"zero_baseline_probability":float(em.loc[r,"empty_baseline_probability"]),"paths_half":int(C.SHAPLEY_HALF_PATHS),"paths_full":int(C.SHAPLEY_PATHS),"shapley8_positive_logit":float(mean8[gi]),"shapley16_positive_logit":float(mean16[gi]),"shapley8_decision_directed":float(direction*mean8[gi]),"shapley16_decision_directed":float(direction*mean16[gi]),"abs_shapley8":float(abs(mean8[gi])),"abs_shapley16":float(abs(mean16[gi])),"shapley_path_sd":float(contrib[:,gi].std(ddof=1)),"full_minus_empty_logit":float(full_l-l0),"efficiency_residual8":float(mean8.sum()-(full_l-l0)),"efficiency_residual16":float(mean16.sum()-(full_l-l0)),"path_efficiency_max_abs_residual":mx,"value_function_context":"fixed_primary_cohort_shared_coalition_permutation_paths"})
    return pd.DataFrame(rec)


def self_test():
    # Shared-context ordering and deterministic antithetic path construction.
    fake=[]
    for r in (10,11):
        for gi,gn in enumerate(C.GROUP_NAMES):
            fake.append({"row_index":r,"group":gn,"decision_directed_contribution":float(12-gi) if r==10 else float(11-gi)})
    o=_shared_context_orders(pd.DataFrame(fake),np.array([10,11]),101,1)
    assert int(o["MoDSF"][0])==0 and int(o["LRF"][0])==11
    for q in range(C.RANDOM_REPS):assert sorted(o[f"Random_{q+1}"].tolist())==list(range(12))
    p1=_permutation_for_path(101,1,1);p2=_permutation_for_path(101,1,2);assert np.array_equal(p1,p2[::-1])
    p3=_permutation_for_path(101,1,3);assert not np.array_equal(p1,p3)
    d1=donor_rows_for_query(100,101,7);d2=donor_rows_for_query(100,101,7);assert np.array_equal(d1,d2) and len(np.unique(d1))==C.DONOR_REPS
    assert C.SHAPLEY_PATHS==16 and C.SHAPLEY_HALF_PATHS==8
    print("ATTEMPT5 XAI v1.1.10 METHODS SELF-TEST: PASS")
    print("12-family / supergroup estimands     : frozen")
    print("Faithfulness controls                : MoDSF / 4 Random / LRF / MOF")
    print("Donor trajectories                   : deterministic")
    print("Permutation-Shapley                  : 16 antithetic shared-coalition fixed-context paths")
    print("Convergence                          : 8-vs-16 targeted secondary audit")
    print("Shapley resume granularity           : one 12-step shared-coalition path")


if __name__=="__main__":self_test()
