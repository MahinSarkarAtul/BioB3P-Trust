#!/usr/bin/env python3
from __future__ import annotations

"""BioB3P-Trust Attempt-5 XAI v1.1.9 primary cross-fitted execution.

This is the FIRST scientific-XAI runner after the pre-result v1.1.7.1 literature
and fixed-context lock.  It is deliberately fail-closed on scientific lineage,
but operationally restartable: every expensive completed sub-block is stored
atomically with an immutable hash-bound audit.  Ctrl+C/SIGTERM requests a safe
stop after the current atomic block; rerunning the same command verifies and
reuses completed blocks.  Sudden power loss can lose at most the currently
unfinished block.

Protected-confirmatory XAI is absent by construction.
"""

import argparse
import gc
import json
import signal
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import attempt5_xai_common_v1_1_9 as C
import attempt5_xai_methods_v1_1_9 as M

STOP_REQUESTED = False
PROCESS_START = time.time()


def _signal_handler(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(
        "\n[SAFE STOP REQUESTED] Finishing the current atomic XAI block, "
        "writing its verified checkpoint, then exiting. Rerun the SAME command to resume.",
        flush=True,
    )


def _free_cuda(*objs):
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _cohorts(root: Path):
    primary = pd.read_csv(C.require(root / C.PRIMARY_COHORT_REL, "primary XAI cohort"))
    donor = pd.read_csv(C.require(root / C.DONOR_COHORT_REL, "donor XAI cohort"))
    shap = pd.read_csv(C.require(root / C.SHAPLEY_COHORT_REL, "Shapley XAI cohort"))
    p = set(primary.row_index.astype(int)); d = set(donor.row_index.astype(int)); s = set(shap.row_index.astype(int))
    if len(p) != 682 or int(primary.label.astype(int).sum()) != 341:
        raise C.XAIError(f"Primary XAI cohort drift: n={len(p)} pos={int(primary.label.astype(int).sum())}")
    if len(d) != 136 or len(s) != 64 or not d.issubset(p) or not s.issubset(p):
        raise C.XAIError("Donor/Shapley cohort cardinality or nesting drift")
    return p, d, s


def _fold_rows(va: np.ndarray, primary_set: set[int]) -> np.ndarray:
    rows = np.asarray(sorted(set(map(int, va)) & primary_set), dtype=int)
    if len(rows) == 0:
        raise C.XAIError("Outer fold contains no frozen primary-XAI rows")
    return rows



CORE_SUBBLOCKS = (
    [("baseline", "fixed_context")]
    + [("family", g) for g in C.GROUP_NAMES]
    + [("supergroup", "exact_two_player")]
)
EXPENSIVE_AUDIT_SUBBLOCKS = (
    [("faithfulness", s) for s in ["MoDSF", "LRF", "MOF"] + [f"Random_{i}" for i in range(1, C.RANDOM_REPS + 1)]]
    + [("donor_single", f"rep_{i}") for i in range(1, C.DONOR_REPS + 1)]
    + [("donor_faith", f"rep_{i}_{s}") for i in range(1, C.DONOR_REPS + 1) for s in ["MoDSF", "Random", "LRF"]]
    + [("shapley_empty", "all_zero")]
    + [("shapley_path", f"path_{i:02d}") for i in range(1, C.SHAPLEY_PATHS + 1)]
)


def _expected_subblock_keys(seed: int, fold: int):
    return CORE_SUBBLOCKS + (EXPENSIVE_AUDIT_SUBBLOCKS if C.is_expensive_audit_fold(seed, fold) else [])


CORE_SUBBLOCKS_PER_FOLD = len(CORE_SUBBLOCKS)
AUDIT_SUBBLOCKS_PER_FOLD = len(CORE_SUBBLOCKS) + len(EXPENSIVE_AUDIT_SUBBLOCKS)
TOTAL_PLANNED_SUBBLOCKS = 20 * CORE_SUBBLOCKS_PER_FOLD + 5 * AUDIT_SUBBLOCKS_PER_FOLD


def _write_status(root: Path, seed: int, fold: int, *, current: str, completed: int, total: int,
                  reused: int, new: int, execution_model: str | None = None):
    p = C.fold_paths(root, seed, fold)["status"]
    C.atomic_replace_json(p, {
        "stage": C.RUN_STAGE,
        "version": C.VERSION,
        "seed": int(seed),
        "outer_fold": int(fold),
        "evidence_tier": "FIVE_SEED_EXPENSIVE_AUDIT" if C.is_expensive_audit_fold(seed, fold) else "CORE_25_FOLD",
        "current_block": current,
        "completed_subblocks": int(completed),
        "total_subblocks": int(total),
        "reused_subblocks_this_process": int(reused),
        "new_subblocks_this_process": int(new),
        "execution_model": execution_model,
        "safe_stop_requested": bool(STOP_REQUESTED),
        "elapsed_minutes_this_process": float((time.time() - PROCESS_START) / 60.0),
    })


def _status(root: Path) -> int:
    print("=" * 118)
    print("BioB3P-Trust XAI v1.1.9 EFFICIENT TIERED PRIMARY STATUS")
    print("Core XAI: all 25 folds | Expensive audit: outer fold 1 of each of 5 seeds")
    print("A sub-block counts only when BOTH data and hash-bound PASS audit exist.")
    print("=" * 118)
    done_folds = 0; total_done = 0; total_expected = 0
    for seed in C.SEEDS:
        for fold in range(1, 6):
            p = C.fold_paths(root, seed, fold)
            complete = p["audit"].exists()
            expected = _expected_subblock_keys(seed, fold)
            done = 0
            for block, key in expected:
                dp, ap = C.subblock_paths(root, seed, fold, block, key)
                if dp.exists() and ap.exists(): done += 1
            total_done += done; total_expected += len(expected); done_folds += int(complete)
            tier = "AUDIT" if C.is_expensive_audit_fold(seed, fold) else "CORE "
            extra = "PASS FOLD" if complete else "in progress"
            current = ""
            if p["status"].exists():
                try:
                    st = json.loads(p["status"].read_text()); current = f" | last={st.get('current_block','?')}"
                except Exception: current = " | status unreadable"
            print(f"seed={seed} fold={fold} | {tier} | subblocks={done:02d}/{len(expected):02d} | {extra}{current}")
    print("-" * 118)
    print(f"Completed folds: {done_folds}/25 | committed subblocks: {total_done}/{total_expected}")
    print(f"Planned subblocks: {TOTAL_PLANNED_SUBBLOCKS} (v1.1.8 exhaustive design would have been 1750)")
    if (root / C.PRIMARY_RUN_COMPLETE_REL).exists(): print("PRIMARY RUN COMPLETE LOCK: PRESENT")
    return 0


def _subblock(root: Path, protocol: dict, seed: int, fold: int, tr: np.ndarray, va: np.ndarray,
              rows: np.ndarray, block: str, key: str, expected_rows: int,
              compute: Callable[[], pd.DataFrame], metadata: dict, counters: dict, total_subblocks: int) -> pd.DataFrame:
    fp = C.subblock_fingerprint(root, protocol, seed, fold, tr, va, rows, block, key)
    dp, ap = C.subblock_paths(root, seed, fold, block, key)
    old = C.load_reusable_csv_subblock(root, dp, ap, fp, expected_rows=expected_rows)
    if old is not None:
        counters["reuse"] += 1; counters["done"] += 1
        print(f"      REUSE {block}:{key} | {counters['done']:02d}/{total_subblocks:02d}", flush=True)
        _write_status(root, seed, fold, current=f"REUSE {block}:{key}", completed=counters["done"], total=total_subblocks,
                      reused=counters["reuse"], new=counters["new"], execution_model=counters.get("execution_model"))
        return old
    t0 = time.time(); df = compute()
    if len(df) != int(expected_rows):
        raise C.XAIError(f"Sub-block cardinality drift {block}:{key}: {len(df)} != {expected_rows}")
    C.write_csv_subblock(root, dp, ap, df, fp, {
        **metadata, "evidence_tier": "FIVE_SEED_EXPENSIVE_AUDIT" if C.is_expensive_audit_fold(seed, fold) else "CORE_25_FOLD",
        "block": block, "block_key": key, "elapsed_seconds": float(time.time() - t0),
        "protected_benchmark_accessed": False, "predictive_model_changed": False,
    })
    counters["new"] += 1; counters["done"] += 1
    print(f"      NEW   {block}:{key} | {counters['done']:02d}/{total_subblocks:02d} | {(time.time()-t0)/60:.2f} min", flush=True)
    _write_status(root, seed, fold, current=f"PASS {block}:{key}", completed=counters["done"], total=total_subblocks,
                  reused=counters["reuse"], new=counters["new"], execution_model=counters.get("execution_model"))
    return df

def _qualify_acceleration(root: Path, bundle, ckpt: Path, train_x: np.ndarray, train_y: np.ndarray,
                          xctx: np.ndarray, selected: np.ndarray, hist_base: np.ndarray,
                          hist_effects: np.ndarray, threshold: float, model_seed: int):
    """Try faster execution modes in a predeclared order, each with the same strict bridge.

    `fit_with_cache` is fastest but memory-hungry; `fit_preprocessors` is the
    lower-memory acceleration fallback.  If neither is numerically eligible,
    the caller reconstructs the historical `low_memory` model.
    """
    hist_lock = C.load_historical_lock(root)
    attempts=[]
    groups = C.local_group_columns(selected)
    for fit_mode in ("fit_with_cache", "fit_preprocessors"):
        acc=None
        try:
            t0=time.time()
            acc=C.make_accelerated_tabpfn(ckpt,int(model_seed),hist_lock,fit_mode=fit_mode)
            acc.fit(np.asarray(train_x,np.float32),np.asarray(train_y,np.int8))
            p_acc=C.predict_intact(acc,xctx); p_repeat=C.predict_intact(acc,xctx)
            repeat_delta=float(np.max(np.abs(p_acc-p_repeat),initial=0.0))
            acc_effects=[]
            for gn in ("CTDD","ESM2"):
                X=np.array(xctx,copy=True); cols=groups[gn]
                if len(cols): X[:,cols]=0.0
                pm=C.predict_intact(acc,np.asarray(X,np.float32)); acc_effects.extend((C.logit(p_acc)-C.logit(pm)).tolist())
            metrics=C.acceleration_bridge_metrics(hist_base,p_acc,threshold,hist_effects,np.asarray(acc_effects,float),repeat_delta)
            rec={"fit_mode":fit_mode,**metrics,"fit_and_bridge_seconds":float(time.time()-t0)}; attempts.append(rec)
            if metrics["eligible"]:
                return acc,p_acc,{"status":"PASS_ACCELERATION_ELIGIBLE","eligible":True,"selected_fit_mode":fit_mode,
                                  "execution_model":f"tabpfn_v2_6_{fit_mode}_acceleration","attempts":attempts,**metrics}
            try: del acc
            except Exception: pass
            _free_cuda()
        except Exception as e:
            attempts.append({"fit_mode":fit_mode,"status":"CANDIDATE_ERROR_FALLBACK_CONTINUES","eligible":False,"error_type":type(e).__name__,"error_message":str(e)[:1000]})
            try: del acc
            except Exception: pass
            _free_cuda()
    return None,None,{"status":"FALLBACK_HISTORICAL_REQUIRED","eligible":False,"selected_fit_mode":"low_memory",
                      "execution_model":"historical_low_memory","attempts":attempts,
                      "fallback_reason":"No acceleration candidate passed the strict predeclared numerical bridge"}



def _verify_completed_fold(root: Path, seed: int, fold: int, expected_fp: str, expected_keys):
    p=C.fold_paths(root,seed,fold)
    if not p["audit"].exists(): return None
    aud=C.read_json(p["audit"]); C.verify_self_hash(aud,"fold_audit_payload_sha256")
    if aud.get("status")!="PASS" or aud.get("fold_fingerprint")!=expected_fp:
        raise C.XAIError(f"Completed fold audit fingerprint/status drift seed={seed} fold={fold}")
    expected_tier = "FIVE_SEED_EXPENSIVE_AUDIT" if C.is_expensive_audit_fold(seed,fold) else "CORE_25_FOLD"
    if aud.get("evidence_tier") != expected_tier:
        raise C.XAIError(f"Completed fold evidence-tier drift seed={seed} fold={fold}")
    for rel,w in aud.get("artifacts",{}).items():
        if C.sha256_file(C.require(root/rel,rel))!=w: raise C.XAIError(f"Completed fold artifact drift: {rel}")
    sub=aud.get("subblock_audit_sha256",{})
    if len(sub)!=len(expected_keys):
        raise C.XAIError(f"Completed fold sub-block audit count drift seed={seed} fold={fold}: {len(sub)} != {len(expected_keys)}")
    for rel,w in sub.items():
        if C.sha256_file(C.require(root/rel,rel))!=w: raise C.XAIError(f"Completed fold sub-block audit drift: {rel}")
    return aud


def run_fold(root: Path, bio, bundle, ckpt: Path, protocol: dict, efficiency: dict,
             primary_set, donor_set, shap_set, seed: int, fold: int, tr: np.ndarray, va: np.ndarray):
    rows=_fold_rows(va,primary_set)
    audit_fold=C.is_expensive_audit_fold(seed,fold)
    expected_keys=_expected_subblock_keys(seed,fold); total_subblocks=len(expected_keys)
    fold_fp=C.subblock_fingerprint(root,protocol,seed,fold,tr,va,rows,"fold","complete_v1_1_9_tiered")
    old=_verify_completed_fold(root,seed,fold,fold_fp,expected_keys)
    if old is not None:
        print(f"REUSE COMPLETE FOLD seed={seed} fold={fold} | tier={old['evidence_tier']} | rows={old['xai_rows']} | execution={old['execution_model']}",flush=True)
        return old,True

    p=C.fold_paths(root,seed,fold); p["dir"].mkdir(parents=True,exist_ok=True); p["sub"].mkdir(exist_ok=True); p["audits"].mkdir(exist_ok=True)
    counters={"done":0,"reuse":0,"new":0,"execution_model":None}; fold_start=time.time()
    tier="FIVE_SEED_EXPENSIVE_AUDIT" if audit_fold else "CORE_25_FOLD"
    print("\n"+"="*120)
    print(f"PRIMARY SCIENTIFIC XAI v1.1.9 | seed={seed} fold={fold}/5 | tier={tier} | train={len(tr)} val={len(va)} fixed-XAI rows={len(rows)}",flush=True)
    print("="*120)
    _write_status(root,seed,fold,current="historical reconstruction",completed=0,total=total_subblocks,reused=0,new=0)

    full_view,hist_model,p_full,ref_full,threshold,threshold_hex,fitmeta=C.fit_historical_fold_model(bio,bundle,ckpt,root,seed,fold,tr,va)
    va_pos={int(r):i for i,r in enumerate(map(int,va))}; loc=np.asarray([va_pos[int(r)] for r in rows],int)
    xctx=np.asarray(full_view.val[loc],np.float32)
    hist_base=C.predict_intact(hist_model,xctx); hist_repeat=C.predict_intact(hist_model,xctx)
    repeat_delta=float(np.max(np.abs(hist_base-hist_repeat),initial=0.0))
    if repeat_delta!=0.0: raise C.XAIError(f"Fixed-context same-run repeat drift seed={seed} fold={fold}: {repeat_delta}")
    official=p_full[loc]; d1=int(np.sum((hist_base>=threshold)==(official>=threshold)))
    if d1!=len(rows): raise C.XAIError(f"Fixed-context D1 disagreement seed={seed} fold={fold}: {len(rows)-d1}/{len(rows)}")

    groups=C.local_group_columns(full_view.selected); hist_effects=[]
    for gn in ("CTDD","ESM2"):
        X=np.array(xctx,copy=True); cols=groups[gn]
        if len(cols): X[:,cols]=0.0
        pm=C.predict_intact(hist_model,np.asarray(X,np.float32)); hist_effects.extend((C.logit(hist_base)-C.logit(pm)).tolist())
    hist_effects=np.asarray(hist_effects,float); model_seed=int(fitmeta["model_seed"])
    try: del hist_model
    except Exception: pass
    _free_cuda()
    exec_model,exec_base,accel=_qualify_acceleration(root,bundle,ckpt,full_view.train,np.asarray(bundle.y[tr],np.int8),xctx,full_view.selected,hist_base,hist_effects,threshold,model_seed)
    if exec_model is None:
        print(f"      ACCELERATION FALLBACK -> historical low-memory | reason={accel.get('fallback_reason','bridge failed')}",flush=True)
        full_view2,hist_model2,p_full2,ref2,threshold2,threshold_hex2,fitmeta2=C.fit_historical_fold_model(bio,bundle,ckpt,root,seed,fold,tr,va)
        if threshold_hex2!=threshold_hex or float(threshold2).hex()!=float(threshold).hex(): raise C.XAIError("Threshold drift on historical fallback reconstruction")
        xctx2=np.asarray(full_view2.val[loc],np.float32); p2=C.predict_intact(hist_model2,xctx2)
        if not np.array_equal(p2,hist_base): raise C.XAIError("Historical fallback fixed-context probabilities changed across exact reconstructions")
        full_view=full_view2; xctx=xctx2; exec_model=hist_model2; exec_base=p2; counters["execution_model"]="historical_low_memory"; accel["execution_model"]="historical_low_memory"; fitmeta=fitmeta2
    else:
        counters["execution_model"]=str(accel["execution_model"])
        print(f"      ACCELERATION BRIDGE PASS ({accel['selected_fit_mode']}) | baseline Δ={accel['baseline_max_abs_probability_delta']:.3g} | effect Δ={accel['effect_max_abs_difference']:.3g} | rho={accel['effect_spearman']:.6f}",flush=True)
    view=bio.View(full_view.train,xctx,full_view.selected,full_view.names,full_view.kept)

    def _baseline_df():
        rec=[]
        for j,r in enumerate(rows):
            rr=bundle.manifest.iloc[int(r)]
            rec.append({"seed":int(seed),"outer_fold":int(fold),"row_index":int(r),"row_id":str(rr.row_id),"label":int(bundle.y[int(r)]),
                        "official_fullfold_probability":float(official[j]),"historical_fixed_context_probability":float(hist_base[j]),
                        "execution_fixed_context_probability":float(exec_base[j]),"threshold_full_precision":float(threshold),"threshold_hex":str(threshold_hex),
                        "historical_vs_official_abs_delta":float(abs(hist_base[j]-official[j])),"execution_vs_historical_abs_delta":float(abs(exec_base[j]-hist_base[j])),
                        "d1_prediction":int(exec_base[j]>=threshold),"error":int((exec_base[j]>=threshold)!=bundle.y[int(r)]),"execution_model":counters["execution_model"],
                        "evidence_tier":tier,"xai_context":"fixed_primary_cohort_sorted_outerfold_intersection"})
        return pd.DataFrame(rec)
    baseline=_subblock(root,protocol,seed,fold,tr,va,rows,"baseline","fixed_context",len(rows),_baseline_df,
                       {"historical_fidelity":fitmeta,"historical_fixed_context_repeat_max_abs_delta":repeat_delta,
                        "historical_fixed_context_exact_d1_agreement_n":d1,"xai_rows":len(rows),"acceleration_bridge":accel,
                        "efficiency_amendment_payload_sha256":efficiency["amendment_payload_sha256"]},counters,total_subblocks)
    if STOP_REQUESTED: return {"safe_stop":True},False

    family_parts=[]
    for gn in C.GROUP_NAMES:
        family_parts.append(_subblock(root,protocol,seed,fold,tr,va,rows,"family",gn,len(rows),
            lambda gn=gn: M.centered_attribution_group(bundle,exec_model,view,exec_base,threshold,threshold_hex,rows,seed,fold,gn),
            {"execution_model":counters["execution_model"]},counters,total_subblocks))
        if STOP_REQUESTED: return {"safe_stop":True},False
    attrib=pd.concat(family_parts,ignore_index=True)
    if attrib.duplicated(["row_index","group"]).any(): raise C.XAIError("Duplicate family attribution key")

    superdf=_subblock(root,protocol,seed,fold,tr,va,rows,"supergroup","exact_two_player",len(rows)*2,
        lambda: M.exact_supergroups(bundle,exec_model,view,exec_base,threshold,threshold_hex,rows,seed,fold),
        {"execution_model":counters["execution_model"]},counters,total_subblocks)
    if STOP_REQUESTED: return {"safe_stop":True},False

    faith=pd.DataFrame(); donor=pd.DataFrame(); donor_faith=pd.DataFrame(); pathdf=pd.DataFrame(); shap=pd.DataFrame()
    nd=len(set(map(int,rows))&donor_set); ns=len(set(map(int,rows))&shap_set)
    strategies=["MoDSF","LRF","MOF"]+[f"Random_{i}" for i in range(1,C.RANDOM_REPS+1)]
    if audit_fold:
        print("      ENTER FIVE-SEED EXPENSIVE AUDIT TIER (prospectively fixed fold 1)",flush=True)
        faith_parts=[]
        for st in strategies:
            faith_parts.append(_subblock(root,protocol,seed,fold,tr,va,rows,"faithfulness",st,len(rows)*13,
                lambda st=st: M.faithfulness_strategy(exec_model,view,exec_base,threshold,rows,attrib,seed,fold,st),
                {"execution_model":counters["execution_model"],"strategy":st},counters,total_subblocks))
            if STOP_REQUESTED: return {"safe_stop":True},False
        faith=pd.concat(faith_parts,ignore_index=True)

        donor_parts=[]
        for rep in range(1,C.DONOR_REPS+1):
            donor_parts.append(_subblock(root,protocol,seed,fold,tr,va,rows,"donor_single",f"rep_{rep}",nd*12,
                lambda rep=rep: M.donor_single_rep(exec_model,view,exec_base,threshold,rows,donor_set,seed,fold,tr,rep),
                {"execution_model":counters["execution_model"],"donor_rep":rep},counters,total_subblocks))
            if STOP_REQUESTED: return {"safe_stop":True},False
        donor=pd.concat(donor_parts,ignore_index=True) if donor_parts else pd.DataFrame()

        donor_faith_parts=[]
        for rep in range(1,C.DONOR_REPS+1):
            for st in ("MoDSF","Random","LRF"):
                key=f"rep_{rep}_{st}"
                donor_faith_parts.append(_subblock(root,protocol,seed,fold,tr,va,rows,"donor_faith",key,nd*13,
                    lambda rep=rep,st=st: M.donor_faithfulness_rep_strategy(exec_model,view,exec_base,threshold,rows,donor_set,attrib,seed,fold,tr,rep,st),
                    {"execution_model":counters["execution_model"],"donor_rep":rep,"strategy":st},counters,total_subblocks))
                if STOP_REQUESTED: return {"safe_stop":True},False
        donor_faith=pd.concat(donor_faith_parts,ignore_index=True) if donor_faith_parts else pd.DataFrame()

        empty=_subblock(root,protocol,seed,fold,tr,va,rows,"shapley_empty","all_zero",ns,
            lambda: M.shapley_empty_baseline(exec_model,view,rows,shap_set,seed,fold),
            {"execution_model":counters["execution_model"]},counters,total_subblocks)
        if STOP_REQUESTED: return {"safe_stop":True},False
        path_parts=[]
        for pi in range(1,C.SHAPLEY_PATHS+1):
            key=f"path_{pi:02d}"
            path_parts.append(_subblock(root,protocol,seed,fold,tr,va,rows,"shapley_path",key,ns*12,
                lambda pi=pi: M.permutation_shapley_path(exec_model,view,exec_base,threshold,rows,shap_set,seed,fold,pi,empty),
                {"execution_model":counters["execution_model"],"path_index":pi,"antithetic_pair":int((pi+1)//2)},counters,total_subblocks))
            if STOP_REQUESTED: return {"safe_stop":True},False

    def _read_parts(block, keys):
        frames=[]
        for key in keys:
            dp,_=C.subblock_paths(root,seed,fold,block,key); frames.append(pd.read_csv(C.require(dp)))
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    baseline=pd.read_csv(C.require(C.subblock_paths(root,seed,fold,"baseline","fixed_context")[0]))
    attrib=_read_parts("family",list(C.GROUP_NAMES)); superdf=_read_parts("supergroup",["exact_two_player"])
    if audit_fold:
        faith=_read_parts("faithfulness",strategies)
        donor=_read_parts("donor_single",[f"rep_{i}" for i in range(1,C.DONOR_REPS+1)])
        donor_faith=_read_parts("donor_faith",[f"rep_{i}_{st}" for i in range(1,C.DONOR_REPS+1) for st in ("MoDSF","Random","LRF")])
        empty=pd.read_csv(C.require(C.subblock_paths(root,seed,fold,"shapley_empty","all_zero")[0]))
        pathdf=_read_parts("shapley_path",[f"path_{i:02d}" for i in range(1,C.SHAPLEY_PATHS+1)])
        shap=M.aggregate_permutation_shapley(bundle,pathdf,empty,exec_base,threshold,rows,shap_set,seed,fold)

    expected={"baseline":len(rows),"family":len(rows)*12,"supergroup":len(rows)*2,
              "faithfulness":len(rows)*7*13 if audit_fold else 0,
              "donor_single":nd*C.DONOR_REPS*12 if audit_fold else 0,
              "donor_faithfulness":nd*C.DONOR_REPS*3*13 if audit_fold else 0,
              "shapley_paths":ns*C.SHAPLEY_PATHS*12 if audit_fold else 0,
              "shapley":ns*12 if audit_fold else 0}
    observed={"baseline":len(baseline),"family":len(attrib),"supergroup":len(superdf),"faithfulness":len(faith),
              "donor_single":len(donor),"donor_faithfulness":len(donor_faith),"shapley_paths":len(pathdf),"shapley":len(shap)}
    if expected!=observed: raise C.XAIError(f"Fold aggregate cardinality drift expected={expected} observed={observed}")
    C.atomic_csv(p["baseline"],baseline); C.atomic_csv(p["attrib"],attrib); C.atomic_csv(p["super"],superdf)
    aggregate_files=[p["baseline"],p["attrib"],p["super"]]
    if audit_fold:
        C.atomic_csv(p["faith"],faith); C.atomic_csv(p["donor"],donor); C.atomic_csv(p["donor_faith"],donor_faith); C.atomic_csv(p["shap_paths"],pathdf); C.atomic_csv(p["shap"],shap)
        aggregate_files += [p["faith"],p["donor"],p["donor_faith"],p["shap_paths"],p["shap"]]
    arts={str(x.relative_to(root)):C.sha256_file(x) for x in aggregate_files}
    sub_audits={}
    for block,key in expected_keys:
        _,ap=C.subblock_paths(root,seed,fold,block,key); sub_audits[str(ap.relative_to(root))]=C.sha256_file(C.require(ap))
    aud={"stage":C.RUN_STAGE,"version":C.VERSION,"status":"PASS","fold_fingerprint":fold_fp,
         "protocol_lock_payload_sha256":protocol["protocol_lock_payload_sha256"],"efficiency_amendment_payload_sha256":efficiency["amendment_payload_sha256"],
         "fixed_context_diagnostic_payload_sha256":C.EXPECTED_FIXED_CONTEXT_DIAG_PAYLOAD,"seed":int(seed),"outer_fold":int(fold),
         "evidence_tier":tier,"expensive_audit_fold":bool(audit_fold),"xai_rows":int(len(rows)),"donor_audit_rows":int(nd if audit_fold else 0),"shapley_audit_rows":int(ns if audit_fold else 0),
         "xai_row_indices_sha256":C.historical_index_hash(rows),"outer_train_sha256":C.historical_index_hash(tr),"outer_val_sha256":C.historical_index_hash(va),
         "historical_model_fidelity":fitmeta,"historical_fixed_context_vs_official_max_abs_delta":float(np.max(np.abs(hist_base-official),initial=0.0)),
         "historical_fixed_context_exact_d1_agreement_n":d1,"historical_fixed_context_repeat_max_abs_delta":repeat_delta,
         "execution_model":counters["execution_model"],"acceleration_bridge":accel,"threshold_hex":str(threshold_hex),
         "method_cardinality_expected":expected,"method_cardinality_observed":observed,"subblock_audit_sha256":sub_audits,"artifacts":arts,
         "scientific_xai_definitions_changed":False,"replication_allocation_changed_pre_result":True,"predictive_model_changed":False,"threshold_changed":False,"calibration_changed":False,
         "protected_benchmark_accessed":False,"elapsed_seconds":float(time.time()-fold_start)}
    aud["fold_audit_payload_sha256"]=C.canonical_hash(aud); C.atomic_json(p["audit"],aud)
    _write_status(root,seed,fold,current="FOLD PASS",completed=total_subblocks,total=total_subblocks,reused=counters["reuse"],new=counters["new"],execution_model=counters["execution_model"])
    try: del exec_model
    except Exception: pass
    _free_cuda()
    return aud,False


def _aggregate_completed(root: Path, protocol: dict, efficiency: dict):
    core={"baseline":[],"attrib":[],"super":[]}; audit={"faith":[],"donor":[],"donor_faith":[],"shap":[]}; audits=[]
    audit_instance_counts={"primary":0,"donor":0,"shapley":0}
    for seed in C.SEEDS:
        for fold in range(1,6):
            p=C.fold_paths(root,seed,fold); a=C.read_json(C.require(p["audit"])); C.verify_self_hash(a,"fold_audit_payload_sha256")
            if a.get("status")!="PASS" or a.get("protocol_lock_payload_sha256")!=protocol["protocol_lock_payload_sha256"] or a.get("efficiency_amendment_payload_sha256")!=efficiency["amendment_payload_sha256"]:
                raise C.XAIError(f"Fold not eligible for v1.1.9 aggregate: seed={seed} fold={fold}")
            expected_tier="FIVE_SEED_EXPENSIVE_AUDIT" if C.is_expensive_audit_fold(seed,fold) else "CORE_25_FOLD"
            if a.get("evidence_tier")!=expected_tier: raise C.XAIError(f"Tier drift in completed fold {seed}/{fold}")
            for rel,w in a["artifacts"].items():
                if C.sha256_file(C.require(root/rel,rel))!=w: raise C.XAIError(f"Fold artifact hash drift: {rel}")
            audits.append(a)
            core["baseline"].append(pd.read_csv(p["baseline"])); core["attrib"].append(pd.read_csv(p["attrib"])); core["super"].append(pd.read_csv(p["super"]))
            if C.is_expensive_audit_fold(seed,fold):
                audit["faith"].append(pd.read_csv(p["faith"])); audit["donor"].append(pd.read_csv(p["donor"])); audit["donor_faith"].append(pd.read_csv(p["donor_faith"])); audit["shap"].append(pd.read_csv(p["shap"]))
                audit_instance_counts["primary"] += int(a["xai_rows"]); audit_instance_counts["donor"] += int(a["donor_audit_rows"]); audit_instance_counts["shapley"] += int(a["shapley_audit_rows"])
    out={k:pd.concat(v,ignore_index=True) for k,v in core.items()}
    out.update({k:pd.concat(v,ignore_index=True) if v else pd.DataFrame() for k,v in audit.items()})
    expected_core={"baseline":682*5,"attrib":682*5*12,"super":682*5*2}
    got_core={k:len(out[k]) for k in expected_core}
    if got_core!=expected_core: raise C.XAIError(f"Core 25-fold aggregate cardinality drift got={got_core} expected={expected_core}")
    expected_audit={"faith":audit_instance_counts["primary"]*7*13,
                    "donor":audit_instance_counts["donor"]*C.DONOR_REPS*12,
                    "donor_faith":audit_instance_counts["donor"]*C.DONOR_REPS*3*13,
                    "shap":audit_instance_counts["shapley"]*12}
    got_audit={k:len(out[k]) for k in expected_audit}
    if got_audit!=expected_audit: raise C.XAIError(f"Five-seed audit aggregate cardinality drift got={got_audit} expected={expected_audit}")
    if set(out["faith"].seed.unique())!=set(C.SEEDS) or set(out["shap"].seed.unique())!=set(C.SEEDS):
        raise C.XAIError("Five-seed expensive audit does not contain all five frozen seeds")
    if set(out["faith"].outer_fold.unique())!={1} or set(out["shap"].outer_fold.unique())!={1}:
        raise C.XAIError("Expensive audit scope drift: expected fold 1 only")
    amap={"baseline":C.PRIMARY_BASELINE_V119_REL,"attrib":C.PRIMARY_ATTR_V119_REL,"super":C.PRIMARY_SUPER_V119_REL,
          "faith":C.PRIMARY_FAITH_V119_REL,"donor":C.PRIMARY_DONOR_V119_REL,"donor_faith":C.PRIMARY_DONOR_FAITH_V119_REL,"shap":C.PRIMARY_SHAP_V119_REL}
    for k,rel in amap.items(): C.atomic_csv(root/rel,out[k])
    artifacts={str(rel):C.sha256_file(root/rel) for rel in amap.values()}
    execution_models={}
    for a in audits: execution_models[a["execution_model"]]=execution_models.get(a["execution_model"],0)+1
    lock={"stage":C.RUN_STAGE,"version":C.VERSION,"status":"PASS","scientific_decision":"PRIMARY_TIERED_XAI_EXECUTION_COMPLETE",
          "protocol_lock_payload_sha256":protocol["protocol_lock_payload_sha256"],"efficiency_amendment_payload_sha256":efficiency["amendment_payload_sha256"],
          "fixed_context_execution_route":C.EXPECTED_EXECUTION_ROUTE,"completed_folds":25,"core_folds":25,"expensive_audit_folds":5,
          "audit_fold_rule":"outer_fold == 1 for each frozen seed","primary_unique_peptides":682,"core_heldout_explanation_instances":3410,
          "audit_heldout_instance_counts":audit_instance_counts,"aggregate_cardinality":{**got_core,**got_audit},"execution_model_counts":execution_models,
          "fold_audit_payload_sha256":[a["fold_audit_payload_sha256"] for a in audits],"aggregate_artifact_sha256":artifacts,
          "scientific_xai_definitions_changed":False,"replication_allocation_changed_pre_result":True,"protected_benchmark_accessed":False,
          "predictive_model_changed":False,"threshold_changed":False,"calibration_changed":False}
    lock["run_complete_payload_sha256"]=C.canonical_hash(lock); C.atomic_json(root/C.PRIMARY_RUN_COMPLETE_REL,lock); return lock


def self_test():
    M.self_test()
    assert CORE_SUBBLOCKS_PER_FOLD==14 and AUDIT_SUBBLOCKS_PER_FOLD==70 and TOTAL_PLANNED_SUBBLOCKS==630
    assert len(C.GROUP_NAMES)==12 and C.SHAPLEY_PATHS==32 and C.SHAPLEY_HALF_PATHS==16
    assert all(C.is_expensive_audit_fold(s,1) for s in C.SEEDS) and not C.is_expensive_audit_fold(101,2)
    print("ATTEMPT5 XAI v1.1.9 EFFICIENT TIERED PRIMARY RUNNER SELF-TEST: PASS")
    print("Core attribution                 : all 25 folds (14 blocks/fold)")
    print("Expensive audit                  : fold 1 of each seed (70 blocks/audit fold)")
    print("Total planned committed blocks   : 630 vs 1750 exhaustive")
    print("Scientific XAI methods changed   : FALSE")
    print("Ctrl+C / SIGTERM                 : finish current block -> commit -> safe exit")
    print("Power-loss recovery              : exact-command rerun -> hash-verified reuse")
    print("Protected route                  : ABSENT")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); ap.add_argument("--status",action="store_true"); args=ap.parse_args()
    if args.self_test: self_test(); return 0
    root=args.root.expanduser().resolve()
    if args.status: return _status(root)
    protocol=C.load_literature_protocol_lock(root); efficiency=C.load_efficiency_amendment(root); C.assert_primary_before_protected(root)
    C.load_verified_preflight(root); C.verify_historical_reproduction_diagnostics(root)
    bio,bundle,env,ckpt=C.load_bio_historical(root); primary_set,donor_set,shap_set=_cohorts(root)
    signal.signal(signal.SIGINT,_signal_handler); signal.signal(signal.SIGTERM,_signal_handler)
    tasks=[]
    for seed in C.SEEDS:
        outer=StratifiedKFold(5,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(outer.split(np.zeros(len(bundle.y)),bundle.y),1): tasks.append((int(seed),int(fold),np.asarray(tr,int),np.asarray(va,int)))
    newfold=0; reusefold=0; start=time.time()
    for ti,(seed,fold,tr,va) in enumerate(tasks,1):
        aud,reused=run_fold(root,bio,bundle,ckpt,protocol,efficiency,primary_set,donor_set,shap_set,seed,fold,tr,va)
        if aud.get("safe_stop"):
            print("="*120); print("SAFE STOP COMPLETE. No committed sub-block was lost."); print("Resume: rerun the EXACT SAME v1.1.9 command; verified completed blocks will be reused."); return 130
        reusefold+=int(reused); newfold+=int(not reused)
        print(f"FOLD PASS [{ti:02d}/25] seed={seed} fold={fold} | tier={aud['evidence_tier']} | new folds={newfold} reuse folds={reusefold} | total elapsed={(time.time()-start)/60:.1f} min",flush=True)
        if STOP_REQUESTED: print("SAFE STOP COMPLETE. Rerun the exact same command to resume."); return 130
    runlock=_aggregate_completed(root,protocol,efficiency)
    print("="*120); print("ATTEMPT5 XAI v1.1.9 EFFICIENT TIERED PRIMARY EXECUTION: PASS")
    print("Core cross-fitted folds                 : 25/25 PASS")
    print("Five-seed expensive audit folds         : 5/5 PASS (outer fold 1 per seed)")
    print("Core held-out explanation instances     : 3,410")
    print("Audit held-out instances                 :",runlock["audit_heldout_instance_counts"])
    print("Fixed execution route                    : COMPACT_FIXED_CONTEXT_ELIGIBLE")
    print("Scientific XAI methods changed           : FALSE")
    print("Predictor/threshold/calibration           : UNCHANGED/UNCHANGED/UNCHANGED")
    print("Protected benchmark accessed             : FALSE")
    print("Run-complete payload_sha256               :",runlock["run_complete_payload_sha256"])
    print("Next: python code/210_attempt5_xai_primary_analyze_q1_v1_1_9.py --root ~/BioB3P_Trust")
    return 0


if __name__=="__main__": raise SystemExit(main())
