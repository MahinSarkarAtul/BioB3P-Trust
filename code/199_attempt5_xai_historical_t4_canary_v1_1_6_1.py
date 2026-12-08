#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import attempt5_xai_common_v1_1_6_1 as C
import attempt5_xai_methods_v1_1_6_1 as M


def _choose_rows(root, bundle, va):
    primary=pd.read_csv(C.require(root/C.PRIMARY_COHORT_REL)); donor=set(pd.read_csv(C.require(root/C.DONOR_COHORT_REL)).row_index.astype(int)); shap=set(pd.read_csv(C.require(root/C.SHAPLEY_COHORT_REL)).row_index.astype(int))
    vset=set(map(int,va)); q=primary[primary.row_index.astype(int).isin(vset)].copy().sort_values("row_index")
    if q.empty: raise C.XAIError("Canary outer fold contains no primary XAI rows")
    chosen=[]
    # Ensure both specialized method branches are exercised where possible.
    for pool in [shap, donor]:
        for lab in [1,0]:
            z=q[(q.label.astype(int)==lab)&q.row_index.astype(int).isin(pool)]
            if len(z): chosen.append(int(z.iloc[0].row_index))
    for lab in [1,0]:
        for r in q[q.label.astype(int)==lab].row_index.astype(int):
            if int(r) not in chosen: chosen.append(int(r)); break
    for r in q.row_index.astype(int):
        if len(chosen)>=8: break
        if int(r) not in chosen: chosen.append(int(r))
    chosen=chosen[:8]
    if len(chosen)<4 or len({int(bundle.y[r]) for r in chosen})<2: raise C.XAIError("Could not construct label-diverse canary rows")
    return np.asarray(sorted(chosen),int), donor, shap


def self_test():
    M.self_test(); print("ATTEMPT5 XAI v1.1.6.1 HISTORICAL T4 CANARY SELF-TEST: PASS")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve(); start=time.time()
    if (root/C.CANARY_REL).exists():
        o=C.load_verified_canary(root); print("ATTEMPT5 XAI v1.1.6.1 HISTORICAL T4 CANARY: REUSE PASS"); print(root/C.CANARY_REL); print("payload_sha256:",o["canary_payload_sha256"]); return 0
    amend=C.verify_consolidated_amendment(root); pre=C.load_verified_preflight(root); diags=C.verify_historical_reproduction_diagnostics(root)
    if C.scientific_primary_outputs_present(root): raise C.XAIError("Scientific XAI output contamination detected before historical canary")
    bio,bundle,env,ck=C.load_bio_historical(root)
    seed=101; fold=1; outer=StratifiedKFold(5,shuffle=True,random_state=seed); tr,va=list(outer.split(np.zeros(len(bundle.y)),bundle.y))[fold-1]; tr=np.asarray(tr,int);va=np.asarray(va,int)
    rows,donor_set,shap_set=_choose_rows(root,bundle,va)
    pos={int(r):i for i,r in enumerate(va)}; loc=np.asarray([pos[int(r)] for r in rows],int)
    print("="*120); print(f"HISTORICAL T4 CANARY seed={seed} fold={fold} | full validation={len(va)} | method canary rows={len(rows)}",flush=True)
    full_view,model,p_full,ref_full,threshold,threshold_hex,fitmeta=C.fit_historical_fold_model(bio,bundle,ck,root,seed,fold,tr,va)
    context=C.query_context_invariance_gate(model,full_view.val,p_full,full_view.selected,loc)
    # Compact-row baseline must agree with full-fold invocation after context gate.
    compact=C.predict_intact(model,full_view.val[loc]); compact_delta=float(np.max(np.abs(compact-p_full[loc])))
    if compact_delta>C.QUERY_CONTEXT_TOL: raise C.XAIError("Canary compact baseline exceeds query-context tolerance")
    view=bio.View(full_view.train,full_view.val[loc],full_view.selected,full_view.names,full_view.kept)
    base=p_full[loc]
    A=M.centered_attributions(bundle,model,view,base,threshold,threshold_hex,rows,seed,fold)
    U=M.exact_supergroups(bundle,model,view,base,threshold,threshold_hex,rows,seed,fold)
    F=M.centered_faithfulness(model,view,base,threshold,rows,A,seed,fold)
    D=M.donor_single_group(model,view,base,threshold,rows,donor_set,seed,fold,tr)
    DF=M.donor_faithfulness(model,view,base,threshold,rows,donor_set,A,seed,fold,tr)
    S=M.permutation_shapley(bundle,model,view,base,threshold,rows,shap_set,seed,fold)
    nd=len(set(rows)&donor_set); ns=len(set(rows)&shap_set)
    expected={"family":len(rows)*12,"supergroup":len(rows)*2,"faithfulness":len(rows)*(3+C.RANDOM_REPS)*13,"donor_single":nd*C.DONOR_REPS*12,"donor_faithfulness":nd*C.DONOR_REPS*3*13,"shapley":ns*12}
    observed={"family":len(A),"supergroup":len(U),"faithfulness":len(F),"donor_single":len(D),"donor_faithfulness":len(DF),"shapley":len(S)}
    if expected!=observed: raise C.XAIError(f"Canary XAI method cardinality drift: expected={expected} observed={observed}")
    # Basic numerical guards, including exact two-player and permutation-Shapley efficiency.
    if float(np.max(np.abs(U.efficiency_residual.to_numpy(float))))>2e-5: raise C.XAIError("Canary exact-supergroup Shapley efficiency drift")
    shap_eff=float(np.max(np.abs(S.path_efficiency_max_abs_residual.to_numpy(float)))) if len(S) else 0.0
    if shap_eff>2e-5: raise C.XAIError("Canary permutation-Shapley efficiency drift")
    obj={
        "stage":C.P.STAGE,"version":C.VERSION,"status":"PASS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "amendment_payload_sha256":amend["amendment_payload_sha256"],"preflight_payload_sha256":pre["preflight_payload_sha256"],
        "historical_fidelity_diagnostic_payload_sha256":diags["191D"]["payload_sha256"],"original_runner_diagnostic_payload_sha256":diags["191E"]["payload_sha256"],
        "seed":seed,"outer_fold":fold,"canary_rows":rows.tolist(),"canary_labels":[int(bundle.y[r]) for r in rows],
        "historical_model_fidelity":fitmeta,"query_context_invariance":context,"compact_baseline_max_abs_delta":compact_delta,
        "method_cardinality_expected":expected,"method_cardinality_observed":observed,
        "exact_supergroup_shapley_efficiency_max_abs":float(np.max(np.abs(U.efficiency_residual.to_numpy(float)))),
        "permutation_shapley_efficiency_max_abs":shap_eff,
        "scientific_xai_outputs_written":False,"protected_benchmark_accessed":False,"elapsed_seconds":float(time.time()-start),
    }
    obj["canary_payload_sha256"]=C.canonical_hash(obj); C.atomic_json(root/C.CANARY_REL,obj)
    try: del model
    except Exception: pass
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass
    print("="*120); print("ATTEMPT5 XAI v1.1.6.1 HISTORICAL T4 + QUERY-CONTEXT CANARY: PASS")
    print(f"Historical full-fold max |delta p| : {fitmeta['max_abs_probability_delta']:.9g}")
    print(f"D1 hard decisions reproduced      : {fitmeta['hard_decision_agreement_n']}/{fitmeta['hard_decision_agreement_n']}")
    print(f"Query-context max |delta p|        : {context['max_abs_delta']:.9g} <= {C.QUERY_CONTEXT_TOL}")
    print("All frozen XAI method branches     : PASS")
    print("Scientific XAI outputs written     : FALSE")
    print("Protected benchmark accessed       : FALSE")
    print(root/C.CANARY_REL); print("payload_sha256:",obj["canary_payload_sha256"])
    print("Next: python code/200_attempt5_xai_primary_crossfitted_v1_1_6_1.py")
    return 0

if __name__=="__main__": raise SystemExit(main())
