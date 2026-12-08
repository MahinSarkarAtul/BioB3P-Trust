#!/usr/bin/env python3
from __future__ import annotations

"""Exhaustive BioB3P-Trust XAI v1.1.4 provenance/schema preflight.

NO TabPFN model.fit() occurs in this script. It deliberately exercises every
available historical artifact, split, MI700 reconstruction, exact D1 threshold,
feature semantic and output-contamination gate before the expensive canary.
"""

import argparse, json, signal, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import attempt5_xai_common_v1_1_4 as C

STOP=False

def _sig(signum, frame):
    global STOP; STOP=True
    print("\n[SAFE PAUSE REQUESTED] Finishing current no-fit fold audit, then stopping.", flush=True)


def _fold_path(root, seed, fold):
    return root/C.PREFLIGHT_FOLD_REL/f"seed_{seed:04d}_fold_{fold:02d}.json"


def _finger(amend, seed, fold, tr, va):
    return C.canonical_hash({
        "amendment_payload_sha256": amend["amendment_payload_sha256"], "seed":int(seed), "fold":int(fold),
        "outer_train_hash":C.historical_index_hash(tr), "outer_val_hash":C.historical_index_hash(va),
        "runner29_sha256":C.EXPECTED_RUNNER29_SHA, "runner32_sha256":C.EXPECTED_RUNNER32_SHA,
    })


def _reuse_fold(path, fingerprint):
    if not path.exists(): return None
    o=C.read_json(path); C.verify_self_hash(o,"fold_preflight_payload_sha256")
    if o.get("status")!="PASS" or o.get("fingerprint")!=fingerprint:
        raise C.XAIError(f"Incompatible existing preflight fold audit: {path}")
    return o


def _cohort_check(root, bundle):
    primary=pd.read_csv(C.require(root/C.PRIMARY_COHORT_REL)); donor=pd.read_csv(C.require(root/C.DONOR_COHORT_REL)); shap=pd.read_csv(C.require(root/C.SHAPLEY_COHORT_REL))
    def check(df,n,pos,label):
        if len(df)!=n or int(df.label.astype(int).sum())!=pos or df.row_index.astype(int).duplicated().any():
            raise C.XAIError(f"{label} frozen cohort cardinality/uniqueness drift")
        if not set(df.row_index.astype(int)).issubset(set(range(len(bundle.y)))): raise C.XAIError(f"{label} row range drift")
        if not np.array_equal(df.sort_values("row_index").label.astype(int).to_numpy(), bundle.y[df.sort_values("row_index").row_index.astype(int).to_numpy()]):
            raise C.XAIError(f"{label} label alignment drift")
    check(primary,682,341,"primary"); check(donor,136,68,"donor"); check(shap,64,32,"Shapley")
    if not set(donor.row_index.astype(int)).issubset(set(primary.row_index.astype(int))): raise C.XAIError("Donor cohort is not a primary-cohort subset")
    if not set(shap.row_index.astype(int)).issubset(set(primary.row_index.astype(int))): raise C.XAIError("Shapley cohort is not a primary-cohort subset")
    return {"primary_rows":682,"primary_positive":341,"donor_rows":136,"donor_positive":68,"shapley_rows":64,"shapley_positive":32}


def _support_check(root, bundle):
    s=pd.read_csv(C.require(root/C.SIM_SUPPORT_REL,"support OOF"))
    if len(s)!=len(bundle.y)*len(C.SEEDS): raise C.XAIError(f"Support OOF cardinality drift: {len(s)}")
    req={"seed","row_index"};
    if not req.issubset(s.columns): raise C.XAIError("Support OOF schema missing seed/row_index")
    if s.duplicated(["seed","row_index"]).any(): raise C.XAIError("Support OOF duplicate seed/row_index")
    if set(s.seed.astype(int))!=set(C.SEEDS): raise C.XAIError("Support OOF seed set drift")
    if not {"support_similarity","similarity_stratum"}.issubset(s.columns):
        raise C.XAIError(f"Support OOF schema drift; required support_similarity/similarity_stratum, found: {list(s.columns)}")
    if not np.isfinite(s.support_similarity.to_numpy(float)).all(): raise C.XAIError("Support similarity contains non-finite values")
    if not set(s.similarity_stratum.astype(str)).issubset({"S1_LOW","S2_MIDLOW","S3_MIDHIGH","S4_HIGH"}):
        raise C.XAIError("Support similarity stratum labels drift")
    return {"rows":int(len(s)),"similarity_field":"support_similarity","stratum_field":"similarity_stratum"}


def _static_primary_protected_guard(root):
    p=C.require(root/"code/183_attempt5_xai_primary_crossfitted_v1_1_4.py")
    raw=p.read_text()
    forbidden=["PROTECTED_85X85", "attempt5_protected_85x85", "PROTECTED_FUSION_REL", "PROTECTED_PRED_REL"]
    hits=[x for x in forbidden if x in raw]
    if hits: raise C.XAIError(f"Primary XAI runner contains forbidden protected route tokens: {hits}")
    return {"status":"PASS","runner":str(p.relative_to(root)),"forbidden_route_tokens_absent":True}


def self_test():
    assert C.HIST_MI_TAG==5201 and C.HIST_MODEL_TAG==9101
    print("ATTEMPT5 XAI v1.1.4 NO-FIT PREFLIGHT SELF-TEST: PASS")
    print("TabPFN fit permitted: FALSE")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    signal.signal(signal.SIGINT,_sig); signal.signal(signal.SIGTERM,_sig)
    root=a.root.expanduser().resolve(); start=time.time()
    if (root/C.PREFLIGHT_REL).exists():
        o=C.load_verified_preflight(root); print("ATTEMPT5 XAI v1.1.4 NO-FIT PREFLIGHT: REUSE PASS"); print(root/C.PREFLIGHT_REL); print("payload_sha256:",o["preflight_payload_sha256"]); return 0
    amend=C.verify_consolidated_amendment(root)
    if C.scientific_primary_outputs_present(root): raise C.XAIError("Scientific XAI output contamination detected before no-fit preflight")
    bio,bundle,env,ck=C.load_bio_historical(root)
    # Semantic verification is intentionally executed against the real authoritative matrices/names.
    fmap=C.P.verify_feature_semantics(root,bundle)
    if len(fmap)!=12: raise C.XAIError("Feature semantic map should contain 12 families")
    cohorts=_cohort_check(root,bundle); support=_support_check(root,bundle); static_guard=_static_primary_protected_guard(root)

    tasks=[]
    for seed in C.SEEDS:
        outer=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
        tasks.extend((seed,fold,np.asarray(tr,int),np.asarray(va,int)) for fold,(tr,va) in enumerate(outer.split(np.zeros(len(bundle.y)),bundle.y),1))
    rows=[]; total=len(tasks)
    for idx,(seed,fold,tr,va) in enumerate(tasks,1):
        fp=_finger(amend,seed,fold,tr,va); path=_fold_path(root,seed,fold); old=_reuse_fold(path,fp)
        if old is not None:
            print(f"[{idx:02d}/{total:02d}] REUSE no-fit seed={seed} fold={fold}",flush=True); rows.append(old); continue
        t0=time.time(); print(f"[{idx:02d}/{total:02d}] NO-FIT audit seed={seed} fold={fold} train={len(tr)} val={len(va)}",flush=True)
        lin=C.preflight_fold_lineage(bio,bundle,root,seed,fold,tr,va,reconstruct_mi=True)
        obj={"status":"PASS","stage":C.P.STAGE,"version":C.VERSION,"fingerprint":fp,"amendment_payload_sha256":amend["amendment_payload_sha256"],**lin,"elapsed_seconds":float(time.time()-t0)}
        obj["fold_preflight_payload_sha256"]=C.canonical_hash(obj); C.atomic_json(path,obj); rows.append(obj)
        elapsed=time.time()-start; mean=elapsed/idx; eta=mean*(total-idx)
        print(f"    PASS MI700 exact | D1 hex exact | saved OOF exact | elapsed={elapsed/60:.1f}m ETA~{eta/60:.1f}m",flush=True)
        if STOP:
            print("SAFE PAUSE: completed fold audit saved. Rerun exact command to resume."); return 130

    if len(rows)!=25 or not all(x.get("status")=="PASS" for x in rows): raise C.XAIError("No-fit fold audit did not close 25/25")
    if any(not x.get("selected_source_indices_sha256") for x in rows): raise C.XAIError("MI700 audit hash missing from one or more folds")
    out={
        "stage":C.P.STAGE,"version":C.VERSION,"status":"PASS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "amendment_payload_sha256":amend["amendment_payload_sha256"],"tabpfn_model_fit_performed":False,"protected_benchmark_accessed":False,
        "historical_runtime":env,"checkpoint_sha256":C.sha256_file(ck),"feature_semantics":{"status":"PASS","families":12,"fusion_dim":2121},
        "cohorts":cohorts,"support":support,"primary_protected_static_guard":static_guard,
        "folds_pass":25,"all_25_mi700_reconstructed_exact":True,"all_25_d1_full_precision_hex_exact":True,
        "all_25_historical_final_vs_authoritative_oof_exact":True,
        "historical_scipy_provenance":"NOT_RECORDED_IN_STAGE4B3D_LOCK; current 1.15.2 checked as compatibility runtime only",
        "next_gate":"one historical T4 model-fit reproduction + query-context canary",
        "elapsed_seconds":float(time.time()-start),
    }
    out["preflight_payload_sha256"]=C.canonical_hash(out); C.atomic_json(root/C.PREFLIGHT_REL,out)
    print("="*120); print("ATTEMPT5 XAI v1.1.4 EXHAUSTIVE NO-FIT PREFLIGHT: PASS")
    print("25/25 historical folds MI700 exact       : PASS")
    print("25/25 exact D1 threshold hex             : PASS")
    print("25/25 saved final ↔ authoritative OOF    : PASS")
    print("Historical SciPy field required          : FALSE")
    print("TabPFN model.fit performed                : FALSE")
    print("Protected benchmark accessed             : FALSE")
    print(root/C.PREFLIGHT_REL); print("payload_sha256:",out["preflight_payload_sha256"])
    print("Next: python code/182_attempt5_xai_historical_t4_canary_v1_1_4.py")
    return 0

if __name__=="__main__": raise SystemExit(main())
