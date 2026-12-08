#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, json, os, signal, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr

import attempt5_xai_common_v1_1_6_1 as C

VERSION = "1.1.7.1"
STAGE = "ATTEMPT5_XAI_FIXED_CONTEXT_BRIDGE_DIAGNOSTIC"
DIAG_REL = Path("audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FIXED_CONTEXT_BRIDGE_DIAGNOSTIC_v1.1.7.1.json")
PARTIAL_REL = Path("audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FIXED_CONTEXT_BRIDGE_DIAGNOSTIC_v1.1.7.1.partial.json")
CACHE_REL = Path("audits/attempt5_xai_faithfulness_v1_1/fixed_context_bridge_v1_1_7_1_cache")
STOP = False


def _sig(sig, frame):
    global STOP
    STOP = True
    print("\nSAFE STOP REQUESTED: current atomic prediction/block will finish, checkpoint will be written, then exit.", flush=True)


def _atomic_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def _state_hash(state: dict) -> str:
    x = dict(state); x.pop("checkpoint_payload_sha256", None)
    return C.canonical_hash(x)


def _checkpoint(root: Path, state: dict):
    state["updated_local"] = datetime.now().astimezone().isoformat(timespec="seconds")
    state["checkpoint_payload_sha256"] = _state_hash(state)
    _atomic_json(root / PARTIAL_REL, state)


def _load_partial(root: Path, parent_hash: str):
    p = root / PARTIAL_REL
    if not p.exists(): return None
    state = C.read_json(p)
    got = state.get("checkpoint_payload_sha256")
    if not got or got != _state_hash(state):
        raise C.XAIError(f"Partial checkpoint self-hash mismatch: {p}")
    if state.get("stage") != STAGE or state.get("version") != VERSION:
        raise C.XAIError("Partial checkpoint stage/version mismatch")
    if state.get("parent_amendment_payload_sha256") != parent_hash:
        raise C.XAIError("Partial checkpoint parent-amendment binding mismatch")
    if state.get("scientific_xai_outputs_written") is not False or state.get("protected_benchmark_accessed") is not False:
        raise C.XAIError("Partial checkpoint safety flags invalid")
    return state


def _cache_ref(root: Path, path: Path) -> dict:
    return {"relative_path": str(path.relative_to(root)), "sha256": C.sha256_file(path)}


def _load_cache(root: Path, ref: dict):
    p = C.require(root / ref["relative_path"], "resume cache")
    got = C.sha256_file(p)
    if got != ref.get("sha256"):
        raise C.XAIError(f"Resume cache SHA256 mismatch: {p}")
    return np.load(p, allow_pickle=False)


def _primary_rows(root: Path, va: np.ndarray) -> np.ndarray:
    p = pd.read_csv(C.require(root / C.PRIMARY_COHORT_REL))
    s = set(map(int, va))
    rows = np.asarray(sorted(int(r) for r in p.row_index.astype(int) if int(r) in s), dtype=int)
    if len(rows) == 0: raise C.XAIError("No primary-XAI rows in diagnostic fold")
    return rows


def _elapsed(t0): return f"{(time.time()-t0)/60:.1f} min"


def _decision_agreement(p1, p2, thr):
    a=(np.asarray(p1)>=thr).astype(np.int8); b=(np.asarray(p2)>=thr).astype(np.int8)
    return int(np.sum(a==b)), int(len(a)), int(np.sum(a!=b))


def _safe_stop(root, state):
    if not STOP: return False
    state["status"]="INTERRUPTED_SAFE"
    _checkpoint(root,state)
    print("SAFE STOP COMPLETE. Re-run the exact same command to resume verified completed blocks.", flush=True)
    return True


def _show_status(root: Path):
    final=root/DIAG_REL; partial=root/PARTIAL_REL
    if final.exists():
        o=C.read_json(final); C.verify_self_hash(o,"diagnostic_payload_sha256")
        print("FINAL: PASS" if o.get("status")=="PASS" else f"FINAL: {o.get('status')}")
        print("classification:",o.get("classification")); print(final); return 0
    if partial.exists():
        o=C.read_json(partial)
        print("PARTIAL STATUS:",o.get("status")); print("updated:",o.get("updated_local"))
        print("completed/reusable blocks:")
        for k,v in o.get("steps",{}).items():
            if isinstance(v,dict) and v.get("status") in {"PASS","PASS_CHARACTERIZED","COMPLETE"}:
                print("  -",k,":",v.get("status"))
        print(partial); return 0
    print("No v1.1.7.1 diagnostic checkpoint exists yet."); return 0


def self_test():
    assert VERSION == "1.1.7.1"
    # Prove checkpoint hash is sensitive to mutation.
    s={"stage":STAGE,"version":VERSION,"steps":{}}
    h=_state_hash(s); s["steps"]["x"]={"status":"PASS"}; assert h!=_state_hash(s)
    print("ATTEMPT5 XAI v1.1.7.1 RESUMABLE FIXED-CONTEXT DIAGNOSTIC SELF-TEST: PASS")
    print("Scientific XAI outputs              : forbidden")
    print("Protected route                     : absent")
    print("Scientific diagnostic semantics     : unchanged from v1.1.7")
    print("Probability invariance assumption   : NOT REQUIRED")
    print("Route decision                      : compact if faithful; otherwise official full-fold")
    print("True restart/resume                 : verified partial checkpoint + hashed NPZ reuse")
    print("Ctrl+C                              : finish current atomic block, checkpoint, exit")
    print("Power loss                          : re-run same command; completed blocks reused")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=C.ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset-partial", action="store_true", help="Delete ONLY v1.1.7.1 partial/cache state; never touches final scientific outputs")
    a=ap.parse_args()
    root=a.root.expanduser().resolve()
    if a.self_test: self_test(); return 0
    if a.status: return _show_status(root)
    if a.reset_partial:
        (root/PARTIAL_REL).unlink(missing_ok=True)
        import shutil; shutil.rmtree(root/CACHE_REL, ignore_errors=True)
        print("v1.1.7.1 partial/cache reset complete; parent/final locks untouched."); return 0

    signal.signal(signal.SIGINT, _sig); signal.signal(signal.SIGTERM, _sig)
    t0=time.time(); final=root/DIAG_REL
    if final.exists():
        obj=C.read_json(final); C.verify_self_hash(obj,"diagnostic_payload_sha256")
        if obj.get("status")=="PASS":
            print("ATTEMPT5 XAI v1.1.7.1 FIXED-CONTEXT BRIDGE DIAGNOSTIC: REUSE PASS")
            print(final); print("payload_sha256:",obj["diagnostic_payload_sha256"]); print("classification:",obj["classification"])
            return 0

    amend=C.verify_consolidated_amendment(root)
    C.load_verified_preflight(root); C.verify_historical_reproduction_diagnostics(root)
    if C.scientific_primary_outputs_present(root):
        raise C.XAIError("Scientific XAI outputs already present; pre-main diagnostic must run before primary XAI")

    state=_load_partial(root, amend["amendment_payload_sha256"])
    if state is None:
        state={
            "stage":STAGE,"version":VERSION,"status":"RUNNING",
            "created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
            "parent_amendment_payload_sha256":amend["amendment_payload_sha256"],
            "scientific_xai_outputs_written":False,"protected_benchmark_accessed":False,
            "scientific_diagnostic_semantics":"IDENTICAL_TO_v1.1.7__ENGINEERING_RESUME_ONLY",
            "steps":{},
        }
        _checkpoint(root,state)
        resumed=False
    else:
        state["status"]="RUNNING"; _checkpoint(root,state); resumed=True

    print("="*120)
    print("ATTEMPT5 XAI v1.1.7.1 PRE-MAIN RESUMABLE FIXED-CONTEXT BRIDGE DIAGNOSTIC", flush=True)
    print("Scientific semantics: unchanged from v1.1.7 | Engineering change: true restart/resume only", flush=True)
    print("Scientific XAI outputs: FALSE | Protected access: FALSE", flush=True)
    if resumed:
        done=[k for k,v in state.get("steps",{}).items() if isinstance(v,dict) and v.get("status") in {"PASS","PASS_CHARACTERIZED","COMPLETE"}]
        print("RESUME MODE: verified checkpoint loaded | reusable blocks:", ", ".join(done) if done else "none", flush=True)
    print("="*120, flush=True)

    # The model object itself is intentionally reconstructed after every process restart rather than pickled.
    # Expensive completed prediction blocks below are hash-cached and reused.
    print("[1/6] Reconstruct historical T4 seed=101 fold=1 (required once per process start) ...", flush=True)
    bio,bundle,env,ck=C.load_bio_historical(root)
    seed=101; fold=1; outer=StratifiedKFold(5,shuffle=True,random_state=seed)
    tr,va=list(outer.split(np.zeros(len(bundle.y)),bundle.y))[fold-1]
    tr=np.asarray(tr,int); va=np.asarray(va,int)
    full_view,model,p_full,ref_full,threshold,threshold_hex,fitmeta=C.fit_historical_fold_model(bio,bundle,ck,root,seed,fold,tr,va)
    state["steps"]["historical_reconstruction"]={"status":"PASS","meta":fitmeta,"note":"model reconstructed each process start; not pickled"}
    _checkpoint(root,state)
    print(f"      PASS | historical max|Δp|={fitmeta['max_abs_probability_delta']:.9g} | {_elapsed(t0)}", flush=True)
    if _safe_stop(root,state): return 130

    rows=_primary_rows(root,va); pos={int(r):i for i,r in enumerate(va)}; loc=np.asarray([pos[int(r)] for r in rows],int)
    xctx=np.asarray(full_view.val[loc],np.float32); official_current=np.asarray(p_full[loc],float)
    cache_dir=root/CACHE_REL; cache_dir.mkdir(parents=True,exist_ok=True)

    print("[2/6] Fixed primary-XAI context vs official full-fold baseline ...", flush=True)
    s2=state["steps"].get("fixed_context_bridge",{})
    reuse2=False
    if s2.get("status")=="PASS" and s2.get("cache"):
        z=_load_cache(root,s2["cache"]); p_ctx=np.asarray(z["p_ctx"],float); official=np.asarray(z["official"],float); cache_rows=np.asarray(z["rows"],int)
        if np.array_equal(cache_rows,rows) and np.array_equal(official,official_current):
            reuse2=True; print("      REUSE PASS | verified hashed prediction cache", flush=True)
        else:
            print("      cache context differs from current deterministic reconstruction; recomputing step 2", flush=True)
    if not reuse2:
        p_ctx=C.predict_intact(model,xctx); official=official_current
        d=np.abs(p_ctx-official); agree,total,mismatch=_decision_agreement(p_ctx,official,threshold)
        rho=float(spearmanr(p_ctx,official).statistic) if len(rows)>2 else 1.0
        cp=cache_dir/"step2_fixed_context.npz"; _atomic_npz(cp,p_ctx=np.asarray(p_ctx,float),official=np.asarray(official,float),rows=rows)
        s2={"status":"PASS" if mismatch==0 else "FAIL","xai_rows":int(len(rows)),"max_abs_probability_delta":float(d.max()),"mean_abs_probability_delta":float(d.mean()),"median_abs_probability_delta":float(np.median(d)),"spearman_probability_rank":rho,"d1_agreement_n":agree,"d1_total_n":total,"d1_mismatch_n":mismatch,"threshold_full_precision":float(threshold),"threshold_hex":str(threshold_hex),"official_context":"intact full outer-validation fold","xai_context":"all frozen primary-XAI rows belonging to the fold, sorted by row_index","cache":_cache_ref(root,cp)}
        state["steps"]["fixed_context_bridge"]=s2; _checkpoint(root,state)
    d=np.abs(p_ctx-official); agree,total,mismatch=_decision_agreement(p_ctx,official,threshold); rho=float(spearmanr(p_ctx,official).statistic) if len(rows)>2 else 1.0
    print(f"      {'REUSED' if reuse2 else 'PASS'} | max|Δp|={d.max():.9g} | D1 agreement={agree}/{total} | Spearman={rho:.9f} | {_elapsed(t0)}", flush=True)
    if _safe_stop(root,state): return 130

    print("[3/6] Exact same fixed-context repeatability ...", flush=True)
    s3=state["steps"].get("fixed_context_repeat",{})
    if s3.get("status") in {"PASS","WARN"}:
        repeat_delta=float(s3["max_abs_delta"]); print(f"      REUSE {s3['status']} | repeat max|Δp|={repeat_delta:.9g}",flush=True)
    else:
        p_ctx2=C.predict_intact(model,xctx); repeat_delta=float(np.max(np.abs(p_ctx2-p_ctx)))
        state["steps"]["fixed_context_repeat"]={"status":"PASS" if repeat_delta==0.0 else "WARN","max_abs_delta":repeat_delta}; _checkpoint(root,state)
        print(f"      max|Δp|={repeat_delta:.9g} | {_elapsed(t0)}",flush=True)
    if _safe_stop(root,state): return 130

    # deterministic probes
    probes=[]
    for lab in (1,0):
        for r in rows:
            if int(bundle.y[int(r)])==lab: probes.append(int(r)); break
    for r in rows:
        if len(probes)>=8: break
        if int(r) not in probes: probes.append(int(r))
    probes=np.asarray(probes[:8],int); row_index_in_ctx={int(r):i for i,r in enumerate(rows)}; ploc=np.asarray([row_index_in_ctx[int(r)] for r in probes],int); xp=xctx[ploc]

    print("[4/6] Characterize subset/order/singleton context sensitivity on 8 deterministic probes ...", flush=True)
    s4=state["steps"].get("probe_context_characterization",{})
    cp4=cache_dir/"step4_probe_context.npz"
    cpp=cache_dir/"step4_probe_context_progress.npz"
    pp=prev=ps=None
    if s4.get("status")=="PASS_CHARACTERIZED" and s4.get("cache"):
        z=_load_cache(root,s4["cache"])
        if np.array_equal(np.asarray(z["probes"],int),probes):
            pp=np.asarray(z["pp"],float); prev=np.asarray(z["prev"],float); ps=np.asarray(z["ps"],float)
            print("      REUSE PASS_CHARACTERIZED | verified hashed probe cache",flush=True)
    if pp is None:
        prog=state["steps"].get("probe_context_progress",{})
        ps_list=[]
        if prog.get("status")=="RUNNING" and prog.get("cache"):
            z=_load_cache(root,prog["cache"])
            if np.array_equal(np.asarray(z["probes"],int),probes):
                pp=np.asarray(z["pp"],float); prev=np.asarray(z["prev"],float); ps_list=np.asarray(z["ps_done"],float).tolist()
                print(f"      RESUME probe block | subset/reverse cached | singletons {len(ps_list)}/{len(xp)} already complete",flush=True)
        if pp is None:
            pp=C.predict_intact(model,xp)
            prev=C.predict_intact(model,xp[::-1])[::-1]
            _atomic_npz(cpp,probes=probes,pp=np.asarray(pp,float),prev=np.asarray(prev,float),ps_done=np.asarray([],float))
            state["steps"]["probe_context_progress"]={"status":"RUNNING","completed_singletons":0,"total_singletons":int(len(xp)),"cache":_cache_ref(root,cpp)}; _checkpoint(root,state)
            print(f"      subset + reversed-order predictions complete | {_elapsed(t0)}",flush=True)
            if _safe_stop(root,state): return 130
        for i in range(len(ps_list),len(xp)):
            ps_list.append(float(C.predict_intact(model,xp[i:i+1])[0]))
            _atomic_npz(cpp,probes=probes,pp=np.asarray(pp,float),prev=np.asarray(prev,float),ps_done=np.asarray(ps_list,float))
            state["steps"]["probe_context_progress"]={"status":"RUNNING","completed_singletons":i+1,"total_singletons":int(len(xp)),"cache":_cache_ref(root,cpp)}; _checkpoint(root,state)
            print(f"      singleton {i+1}/{len(xp)} complete | checkpoint saved | {_elapsed(t0)}",flush=True)
            if _safe_stop(root,state): return 130
        ps=np.asarray(ps_list,float)
        _atomic_npz(cp4,probes=probes,pp=np.asarray(pp,float),prev=np.asarray(prev,float),ps=ps)
        s4={"status":"PASS_CHARACTERIZED","probe_rows":probes.tolist(),"fixed_context_vs_probe_subset_max_abs_delta":float(np.max(np.abs(p_ctx[ploc]-pp))),"probe_subset_vs_reversed_max_abs_delta":float(np.max(np.abs(pp-prev))),"probe_subset_vs_singletons_max_abs_delta":float(np.max(np.abs(pp-ps))),"cache":_cache_ref(root,cp4)}
        state["steps"].pop("probe_context_progress",None); state["steps"]["probe_context_characterization"]=s4; _checkpoint(root,state)
    print("      characterized | " f"context→subset={s4['fixed_context_vs_probe_subset_max_abs_delta']:.9g}, order={s4['probe_subset_vs_reversed_max_abs_delta']:.9g}, subset→singleton={s4['probe_subset_vs_singletons_max_abs_delta']:.9g} | {_elapsed(t0)}",flush=True)
    if _safe_stop(root,state): return 130

    print("[5/6] Actual intervention-effect bridge: one RichRep family + ESM2 ...", flush=True)
    groups=C.local_group_columns(full_view.selected); candidates=[gn for gn in C.GROUP_NAMES if gn!="ESM2" and len(groups[gn])]
    if not candidates: raise C.XAIError("No retained RichRep family in diagnostic fold")
    rich_name="CTDD" if "CTDD" in candidates else candidates[0]
    row_to_full={int(r):int(pos[int(r)]) for r in rows}; full_primary_loc=np.asarray([row_to_full[int(r)] for r in rows],int); probe_full_loc=np.asarray([row_to_full[int(r)] for r in probes],int)
    checks={}
    for gn in (rich_name,"ESM2"):
        key=f"intervention_family__{gn}"; prior=state["steps"].get(key,{})
        if prior.get("status")=="COMPLETE":
            checks[gn]=prior["result"]; print(f"      {gn}: REUSE COMPLETE | effect-sign={checks[gn]['effect_sign_agreement_n']}/{checks[gn]['effect_sign_total_n']} | max effect Δ={checks[gn]['effect_max_abs_difference']:.9g}",flush=True); continue
        cols=groups[gn]
        if len(cols)==0: raise C.XAIError(f"Diagnostic family {gn} has no selected MI700 features")
        # Compact intervention. Save it before the expensive full-context call so a power loss after this point can reuse it.
        compact_cache=cache_dir/f"step5_{gn}_compact.npz"; compact_ref=prior.get("compact_cache")
        if compact_ref:
            z=_load_cache(root,compact_ref); p_ctx_mut1=np.asarray(z["p_ctx_mut1"],float); repeat_mut=float(z["repeat_mut"]); print(f"      {gn}: reuse compact intervention cache",flush=True)
        else:
            xm_ctx=np.array(xctx,copy=True); xm_ctx[:,cols]=0.0
            p_ctx_mut1=C.predict_intact(model,xm_ctx); p_ctx_mut2=C.predict_intact(model,xm_ctx); repeat_mut=float(np.max(np.abs(p_ctx_mut2-p_ctx_mut1)))
            _atomic_npz(compact_cache,p_ctx_mut1=np.asarray(p_ctx_mut1,float),repeat_mut=np.asarray(repeat_mut,float))
            prior={"status":"COMPACT_COMPLETE","compact_cache":_cache_ref(root,compact_cache)}; state["steps"][key]=prior; _checkpoint(root,state)
            print(f"      {gn}: compact intervention complete | repeat={repeat_mut:.9g} | {_elapsed(t0)}",flush=True)
            if _safe_stop(root,state): return 130
        xm_full=np.array(full_view.val,copy=True); xm_full[np.ix_(full_primary_loc,cols)]=0.0; p_full_mut=C.predict_intact(model,xm_full)
        eff_ctx=np.asarray(p_ctx[ploc]-p_ctx_mut1[ploc],float); eff_full=np.asarray(p_full[probe_full_loc]-p_full_mut[probe_full_loc],float)
        sign_agree=int(np.sum(np.sign(eff_ctx)==np.sign(eff_full)))
        result={"selected_features":int(len(cols)),"same_fixed_context_intervention_repeat_max_abs_delta":repeat_mut,"effect_sign_agreement_n":sign_agree,"effect_sign_total_n":int(len(probes)),"full_context_effects":eff_full.tolist(),"compact_context_effects":eff_ctx.tolist(),"effect_max_abs_difference":float(np.max(np.abs(eff_ctx-eff_full)))}
        state["steps"][key]={"status":"COMPLETE","result":result}; _checkpoint(root,state); checks[gn]=result
        print(f"      {gn}: COMPLETE | repeat={repeat_mut:.9g} | effect-sign={sign_agree}/{len(probes)} | max effect Δ={np.max(np.abs(eff_ctx-eff_full)):.9g} | {_elapsed(t0)}",flush=True)
        if _safe_stop(root,state): return 130

    full_effects=np.asarray([x for gn in (rich_name,"ESM2") for x in checks[gn]["full_context_effects"]],float)
    compact_effects=np.asarray([x for gn in (rich_name,"ESM2") for x in checks[gn]["compact_context_effects"]],float)
    if np.all(full_effects==full_effects[0]) or np.all(compact_effects==compact_effects[0]): effect_rho=1.0 if np.array_equal(full_effects,compact_effects) else 0.0
    else: effect_rho=float(spearmanr(full_effects,compact_effects).statistic)
    total_sign_agree=int(sum(v["effect_sign_agreement_n"] for v in checks.values())); total_effects=int(sum(v["effect_sign_total_n"] for v in checks.values()))
    state["steps"]["intervention_effect_bridge"]={"status":"PASS_CHARACTERIZED","families":checks,"aggregate_effect_sign_agreement_n":total_sign_agree,"aggregate_effect_sign_total_n":total_effects,"aggregate_effect_spearman":effect_rho,"compact_route_predeclared_requirements":{"exact_d1_concordance":True,"same_context_repeat_exact":True,"intervention_repeat_exact":True,"probe_effect_sign_agreement_fraction":1.0,"probe_effect_spearman_min":0.90}}
    _checkpoint(root,state)
    print(f"      aggregate effect-sign={total_sign_agree}/{total_effects} | effect Spearman={effect_rho:.6f} | {_elapsed(t0)}",flush=True)
    if _safe_stop(root,state): return 130

    print("[6/6] Lock pre-main execution route (no post-result tolerance changes) ...", flush=True)
    repeats_exact=(repeat_delta==0.0 and all(v["same_fixed_context_intervention_repeat_max_abs_delta"]==0.0 for v in checks.values()))
    compact_eligible=(mismatch==0 and repeats_exact and total_sign_agree==total_effects and np.isfinite(effect_rho) and effect_rho>=0.90)
    classification="COMPACT_FIXED_CONTEXT_ELIGIBLE" if compact_eligible else "OFFICIAL_FULL_FOLD_CONTEXT_REQUIRED"
    chosen_context=("fixed fold-specific primary-XAI cohort; sorted row order; baseline and every perturbation evaluated in that same declared context" if compact_eligible else "official intact full outer-validation fold; original row order and size preserved for baseline and perturbation calls")
    state.update({"status":"PASS","classification":classification,"execution_contract":{"official_prediction_context":"intact full outer-validation fold","primary_xai_value_function_context":chosen_context,"compact_context_eligible":bool(compact_eligible),"compact_context_probability_invariance_required":False,"compact_context_exact_d1_decision_concordance_required":True,"compact_context_effect_direction_and_rank_bridge_required":True,"fallback_if_compact_not_eligible":"use official full-fold context; do not loosen a tolerance","context_drift_reported_not_hidden":True,"causal_claims_allowed":False},"elapsed_seconds":float(time.time()-t0)})
    state.pop("checkpoint_payload_sha256",None); state["diagnostic_payload_sha256"]=C.canonical_hash(state); _atomic_json(final,state)
    try: (root/PARTIAL_REL).unlink(missing_ok=True)
    except Exception: pass
    try: del model
    except Exception: pass
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception: pass
    print("="*120); print("ATTEMPT5 XAI v1.1.7.1 FIXED-CONTEXT BRIDGE DIAGNOSTIC: PASS")
    print("Classification                    :",classification)
    print(f"Primary-XAI rows in fold          : {len(rows)}")
    print(f"Official↔fixed-context max |Δp|   : {d.max():.9g} (reported; no post-hoc tolerance)")
    print(f"Exact D1 decision concordance     : {agree}/{total}")
    print(f"Same-context repeat max |Δp|      : {repeat_delta:.9g}")
    print(f"Probe effect sign agreement       : {total_sign_agree}/{total_effects}")
    print(f"Probe effect Spearman             : {effect_rho:.6f}")
    print("Scientific XAI outputs written    : FALSE"); print("Protected benchmark accessed      : FALSE")
    print(final); print("payload_sha256:",state["diagnostic_payload_sha256"])
    print("Next: run 207_attempt5_xai_literature_protocol_lock_v1_1_7_1.py")
    return 0

if __name__=="__main__": raise SystemExit(main())
