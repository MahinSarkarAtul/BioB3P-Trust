#!/usr/bin/env python3
from __future__ import annotations

import hashlib, importlib.util, json, math, os, sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

STAGE="attempt5_xai_faithfulness_v1_1"
VERSION="1.1.1"
ROOT_DEFAULT=Path.home()/"BioB3P_Trust"
SEEDS=[101,202,303,404,505]
HISTORICAL_SEEDS={101,202,303}
N_OUTER=5
EXPECTED_ROWS=7121; EXPECTED_POS=341; EXPECTED_NEG=6780; EXPECTED_FUSION_DIM=2121
TARGET_PRIOR=0.50
EXPECTED_THRESHOLD=0.050780270248651505
EXPECTED_THRESHOLD_HEX="0x1.9ffdf20000000p-5"
EXPECTED_V26_SHA="0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a"
BASELINE_PROB_TOL=0.005
BOOT_REPS=10000; BOOT_SEED=20260901
PRIMARY_N_POS=341; PRIMARY_N_NEG=341
DONOR_N_POS=68; DONOR_N_NEG=68
SHAPLEY_N_POS=32; SHAPLEY_N_NEG=32
DONOR_REPS=4; RANDOM_REPS=4; SHAPLEY_PATHS=32; SHAPLEY_HALF_PATHS=16

BIO_COMMON_REL=Path("code/attempt5_biofusion_common_v1_2.py")
DEPLOY_COMMON_REL=Path("code/attempt5_deployment_challenge_common_v1.py")
FINAL_COMMON_REL=Path("code/attempt5_final_protected_common_v1.py")
CLOSURE_LOCK_REL=Path("locks/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json")
CLOSURE_AUDIT_REL=Path("audits/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_AUDIT_v1.0.json")
FINAL_LOCK_REL=Path("locks/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json")
TARGET_LOCK_REL=Path("locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json")
TARGET_AUDIT_REL=Path("audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json")
TARGET_PAIRED_REL=Path("results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv")
T4_OOF_REL=Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv")
SIM_SUPPORT_REL=Path("results/attempt5_similarity_stratified_robustness_v1/SIMILARITY_SUPPORT_OOF.csv")
RICH_NAMES_REL=Path("cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json")
RICH_MATRIX_REL=Path("cache/stage4b1_richrep_v1_1/RICHREP_841_RAW_FLOAT64.npy")
ESM_MATRIX_REL=Path("cache/stage4b3b_esm650_v1/ESM2_650M_MASKED_SUM_1280_FLOAT32.npy")
FUSION_NAMES_REL=Path("cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json")
FUSION_REPORT_REL=Path("audits/stage4b3b_fusion2121_v1/STAGE4B3B_FUSION2121_INTEGRITY_REPORT.json")
FUSION_BUILDER_REL=Path("code/26_stage4b3b_build_raw_fusion_v1.py")
MANIFEST_REL=Path("cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv")
PROTECTED_PRED_REL=Path("results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_FROZEN_PREDICTIONS.csv")
PROTECTED_FUSION_REL=Path("results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_FUSION2121_FLOAT32.npy")
PROTECTED_METRICS_REL=Path("results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_METRICS.json")

LOCK_REL=Path(f"locks/{STAGE}/ATTEMPT5_XAI_PROTOCOL_LOCK_v1.1.json")
AUDIT_REL=Path(f"audits/{STAGE}"); INPUT_REL=Path(f"inputs/{STAGE}"); RESULT_REL=Path(f"results/{STAGE}"); REPORT_REL=Path(f"reports/{STAGE}")
PRIMARY_COHORT_REL=INPUT_REL/"XAI_PRIMARY_CROSSFITTED_COHORT.csv"
DONOR_COHORT_REL=INPUT_REL/"XAI_DONOR_ROBUSTNESS_COHORT.csv"
SHAPLEY_COHORT_REL=INPUT_REL/"XAI_SHAPLEY_AUDIT_COHORT.csv"
GROUP_MAP_REL=INPUT_REL/"XAI_FEATURE_GROUP_MAP.csv"
PRIMARY_FOLD_DIR=RESULT_REL/"primary_crossfitted/folds"
PRIMARY_ATTR_REL=RESULT_REL/"primary_crossfitted/XAI_FAMILY_ATTRIBUTIONS_OOF.csv"
PRIMARY_SUPER_REL=RESULT_REL/"primary_crossfitted/XAI_SUPERGROUP_EXACT_SHAPLEY_OOF.csv"
PRIMARY_FAITH_REL=RESULT_REL/"primary_crossfitted/XAI_CENTERED_FAITHFULNESS_OOF.csv"
PRIMARY_DONOR_REL=RESULT_REL/"primary_crossfitted/XAI_DONOR_SINGLE_GROUP_OOF.csv"
PRIMARY_DONOR_FAITH_REL=RESULT_REL/"primary_crossfitted/XAI_DONOR_FAITHFULNESS_OOF.csv"
PRIMARY_SHAP_REL=RESULT_REL/"primary_crossfitted/XAI_PERMUTATION_SHAPLEY_OOF.csv"
PRIMARY_Q1_REL=REPORT_REL/"ATTEMPT5_XAI_PRIMARY_Q1_CLOSURE_v1.1.json"
PRIMARY_FREEZE_REL=Path(f"locks/{STAGE}/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.json")
PROTECTED_ATTR_REL=RESULT_REL/"protected_confirmatory/XAI_PROTECTED_FAMILY_ATTRIBUTIONS.csv"
PROTECTED_SUPER_REL=RESULT_REL/"protected_confirmatory/XAI_PROTECTED_SUPERGROUP_EXACT_SHAPLEY.csv"
PROTECTED_FAITH_REL=RESULT_REL/"protected_confirmatory/XAI_PROTECTED_ENSEMBLE_FAITHFULNESS.csv"
PROTECTED_SEED_ATTR_REL=RESULT_REL/"protected_confirmatory/XAI_PROTECTED_SEED_FAMILY_ATTRIBUTIONS.csv"
PROTECTED_AUDIT_REL=AUDIT_REL/"ATTEMPT5_XAI_PROTECTED_CONFIRMATORY_AUDIT_v1.1.json"
FINAL_Q1_REL=REPORT_REL/"ATTEMPT5_XAI_FINAL_Q1_CLOSURE_v1.1.json"

_GROUP_SPECS=[("AAC",20),("DPC",400),("CTDC",39),("CTDT",39),("CTDD",195),("PAAC",23),("QSOrder",46),("APAAC",26),("GAAC",5),("Moran",24),("Geary",24)]
GROUPS=[]; _c=0
for _n,_d in _GROUP_SPECS:
    GROUPS.append({"name":_n,"start":_c,"stop":_c+_d,"available_dim":_d,"supergroup":"RichRep"}); _c+=_d
assert _c==841
GROUPS.append({"name":"ESM2","start":841,"stop":2121,"available_dim":1280,"supergroup":"ESM2"})
GROUP_NAMES=[g["name"] for g in GROUPS]
SUPERGROUPS=[{"name":"RichRep","start":0,"stop":841,"available_dim":841},{"name":"ESM2","start":841,"stop":2121,"available_dim":1280}]

class XAIError(RuntimeError): pass

def sha256_file(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()

def sha256_text(s:str)->str: return hashlib.sha256(s.encode()).hexdigest()
def canonical_hash(o:Any)->str: return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False,default=str).encode()).hexdigest()
def require(p:Path,label="file")->Path:
    if not p.is_file(): raise FileNotFoundError(f"Missing {label}: {p}")
    return p
def read_json(p:Path)->dict: return json.loads(require(p).read_text())
def verify_self_hash(o:dict,key:str)->str:
    if key not in o: raise XAIError(f"Missing self hash {key}")
    stored=str(o[key]); cp=dict(o); cp.pop(key,None); got=canonical_hash(cp)
    if got!=stored: raise XAIError(f"Self-hash mismatch {key}: {stored} != {got}")
    return got

def atomic_json(p:Path,o:Any):
    p.parent.mkdir(parents=True,exist_ok=True); raw=json.dumps(o,indent=2,sort_keys=True,allow_nan=False,default=str)+"\n"
    if p.exists():
        if p.read_text()==raw:return
        raise XAIError(f"Refusing to overwrite non-identical final artifact: {p}")
    t=p.with_name(p.name+f".tmp.{os.getpid()}"); t.write_text(raw); os.replace(t,p)

def atomic_csv(p:Path,df:pd.DataFrame):
    p.parent.mkdir(parents=True,exist_ok=True); raw=df.to_csv(index=False,float_format="%.17g",lineterminator="\n")
    if p.exists():
        if p.read_text()==raw:return
        raise XAIError(f"Refusing to overwrite non-identical final artifact: {p}")
    t=p.with_name(p.name+f".tmp.{os.getpid()}"); t.write_text(raw); os.replace(t,p)

def atomic_text(p:Path,raw:str):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_text()==raw:return
        raise XAIError(f"Refusing to overwrite non-identical final artifact: {p}")
    t=p.with_name(p.name+f".tmp.{os.getpid()}"); t.write_text(raw); os.replace(t,p)

def logit(p):
    p=np.clip(np.asarray(p,float),1e-12,1-1e-12); return np.log(p)-np.log1p(-p)
def stable_hash_rank(value:str,salt:str)->str:return sha256_text(f"{salt}|{value}")
def stable_int(*parts,mod=2**32-1)->int:return int(sha256_text("|".join(map(str,parts)))[:16],16)%mod

def select_hash_cohort(m:pd.DataFrame,n_pos:int,n_neg:int,salt:str)->pd.DataFrame:
    z=m.copy(); z["_rank"]=[stable_hash_rank(f"{int(r.row_index)}|{r.row_id}|{r.sequence_sha256}",salt) for r in z.itertuples(index=False)]
    p=z[z.label.astype(int)==1].sort_values(["_rank","row_index"]).head(n_pos); n=z[z.label.astype(int)==0].sort_values(["_rank","row_index"]).head(n_neg)
    out=pd.concat([p,n],ignore_index=True).drop(columns="_rank").sort_values("row_index").reset_index(drop=True)
    if len(out)!=n_pos+n_neg or int(out.label.sum())!=n_pos: raise XAIError("Hash cohort construction failed")
    return out

def local_group_columns(selected_global:np.ndarray)->dict[str,np.ndarray]:
    s=np.asarray(selected_global,int); d={}
    for g in GROUPS:d[g["name"]]=np.flatnonzero((s>=g["start"])&(s<g["stop"])).astype(int)
    if sum(map(len,d.values()))!=len(s):raise XAIError("Family mapping failed")
    return d

def local_supergroup_columns(selected_global:np.ndarray)->dict[str,np.ndarray]:
    s=np.asarray(selected_global,int); return {g["name"]:np.flatnonzero((s>=g["start"])&(s<g["stop"])).astype(int) for g in SUPERGROUPS}

def group_map_table(fusion_names:list[str])->pd.DataFrame:
    if len(fusion_names)!=2121:raise XAIError("Fusion name dimension drift")
    rows=[]
    for g in GROUPS:
        rows.append({"group":g["name"],"supergroup":g["supergroup"],"global_start_zero_based":g["start"],"global_stop_exclusive":g["stop"],"available_dimensions":g["available_dim"],"first_feature_name":str(fusion_names[g["start"]]),"last_feature_name":str(fusion_names[g["stop"]-1])})
    return pd.DataFrame(rows)

def _compare_float32_blocks(a,b,label:str,chunk:int=512):
    if a.shape!=b.shape:raise XAIError(f"{label} shape mismatch: {a.shape} != {b.shape}")
    max_abs=0.0
    for s in range(0,a.shape[0],chunk):
        e=min(a.shape[0],s+chunk)
        xa=np.asarray(a[s:e],dtype=np.float32); xb=np.asarray(b[s:e],dtype=np.float32)
        if not np.array_equal(np.isnan(xa),np.isnan(xb)):
            raise XAIError(f"{label} NaN-mask mismatch rows {s}:{e}")
        fa=np.nan_to_num(xa,nan=0.0,posinf=np.inf,neginf=-np.inf)
        fb=np.nan_to_num(xb,nan=0.0,posinf=np.inf,neginf=-np.inf)
        if not np.array_equal(fa,fb):
            finite=np.isfinite(fa)&np.isfinite(fb)
            if finite.any():max_abs=max(max_abs,float(np.max(np.abs(fa[finite]-fb[finite]))))
            raise XAIError(f"{label} numeric mismatch rows {s}:{e}; max finite |delta|={max_abs:.9g}")
    return max_abs

def verify_feature_semantics(root:Path,bundle)->pd.DataFrame:
    raw=read_json(root/RICH_NAMES_REL)
    rich=raw.get("feature_names",raw.get("names")) if isinstance(raw,dict) else raw
    if not isinstance(rich,list) or len(rich)!=841 or len(set(map(str,rich)))!=841:
        raise XAIError("Authoritative RichRep feature names invalid")
    rich=[str(x) for x in rich]

    fn=read_json(root/FUSION_NAMES_REL)
    official=fn.get("feature_names") if isinstance(fn,dict) else None
    expected=[f"RichRep::{x}" for x in rich]+[f"ESM2_650M_MASKED_SUM::dim_{i:04d}" for i in range(1280)]
    if not isinstance(official,list) or len(official)!=2121 or len(set(map(str,official)))!=2121:
        raise XAIError("Authoritative Fusion2121 feature-name file invalid")
    official=[str(x) for x in official]
    if official!=expected:
        raise XAIError("Authoritative Fusion2121 names no longer match the frozen builder convention")
    if len(bundle.fusion_names)!=2121 or list(map(str,bundle.fusion_names))!=official:
        raise XAIError(f"BioFusion loader feature names drift from authoritative Fusion2121 names; source={getattr(bundle,'fusion_names_source','UNKNOWN')}")

    report=read_json(root/FUSION_REPORT_REL)
    fused=report.get("fused",{}) if isinstance(report,dict) else {}
    if report.get("status")!="PASS" or report.get("rows")!=EXPECTED_ROWS:
        raise XAIError("Stage4B3B Fusion2121 integrity report is not authoritative PASS")
    if fused.get("shape")!=[EXPECTED_ROWS,EXPECTED_FUSION_DIM] or fused.get("dtype")!="float32":
        raise XAIError("Stage4B3B Fusion2121 report shape/dtype drift")
    if fused.get("feature_names")!=str(FUSION_NAMES_REL):
        raise XAIError("Stage4B3B Fusion2121 report no longer points to the authoritative feature-name artifact")

    rich_matrix=np.load(require(root/RICH_MATRIX_REL,"RichRep matrix"),mmap_mode="r",allow_pickle=False)
    esm_matrix=np.load(require(root/ESM_MATRIX_REL,"ESM2-650M matrix"),mmap_mode="r",allow_pickle=False)
    fusion=bundle.X_fusion
    if rich_matrix.shape!=(EXPECTED_ROWS,841) or esm_matrix.shape!=(EXPECTED_ROWS,1280) or fusion.shape!=(EXPECTED_ROWS,EXPECTED_FUSION_DIM):
        raise XAIError("Fusion semantic source matrix shape drift")
    _compare_float32_blocks(fusion[:,:841],rich_matrix,"Fusion[:841] vs RichRep841")
    _compare_float32_blocks(fusion[:,841:],esm_matrix,"Fusion[841:] vs ESM2-650M1280")

    fmap=group_map_table(official)
    fmap.attrs["semantic_checks"]={
        "richrep_name_encoding":"RichRep::<authoritative RichRep name>",
        "esm2_name_encoding":"ESM2_650M_MASKED_SUM::dim_0000..1279",
        "fusion_name_count":2121,
        "fusion_name_uniqueness":2121,
        "first_841_numeric_identity_after_float32_cast":True,
        "last_1280_numeric_identity_float32":True,
        "fusion_loader_name_source":str(getattr(bundle,"fusion_names_source","UNKNOWN")),
        "stage4b3b_integrity_report_status":"PASS",
    }
    return fmap

def import_project_module(path:Path,name:str):
    spec=importlib.util.spec_from_file_location(name,require(path,name));
    if spec is None or spec.loader is None:raise XAIError(f"Cannot import {path}")
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def load_closure(root:Path)->dict:
    o=read_json(root/CLOSURE_LOCK_REL); verify_self_hash(o,"lock_payload_sha256")
    if o.get("status")!="PREDICTIVE_TUNING_CLOSED_PERMANENTLY_FOR_CURRENT_PAPER":raise XAIError("Predictive tuning closure not authoritative")
    xb=o.get("xai_boundary",{})
    needed=["xai_is_next_scientific_stage","xai_must_not_change_model","xai_must_not_change_features","xai_must_not_change_threshold","xai_must_not_change_calibration","xai_must_not_select_seed_or_ensemble_weight","xai_results_are_interpretive_not_model_selection"]
    if not all(xb.get(k) is True for k in needed):raise XAIError("XAI boundary guardrails missing")
    return o

def load_bio(root:Path):
    bio=import_project_module(root/BIO_COMMON_REL,"attempt5_biofusion_common_v1_2")
    bundle=bio.load_data(root,True); env=bio.check_env(); ck=bio.find_v26_checkpoint()
    if sha256_file(ck)!=EXPECTED_V26_SHA:raise XAIError("Frozen TabPFN V2.6 checkpoint drift")
    return bio,bundle,env,ck

def validate_similarity_support(root:Path)->pd.DataFrame:
    df=pd.read_csv(require(root/SIM_SUPPORT_REL,"similarity support")); req={"seed","outer_fold","row_index","row_id","label","support_similarity","similarity_stratum"}
    if req-set(df.columns):raise XAIError(f"Similarity support missing {sorted(req-set(df.columns))}")
    if len(df)!=35605 or df.duplicated(["seed","row_index"]).any():raise XAIError("Similarity support universe drift")
    if set(df.seed.astype(int))!=set(SEEDS):raise XAIError("Similarity support seed drift")
    return df

def state_paths(root:Path,seed:int,fold:int)->tuple[Path,Path]:
    stage="stage4b3c_tabpfn26_v1" if seed in HISTORICAL_SEEDS else "stage4b3d_t4_5seed_v1"
    base=root/f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}"
    return require(base/"T4_STATE.json"),require(base/"T4_STATE.npz")

def exact_d1_threshold(bio,bundle,root:Path,seed:int,fold:int,tr:np.ndarray)->tuple[float,str]:
    _,npz=state_paths(root,seed,fold)
    with np.load(npz,allow_pickle=False) as z:
        io=np.asarray(z["inner_oof"],float); done=np.asarray(z["inner_done"],np.int8)
    if io.shape!=(len(tr),) or not np.all(done==1):raise XAIError(f"Incomplete T4 inner state {seed}/{fold}")
    t,_=bio.target_threshold(bundle.y[tr],io,TARGET_PRIOR)
    row=bundle.phase1_paired[(bundle.phase1_paired.seed.astype(int)==seed)&(bundle.phase1_paired.outer_fold.astype(int)==fold)]
    if len(row)!=1 or not math.isclose(float(t),float(row.iloc[0]["D1_threshold"]),abs_tol=1e-12,rel_tol=0):raise XAIError("D1 threshold lineage drift")
    return float(t),float(t).hex()

def authoritative_t4_prob(bundle,seed:int,fold:int,rows:np.ndarray,require_full_fold:bool=False)->np.ndarray:
    q=bundle.t4_oof[(bundle.t4_oof.seed.astype(int)==seed)&(bundle.t4_oof.outer_fold.astype(int)==fold)].copy()
    if q.duplicated("row_index").any():raise XAIError("Authoritative T4 OOF duplicate row_index within fold")
    g=q.set_index(q.row_index.astype(int))
    requested=list(map(int,np.asarray(rows,int).tolist()))
    if len(requested)!=len(set(requested)):raise XAIError("Requested T4 OOF rows contain duplicates")
    if require_full_fold:
        if set(requested)!=set(map(int,g.index.tolist())):raise XAIError("Authoritative T4 OOF full-fold coverage drift")
    elif not set(requested).issubset(set(map(int,g.index.tolist()))):
        raise XAIError("Requested XAI rows are not a subset of the authoritative T4 outer fold")
    return np.asarray([float(g.loc[i,"probability"]) for i in requested],float)

def reconstruct_fold_model(bio,bundle,ck,root:Path,seed:int,fold:int,tr:np.ndarray,outer_va:np.ndarray,explain_rows:np.ndarray):
    outer_va=np.asarray(outer_va,dtype=int); explain_rows=np.asarray(explain_rows,dtype=int)
    if not set(map(int,explain_rows)).issubset(set(map(int,outer_va))):
        raise XAIError(f"XAI explanation rows escape outer validation fold seed={seed} fold={fold}")

    full_view=bio.fusion_view(bundle.X_fusion[tr],bundle.y[tr],bundle.X_fusion[outer_va],bundle.fusion_names,bio.stable_seed(seed,fold,7701),700)
    model_seed=bio.stable_seed(seed,fold,9901); mix_seed=bio.stable_seed(seed,fold,9902)
    bio.seed_all(model_seed); perm=np.random.default_rng(mix_seed).permutation(len(tr)); model,params=bio.build_tabpfn(ck,model_seed); model.fit(full_view.train[perm],bundle.y[tr][perm]); bio.verify_fitted_tabpfn(model)

    p_full=bio.predict_pos(model,full_view.val)
    ref_full=authoritative_t4_prob(bundle,seed,fold,outer_va,require_full_fold=True)
    delta=np.abs(p_full-ref_full)
    threshold,threshold_hex=exact_d1_threshold(bio,bundle,root,seed,fold,tr)
    hard_ref=(ref_full>=threshold).astype(np.int8); hard_rebuilt=(p_full>=threshold).astype(np.int8)
    if float(delta.max())>BASELINE_PROB_TOL:
        raise XAIError(f"Frozen T4 reproduction drift seed={seed} fold={fold}: max|delta p|={delta.max():.6g} > {BASELINE_PROB_TOL}")
    if not np.array_equal(hard_ref,hard_rebuilt):
        mismatch=int(np.sum(hard_ref!=hard_rebuilt))
        raise XAIError(f"Frozen D1 hard decisions not reproduced seed={seed} fold={fold}: {mismatch}/{len(outer_va)}")

    pos={int(r):i for i,r in enumerate(outer_va)}
    ix=np.asarray([pos[int(r)] for r in explain_rows],dtype=int)
    view=bio.View(full_view.train,full_view.val[ix],full_view.selected,full_view.names,full_view.kept)
    p=p_full[ix]; ref=ref_full[ix]
    return view,model,p,ref,threshold,threshold_hex,{
        "model_seed":int(model_seed),"mix_seed":int(mix_seed),
        "full_outer_fold_reproduction_n":int(len(outer_va)),
        "explained_rows_n":int(len(explain_rows)),
        "max_abs_probability_delta":float(delta.max()),
        "mean_abs_probability_delta":float(delta.mean()),
        "hard_decision_agreement_n":int(len(outer_va)),
        "params":{k:str(v) for k,v in params.items()}
    }

def xai_fold_output_paths(root:Path,seed:int,fold:int)->dict[str,Path]:
    d=root/PRIMARY_FOLD_DIR/f"seed_{seed:04d}/fold_{fold:02d}"
    return {"dir":d,"attrib":d/"FAMILY_ATTRIBUTIONS.csv","super":d/"SUPERGROUP_EXACT_SHAPLEY.csv","faith":d/"CENTERED_FAITHFULNESS.csv","donor":d/"DONOR_SINGLE_GROUP.csv","donor_faith":d/"DONOR_FAITHFULNESS.csv","shap":d/"PERMUTATION_SHAPLEY.csv","audit":d/"FOLD_XAI_AUDIT.json"}

def scientific_output_roots(root:Path)->list[Path]:return [root/RESULT_REL,root/REPORT_REL,root/AUDIT_REL]
def ensure_no_scientific_outputs_before_lock(root:Path):
    offenders=[]
    for d in scientific_output_roots(root):
        if d.exists():offenders += [p for p in d.rglob("*") if p.is_file()]
    if offenders:raise XAIError("Scientific XAI artifacts already exist before protocol lock. Refusing retrospective lock.\n"+"\n".join(str(x) for x in offenders[:30]))

def load_protocol(root:Path)->dict:
    o=read_json(require(root/LOCK_REL,"XAI protocol lock")); verify_self_hash(o,"lock_payload_sha256")
    if o.get("status")!="XAI_PROTOCOL_LOCKED_NO_MODEL_CHANGE":raise XAIError("XAI protocol status drift")
    for bucket in ("code_sha256","input_sha256","state_sha256"):
        for rel,wanted in o.get(bucket,{}).items():
            got=sha256_file(require(root/rel,rel))
            if got!=wanted:raise XAIError(f"Locked {bucket} artifact drift: {rel}\nlocked={wanted}\ncurrent={got}")
    return o

def pairwise_explanation_stability(mat:np.ndarray,topk=3)->dict:
    X=np.asarray(mat,float); sp=[]; co=[]; ja=[]
    if X.ndim!=2 or X.shape[0]<2:raise ValueError("Need >=2 explanation vectors")
    for a,b in combinations(range(X.shape[0]),2):
        xa,xb=X[a],X[b]; r=spearmanr(xa,xb).statistic; sp.append(0.0 if not np.isfinite(r) else float(r)); den=np.linalg.norm(xa)*np.linalg.norm(xb);co.append(float(np.dot(xa,xb)/den) if den else 1.0);ia=set(np.argsort(-xa,kind="mergesort")[:topk]);ib=set(np.argsort(-xb,kind="mergesort")[:topk]);ja.append(len(ia&ib)/len(ia|ib) if ia|ib else 1.0)
    return {"mean_pair_spearman":float(np.mean(sp)),"mean_pair_cosine":float(np.mean(co)),"mean_top3_jaccard":float(np.mean(ja))}

def explanation_entropy(v:np.ndarray)->tuple[float,float,float]:
    x=np.abs(np.asarray(v,float)); s=float(x.sum())
    if s<=0:return 1.0,float(len(x)),0.0
    q=x/s; h=-float(np.sum(q*np.log(np.clip(q,1e-15,1)))); return h/math.log(len(x)),float(math.exp(h)),float(np.sort(q)[-3:].sum())

def bootstrap_mean_ci(values,reps=BOOT_REPS,seed=BOOT_SEED):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    if len(x)==0:return (math.nan,math.nan,math.nan)
    rng=np.random.default_rng(seed); n=len(x); chunk=250; bs=np.empty(reps,float);pos=0
    while pos<reps:
        m=min(chunk,reps-pos); inds=rng.integers(0,n,size=(m,n));bs[pos:pos+m]=x[inds].mean(1);pos+=m
    return float(x.mean()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975))

def bootstrap_paired_diff_ci(a,b,reps=BOOT_REPS,seed=BOOT_SEED):
    d=np.asarray(a,float)-np.asarray(b,float);d=d[np.isfinite(d)]
    if len(d)==0:return (math.nan,math.nan,math.nan)
    return bootstrap_mean_ci(d,reps,seed)

def bootstrap_spearman_ci(x,y,reps=BOOT_REPS,seed=BOOT_SEED):
    x=np.asarray(x,float);y=np.asarray(y,float);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    obs=spearmanr(x,y).statistic
    if len(x)<4 or not np.isfinite(obs):return float(obs),math.nan,math.nan
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(reps):
        ii=rng.integers(0,len(x),len(x));r=spearmanr(x[ii],y[ii]).statistic
        if np.isfinite(r):vals.append(float(r))
    return float(obs),float(np.quantile(vals,.025)),float(np.quantile(vals,.975))


def bootstrap_binary_auc_ci(y,score,reps=BOOT_REPS,seed=BOOT_SEED):
    from sklearn.metrics import roc_auc_score
    y=np.asarray(y,int);score=np.asarray(score,float);ok=np.isfinite(score);y=y[ok];score=score[ok]
    if len(np.unique(y))!=2:return math.nan,math.nan,math.nan
    obs=float(roc_auc_score(y,score));rng=np.random.default_rng(seed);vals=[];n=len(y)
    for _ in range(reps):
        ii=rng.integers(0,n,n)
        if len(np.unique(y[ii]))==2:vals.append(float(roc_auc_score(y[ii],score[ii])))
    return obs,float(np.quantile(vals,.025)),float(np.quantile(vals,.975))

def holm_adjust(pvals):
    p=np.asarray(pvals,float);order=np.argsort(p);out=np.empty_like(p);run=0.;m=len(p)
    for rank,idx in enumerate(order):run=max(run,min(1.,(m-rank)*p[idx]));out[idx]=run
    return out

def configure_plot():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size":13,"axes.titlesize":16,"axes.titleweight":"bold","axes.labelsize":14,"axes.labelweight":"bold","xtick.labelsize":11,"ytick.labelsize":11,"legend.fontsize":11,"savefig.dpi":600,"pdf.fonttype":42,"ps.fonttype":42})
def save_fig(fig,stem:Path):
    stem.parent.mkdir(parents=True,exist_ok=True);targets=[stem.with_suffix(x) for x in (".png",".pdf",".svg")]
    existing=[p.exists() for p in targets]
    if any(existing):
        if not all(existing) or any(p.stat().st_size<1024 for p in targets):raise XAIError(f"Partial/corrupt final figure set exists: {stem}")
        return
    fig.tight_layout()
    for target in targets:
        tmp=target.with_name(target.stem+f".tmp.{os.getpid()}"+target.suffix)
        if target.suffix==".png":fig.savefig(tmp,dpi=600,bbox_inches="tight")
        elif target.suffix==".pdf":fig.savefig(tmp,bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
        else:fig.savefig(tmp,bbox_inches="tight",metadata={"Date":None})
        os.replace(tmp,target)

def write_latex(df:pd.DataFrame,path:Path,caption:str,label:str,columns:list[str]|None=None):
    z=df if columns is None else df[columns]; raw=z.to_latex(index=False,escape=True,float_format=lambda x:f"{x:.4f}",caption=caption,label=label,position="!htbp")
    atomic_text(path,raw)

def self_test():
    assert len(GROUPS)==12 and sum(g["available_dim"] for g in GROUPS)==2121
    assert float(EXPECTED_THRESHOLD).hex()==EXPECTED_THRESHOLD_HEX
    # Relevance semantics: large negative support is highly relevant, therefore LRF uses abs magnitude.
    v=np.array([10.,-9.,0.1]); assert np.argsort(np.abs(v))[0]==2 and np.argsort(v)[0]==1
    x=np.arange(12,dtype=float);st=pairwise_explanation_stability(np.vstack([x,x,x]));assert abs(st["mean_pair_cosine"]-1)<1e-12
    h,e,t=explanation_entropy(np.ones(12));assert abs(h-1)<1e-12 and e>11.9 and 0<t<1
    print("ATTEMPT5 XAI v1.1 COMMON SELF-TEST: PASS")
    print("Family groups                    : 12")
    print("Supergroups                      : RichRep / ESM2")
    print("Faithfulness semantics           : MoDSF / RandomMean / LRF (+ MOF diagnostic)")
    print("Primary XAI                      : development / cross-fitted")
    print("Protected XAI                    : confirmatory only after primary freeze")
    print("Predictive model change          : FORBIDDEN")

if __name__=="__main__":self_test()
