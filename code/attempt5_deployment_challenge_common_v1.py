#!/usr/bin/env python3
from __future__ import annotations

import argparse, hashlib, importlib.metadata as metadata, inspect, json, math, os, random, sys, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

STAGE = "attempt5_deployment_cpp_challenge_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

SEEDS = [101, 202, 303, 404, 505]
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_FUSION_DIM = 2121
TARGET_PRIOR = 0.50

EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_V26_SHA = "0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a"
EXPECTED_BIO_COMMON_SHA = "0b86bcd43662351cfa940f47ca1ffce6107239772d0b560e014ef49ef144d566"
EXPECTED_BIOFUSION_RUNNER_SHA = "b58ceee917a9944ee930482e1c2f4618dc9a4a33e75c7900b36c72c2aa286d37"
EXPECTED_BIOFUSION_LOCK_PAYLOAD = "f94a257cbeb5fa56c3bab3cd7b3dd33c2fe455bc4ba7c47ea7f9d0484c0dd94c"
EXPECTED_BIOFUSION_AUDIT_DECISION = "DO_NOT_PROMOTE_BIOFUSION700"

BIO_COMMON_REL = Path("code/attempt5_biofusion_common_v1_2.py")
BIOFUSION_RUNNER_REL = Path("code/65_attempt5_biofusion700_matched_v1_2_1.py")
BIOFUSION_LOCK_REL = Path("locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json")
BIOFUSION_AMEND_REL = Path("locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_TECHNICAL_AMENDMENT_v1.2.1.json")
BIOFUSION_CANARY_REL = Path("audits/attempt5_biofusion700_v1_2/ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json")
BIOFUSION_AUDIT_REL = Path("audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json")
BIOFUSION_RESULTS_REL = Path("results/attempt5_biofusion700_v1_2")

SIM_CACHE_REL = Path("cache/attempt5_similarity_stratified_robustness_v1/KMER23_TOP128_NEIGHBORS.npz")
SIM_CACHE_AUDIT_REL = Path("cache/attempt5_similarity_stratified_robustness_v1/ATTEMPT5_SIMILARITY_CACHE_AUDIT.json")

DEPLOY_LOCK_REL = Path(f"locks/{STAGE}/ATTEMPT5_DEPLOYMENT_POLICY_LOCK_v1.0.json")
DEPLOY_PREP_DIR = Path(f"results/{STAGE}/deployment_preprocessors")
DEPLOY_PREP_AUDIT_REL = Path(f"audits/{STAGE}/ATTEMPT5_DEPLOYMENT_PREPROCESSOR_AUDIT.json")

CHALLENGE_INPUT_REL = Path(f"inputs/{STAGE}/challenge_raw.csv")
CHALLENGE_AUDIT_DIR = Path(f"audits/{STAGE}/challenge_corpus")
CHALLENGE_AUDITED_REL = CHALLENGE_AUDIT_DIR / "CHALLENGE_AUDITED_MANIFEST.csv"
CHALLENGE_ANALYSIS_REL = CHALLENGE_AUDIT_DIR / "CHALLENGE_ANALYSIS_MANIFEST.csv"
CHALLENGE_CORPUS_AUDIT_REL = CHALLENGE_AUDIT_DIR / "CHALLENGE_CORPUS_AUDIT.json"
CHALLENGE_LOCK_REL = Path(f"locks/{STAGE}/ATTEMPT5_CHALLENGE_CORPUS_LOCK_v1.0.json")

FEATURE_DIR = Path(f"cache/{STAGE}/challenge_fusion2121")
CHALLENGE_FUSION_REL = FEATURE_DIR / "CHALLENGE_FUSION2121_FLOAT32.npy"
CHALLENGE_FEATURE_AUDIT_REL = FEATURE_DIR / "CHALLENGE_FEATURE_AUDIT.json"

PRED_DIR = Path(f"results/{STAGE}/challenge_predictions")
CHALLENGE_PRED_REL = PRED_DIR / "CHALLENGE_FROZEN_PREDICTIONS.csv"
PRED_AUDIT_REL = PRED_DIR / "CHALLENGE_PREDICTION_AUDIT.json"

REPORT_DIR = Path(f"reports/{STAGE}")
ANALYSIS_AUDIT_REL = Path(f"audits/{STAGE}/ATTEMPT5_CPP_CHALLENGE_ANALYSIS_AUDIT.json")

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a:i for i,a in enumerate(AA20)}
RICH_FAMILIES = [
    "AAC","DPC type 1","CTDC","CTDT","CTDD","PAAC","QSOrder","APAAC","GAAC","Moran","Geary"
]
RICH_DIMS = {
    "AAC":20,"DPC type 1":400,"CTDC":39,"CTDT":39,"CTDD":195,
    "PAAC":23,"QSOrder":46,"APAAC":26,"GAAC":5,"Moran":24,"Geary":24
}
ALLOWED_CATEGORIES = {"HARD_NEGATIVE_CONFIRMED","CPP_CHALLENGE_ONLY","EXCLUDE"}
FORBIDDEN_SOURCE_TOKENS = ("b3bpfn","deepb3p","b-primary","b_primary","a-lit","a_lit","fixed 85","85+85")

class StageError(RuntimeError): pass

def sha256_file(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()

def sha256_text(s:str)->str: return hashlib.sha256(s.encode()).hexdigest()
def canonical_hash(o:Any)->str:
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False,default=str).encode()).hexdigest()

def require(p:Path,label="file")->Path:
    if not p.is_file(): raise FileNotFoundError(f"Missing {label}: {p}")
    return p

def read_json(p:Path)->dict: return json.loads(require(p).read_text())
def verify_self_hash(obj:dict,key:str)->str:
    stored=obj.get(key); body=dict(obj); body.pop(key,None); actual=canonical_hash(body)
    if stored!=actual: raise StageError(f"Self-hash mismatch {key}: stored={stored} actual={actual}")
    return str(stored)

def atomic_json(p:Path,o:Any):
    p.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(o,indent=2,sort_keys=True,allow_nan=False,default=str)+"\n"
    if p.exists():
        if p.read_text()==raw: return
        raise StageError(f"Refusing to overwrite non-identical evidence: {p}")
    t=p.with_name(p.name+f".tmp.{os.getpid()}"); t.write_text(raw); os.replace(t,p)

def atomic_csv(p:Path,df:pd.DataFrame):
    p.parent.mkdir(parents=True,exist_ok=True)
    raw=df.to_csv(index=False,float_format="%.17g",lineterminator="\n")
    if p.exists():
        if p.read_text()==raw: return
        raise StageError(f"Refusing to overwrite non-identical evidence: {p}")
    t=p.with_name(p.name+f".tmp.{os.getpid()}"); t.write_text(raw); os.replace(t,p)

def stable_seed(*parts:int)->int:
    v=int(hashlib.sha256("|".join(map(str,map(int,parts))).encode()).hexdigest()[:8],16)
    return v%2_000_000_000+1

def sequence_sha(seq:str)->str: return sha256_text(str(seq).strip().upper())
def logit(p):
    p=np.clip(np.asarray(p,float),1e-12,1-1e-12)
    return np.log(p)-np.log1p(-p)

def target_mcc(sens,spec,pi=.5):
    tp=pi*sens; fn=pi*(1-sens); tn=(1-pi)*spec; fp=(1-pi)*(1-spec)
    d=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return float((tp*tn-fp*fn)/d) if d else 0.0

def target_threshold(y,p,pi=.5):
    y=np.asarray(y,np.int8); p=np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=1 or set(np.unique(y))!={0,1}: raise StageError("Invalid threshold arrays")
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise StageError("Invalid probabilities")
    order=np.argsort(-p,kind="mergesort"); ps=p[order]; ys=y[order]
    ctp=np.cumsum(ys==1,dtype=np.int64); cfp=np.cumsum(ys==0,dtype=np.int64)
    P=int((y==1).sum()); N=int((y==0).sum())
    ge=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
    th=ps[ge].astype(float); tp=ctp[ge].astype(float); fp=cfp[ge].astype(float)
    fn=float(P)-tp; tn=float(N)-fp
    se=tp/P; sp=tn/N
    th=np.r_[np.nextafter(float(ps[0]),math.inf),th]; se=np.r_[0.,se]; sp=np.r_[1.,sp]
    tm=np.array([target_mcc(a,b,pi) for a,b in zip(se,sp)],float)
    best=max(range(len(th)),key=lambda i:(float(tm[i]),-abs(float(th[i])-.5),-float(th[i])))
    return float(th[best]),{
        "target_mcc":float(tm[best]),"sensitivity":float(se[best]),"specificity":float(sp[best]),
        "candidate_count":int(len(th)),"threshold_hex":float(th[best]).hex(),
        "tie_break":"higher target-MCC, then closer to 0.5, then lower threshold"
    }

def decision_metrics(y,p,t):
    y=np.asarray(y,np.int8); p=np.asarray(p,float); pr=(p>=t).astype(np.int8)
    tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel()
    se=tp/(tp+fn) if tp+fn else float("nan"); sp=tn/(tn+fp) if tn+fp else float("nan")
    return {
        "source_mcc":float(matthews_corrcoef(y,pr)),"target_mcc":target_mcc(se,sp),
        "auroc":float(roc_auc_score(y,p)),"auprc":float(average_precision_score(y,p)),
        "sensitivity":float(se),"specificity":float(sp),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)
    }

def load_parent(root:Path):
    import attempt5_biofusion_common_v1_2 as bio
    if sha256_file(require(root/BIO_COMMON_REL))!=EXPECTED_BIO_COMMON_SHA: raise StageError("BioFusion common hash drift")
    if sha256_file(require(root/BIOFUSION_RUNNER_REL))!=EXPECTED_BIOFUSION_RUNNER_SHA: raise StageError("BioFusion runner hash drift")
    lock=read_json(root/BIOFUSION_LOCK_REL)
    if verify_self_hash(lock,"lock_payload_sha256")!=EXPECTED_BIOFUSION_LOCK_PAYLOAD: raise StageError("BioFusion lock payload drift")
    aud=read_json(root/BIOFUSION_AUDIT_REL)
    if aud.get("status")!="PASS" or aud.get("decision")!=EXPECTED_BIOFUSION_AUDIT_DECISION: raise StageError("BioFusion audit drift")
    if aud.get("M0_claim_boundary")!="Versioned current-environment refit, not exact historical TabPFN-7.1.1 reproduction.":
        raise StageError("M0 claim boundary drift")
    am=read_json(root/BIOFUSION_AMEND_REL); verify_self_hash(am,"amendment_payload_sha256")
    if am.get("scientific_change") is not False: raise StageError("BioFusion technical amendment scientific-change drift")
    can=read_json(root/BIOFUSION_CANARY_REL)
    if can.get("status")!="PASS" or can.get("reproducibility_gate_pass") is not True: raise StageError("TabPFN row-order canary not PASS")
    bundle=bio.load_data(root,True)
    return bio,lock,aud,bundle

def biofusion_fold_paths(root:Path,seed:int,fold:int):
    d=root/BIOFUSION_RESULTS_REL/f"checkpoints/seed_{seed:04d}/fold_{fold:02d}"
    return require(d/"FOLD_FINAL.json"),require(d/"FOLD_FINAL.npz")

def reconstruct_m0_oof(root:Path,bundle):
    rows=[]; hashes={}
    for seed in SEEDS:
        seen=[]
        for fold in range(1,6):
            js,npz=biofusion_fold_paths(root,seed,fold)
            jo=read_json(js)
            if jo.get("status")!="PASS" or int(jo.get("seed",-1))!=seed or int(jo.get("outer_fold",-1))!=fold:
                raise StageError(f"Invalid BioFusion fold final {seed}/{fold}")
            if jo.get("final_npz_sha256")!=sha256_file(npz): raise StageError(f"BioFusion fold NPZ hash mismatch {seed}/{fold}")
            hashes[str(js.relative_to(root))]=sha256_file(js); hashes[str(npz.relative_to(root))]=sha256_file(npz)
            with np.load(npz,allow_pickle=False) as z:
                idx=np.asarray(z["row_index"],int); yy=np.asarray(z["label"],np.int8); pp=np.asarray(z["m0_probability"],float)
            for i,y,p in zip(idx,yy,pp):
                rows.append({"seed":seed,"outer_fold":fold,"row_index":int(i),"label":int(y),"m0_probability":float(p)})
                seen.append(int(i))
        if sorted(seen)!=list(range(EXPECTED_ROWS)): raise StageError(f"M0 OOF row coverage drift seed={seed}")
    df=pd.DataFrame(rows)
    if len(df)!=35605 or df.duplicated(["seed","row_index"]).any(): raise StageError("M0 OOF cardinality drift")
    base=bundle.manifest[["row_index","row_id","label"]].copy()
    for seed,g in df.groupby("seed"):
        q=g.sort_values("row_index")
        if not np.array_equal(q.label.to_numpy(np.int8),bundle.y): raise StageError(f"M0 OOF label drift seed={seed}")
    piv=df.pivot(index="row_index",columns="seed",values="m0_probability").sort_index()
    if list(piv.columns)!=SEEDS or piv.shape!=(EXPECTED_ROWS,5): raise StageError("M0 OOF pivot drift")
    ens=piv.mean(axis=1).to_numpy(float)
    out=base.copy()
    for seed in SEEDS: out[f"m0_oof_seed_{seed}"]=piv[seed].to_numpy(float)
    out["m0_oof_ensemble_mean"]=ens
    return df,out,hashes

def similarity_deployment_quartiles(root:Path):
    aud=read_json(require(root/SIM_CACHE_AUDIT_REL))
    if aud.get("status")!="PASS" or aud.get("protected_benchmark_accessed") is not False: raise StageError("Similarity cache audit invalid")
    p=require(root/SIM_CACHE_REL)
    if aud.get("artifact_sha256",{}).get(str(SIM_CACHE_REL))!=sha256_file(p): raise StageError("Similarity cache hash drift")
    with np.load(p,allow_pickle=False) as z:
        sim=np.asarray(z["neighbor_similarity"],float); idx=np.asarray(z["neighbor_index"],int)
    if sim.shape!=(EXPECTED_ROWS,128) or idx.shape!=(EXPECTED_ROWS,128): raise StageError("Similarity cache shape drift")
    top1=sim[:,0]
    q=np.quantile(top1,[.25,.5,.75],method="linear")
    return {"q25":float(q[0]),"q50":float(q[1]),"q75":float(q[2]),"cache_sha256":sha256_file(p)}

def deployment_stratum(x,q):
    x=float(x)
    if x<=q["q25"]: return "D_S1_LOW"
    if x<=q["q50"]: return "D_S2_MIDLOW"
    if x<=q["q75"]: return "D_S3_MIDHIGH"
    return "D_S4_HIGH"

def kmer23_matrix(seqs):
    rows=[];cols=[];vals=[];scale=1/math.sqrt(2)
    for i,seq in enumerate(seqs):
        c2={};c3={}
        for j in range(len(seq)-1):
            k=AA_INDEX[seq[j]]*20+AA_INDEX[seq[j+1]]; c2[k]=c2.get(k,0)+1
        for j in range(len(seq)-2):
            k=AA_INDEX[seq[j]]*400+AA_INDEX[seq[j+1]]*20+AA_INDEX[seq[j+2]]; c3[k]=c3.get(k,0)+1
        n2=math.sqrt(sum(v*v for v in c2.values())); n3=math.sqrt(sum(v*v for v in c3.values()))
        if n2<=0 or n3<=0: raise StageError("Unexpected empty k-mer family")
        for k,v in c2.items(): rows.append(i);cols.append(k);vals.append(scale*v/n2)
        for k,v in c3.items(): rows.append(i);cols.append(400+k);vals.append(scale*v/n3)
    X=sparse.csr_matrix((np.asarray(vals,float),(rows,cols)),shape=(len(seqs),8400))
    return X

def challenge_support(dev_seqs,challenge_seqs,block=256):
    Xd=kmer23_matrix(np.asarray(dev_seqs,dtype=object)); Xc=kmer23_matrix(np.asarray(challenge_seqs,dtype=object))
    best=np.full(len(challenge_seqs),-np.inf,float); best_idx=np.full(len(challenge_seqs),-1,int)
    for s in range(0,len(challenge_seqs),block):
        e=min(s+block,len(challenge_seqs)); S=(Xc[s:e]@Xd.T).toarray()
        im=np.argmax(S,axis=1); vv=S[np.arange(e-s),im]
        best[s:e]=vv;best_idx[s:e]=im
    return best_idx,np.clip(best,0,1)

def canonicalize(seq:str)->str: return "".join(str(seq).split()).upper()

def validate_challenge_schema(df):
    req={
        "challenge_id","sequence","source_name","source_record_id","source_reference",
        "evidence_category","evidence_basis","bbbp_evidence_status","cpp_evidence_status","exclude_reason"
    }
    miss=req-set(df.columns)
    if miss: raise StageError(f"Challenge CSV missing columns: {sorted(miss)}")
    if df.challenge_id.astype(str).duplicated().any(): raise StageError("challenge_id must be unique")
    cats=set(df.evidence_category.astype(str))
    if not cats.issubset(ALLOWED_CATEGORIES): raise StageError(f"Invalid evidence categories: {sorted(cats-ALLOWED_CATEGORIES)}")

def encodings_to_df(obj,family):
    enc=getattr(obj,"encodings",None)
    if enc is None: raise StageError(f"{family}: no iFeature encodings")
    if isinstance(enc,pd.DataFrame):
        df=enc.copy()
        if df.shape[1] and str(df.columns[0]).strip().lower() in {"name","sample","sequence","id","#"}: df=df.iloc[:,1:]
    else:
        arr=np.asarray(enc,dtype=object)
        if arr.ndim!=2 or arr.shape[1]<2: raise StageError(f"{family}: bad encodings shape")
        first=[str(x) for x in arr[0]]
        header=first[0].strip().lower() in {"#","name","sample","sequence","id"} or any(family.lower() in x.lower() for x in first[1:])
        if header: cols=[str(x) for x in arr[0,1:]]; data=arr[1:,1:]
        else: cols=[f"{family}__{i:04d}" for i in range(arr.shape[1]-1)]; data=arr[:,1:]
        df=pd.DataFrame(data,columns=cols)
    for c in df.columns: df[c]=pd.to_numeric(df[c],errors="coerce")
    return df.reset_index(drop=True)

def richrep_extract(root:Path,ids,seqs,expected_names,chunk_size=128):
    vendor=root/"vendor/ifeatureomega"
    if vendor.is_dir() and str(vendor) not in sys.path: sys.path.insert(0,str(vendor))
    import iFeatureOmegaCLI
    try:v=metadata.version("iFeatureOmegaCLI")
    except Exception:v="UNKNOWN"
    if v!="1.0.2": raise StageError(f"iFeatureOmegaCLI must be 1.0.2, found {v}")
    blocks=[]; canonical_names=None
    for start in range(0,len(seqs),chunk_size):
        stop=min(start+chunk_size,len(seqs))
        with tempfile.TemporaryDirectory(prefix="biob3p_challenge_rich_") as td:
            fp=Path(td)/"chunk.fasta"
            with fp.open("w") as f:
                for rid,seq in zip(ids[start:stop],seqs[start:stop]): f.write(f">{rid}\n{seq}\n")
            pro=iFeatureOmegaCLI.iProtein(str(fp)); arrs=[]; names=[]
            for fam in RICH_FAMILIES:
                ok=pro.get_descriptor(fam)
                if ok is False: raise StageError(f"{fam}: get_descriptor returned False")
                d=encodings_to_df(pro,fam)
                if len(d)!=(stop-start) or d.shape[1]!=RICH_DIMS[fam]: raise StageError(f"{fam}: shape drift {d.shape}")
                X=d.to_numpy(np.float64); 
                if np.isinf(X).any(): raise StageError(f"{fam}: Inf forbidden")
                arrs.append(X); names.extend(map(str,d.columns))
        X=np.hstack(arrs); dup=pd.Index(names).duplicated(keep="first"); X=X[:,~np.asarray(dup)]
        names=[n for n,d in zip(names,dup) if not d]; names=["RichRep::"+n for n in names]
        if X.shape[1]!=841: raise StageError(f"RichRep dimension drift: {X.shape[1]}")
        if canonical_names is None: canonical_names=names
        elif canonical_names!=names: raise StageError("RichRep feature-name order changed across chunks")
        blocks.append(X)
    if canonical_names!=list(expected_names): raise StageError("Challenge RichRep feature-name order does not match frozen Fusion2121 names")
    return np.vstack(blocks),canonical_names

def esm650_sum_extract(seqs,batch_size=8):
    import torch
    from transformers import AutoModel,AutoTokenizer
    tv=metadata.version("transformers")
    if tv!="5.15.1": raise StageError(f"transformers must be frozen 5.15.1 for ESM parity, found {tv}")
    model_id="facebook/esm2_t33_650M_UR50D"
    tok=AutoTokenizer.from_pretrained(model_id,local_files_only=True)
    model=AutoModel.from_pretrained(model_id,local_files_only=True)
    model.eval().to("cuda")
    out=[]
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        for s in range(0,len(seqs),batch_size):
            batch=list(map(str,seqs[s:s+batch_size]))
            enc=tok(batch,padding=True,return_tensors="pt",add_special_tokens=True)
            enc={k:v.to("cuda") for k,v in enc.items()}
            h=model(**enc).last_hidden_state
            mask=enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled=(h*mask).sum(dim=1).float().cpu().numpy()
            if pooled.shape[1]!=1280: raise StageError("ESM2-650M hidden size drift")
            out.append(pooled.astype(np.float32))
    del model
    torch.cuda.empty_cache()
    X=np.vstack(out)
    if not np.isfinite(X).all(): raise StageError("Nonfinite ESM embeddings")
    return X

def esm_names(): return [f"ESM2_650M_MASKED_SUM::dim_{i:04d}" for i in range(1280)]

def feature_parity_canary(root:Path,bundle):
    idx=np.array([0,17,340,341,1000,7120],int)
    ids=bundle.manifest.iloc[idx].row_id.astype(str).tolist()
    seqs=bundle.manifest.iloc[idx].canonical_sequence.astype(str).tolist()
    expected_rich=bundle.fusion_names[:841]
    rich,names=richrep_extract(root,ids,seqs,expected_rich,chunk_size=len(idx))
    ref=np.asarray(bundle.X_fusion[idx,:841],float)
    finite=np.isfinite(ref)&np.isfinite(rich)
    max_abs=float(np.max(np.abs(ref[finite]-rich[finite]))) if finite.any() else 0.0
    if not np.array_equal(np.isnan(ref),np.isnan(rich)) or max_abs>5e-6: raise StageError(f"RichRep canary mismatch max_abs={max_abs}")
    eidx=np.array([0,340,341,7120],int)
    eseq=bundle.manifest.iloc[eidx].canonical_sequence.astype(str).tolist()
    esm=esm650_sum_extract(eseq,batch_size=4)
    eref=np.asarray(bundle.X_fusion[eidx,841:],np.float32)
    max_e=float(np.max(np.abs(eref-esm)))
    cos=[]
    for a,b in zip(eref,esm):
        den=np.linalg.norm(a)*np.linalg.norm(b); cos.append(float(np.dot(a,b)/den))
    min_cos=float(min(cos))
    if max_e>5e-3 or min_cos<0.999999: raise StageError(f"ESM canary mismatch max_abs={max_e} min_cos={min_cos}")
    return {"richrep_max_abs":max_abs,"esm_max_abs":max_e,"esm_min_cosine":min_cos,"canary_indices":idx.tolist(),"esm_canary_indices":eidx.tolist()}

def fit_preprocessor(X,y,seed,names):
    imp=SimpleImputer(strategy="constant",fill_value=0.,keep_empty_features=True)
    A=imp.fit_transform(X)
    var=VarianceThreshold(0.); A=var.fit_transform(A); kept=np.flatnonzero(var.get_support())
    sc=StandardScaler(); A=sc.fit_transform(A)
    miseed=stable_seed(seed,0,7701)
    mi=mutual_info_classif(A,y,random_state=miseed)
    order=np.lexsort((kept,-mi)); top=order[:700]; selected=kept[top]
    return {
        "kept":kept.astype(np.int64),"mean":np.asarray(sc.mean_,float),"scale":np.asarray(sc.scale_,float),
        "top_local":top.astype(np.int64),"selected":selected.astype(np.int64),
        "selected_names":[str(names[i]) for i in selected],"mi_seed":int(miseed),
        "train":np.asarray(A[:,top],np.float32)
    }

def transform_preprocessor(X,p):
    A=np.asarray(X,float).copy()
    A[np.isnan(A)]=0.
    if np.isinf(A).any(): raise StageError("Inf in challenge Fusion2121")
    A=A[:,p["kept"]]
    A=(A-p["mean"])/p["scale"]
    return np.asarray(A[:,p["top_local"]],np.float32)

def load_preprocessor(path:Path):
    with np.load(require(path),allow_pickle=False) as z:
        return {k:np.asarray(z[k]) for k in ["kept","mean","scale","top_local","selected"]}

def preprocessor_path(root:Path,seed:int): return root/DEPLOY_PREP_DIR/f"DEPLOY_PREPROCESSOR_seed_{seed:04d}.npz"

def wilson(k,n,z=1.959963984540054):
    if n<=0:return (float("nan"),float("nan"))
    ph=k/n; den=1+z*z/n; ctr=(ph+z*z/(2*n))/den
    half=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return max(0.,ctr-half),min(1.,ctr+half)

def self_test():
    y=np.array([0,0,0,1,1,1],np.int8); p=np.array([.1,.2,.3,.6,.7,.9])
    t,m=target_threshold(y,p); assert np.isfinite(t) and m["candidate_count"]>=2
    X=kmer23_matrix(np.array(["ACDEFG","ACDEFA","VVVVVV"],object)); S=(X@X.T).toarray()
    assert np.allclose(S,S.T)
    lo,hi=wilson(5,10); assert lo<.5<hi
    print("ATTEMPT5 DEPLOYMENT/CPP COMMON SELF-TEST: PASS")
    print("Target-prior ensemble threshold : PASS")
    print("2-mer + 3-mer support          : PASS")
    print("Wilson interval                : PASS")
    print("Protected benchmark            : NOT ACCESSED")

if __name__=="__main__":
    self_test()
