#!/usr/bin/env python3
from __future__ import annotations

import hashlib, json, math, os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, matthews_corrcoef, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

STAGE = "attempt5_final_anchor_uncertainty_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
SEEDS = [101,202,303,404,505]
N_OUTER = 5
TARGET_PRIOR = 0.50
EPS = 1e-7
RETENTION_GRID = [1.00,0.95,0.90,0.80,0.70,0.60,0.50]
PRIMARY_RETENTION = 0.80
CONFORMAL_ALPHAS = [0.10,0.05]
PRIMARY_ALPHA = 0.10

EXPECTED = {
    "reliability_lock_file_sha256": "b98f39b8ab5c191ab567378c96f3cea51c430ff0751046f9f8637d4958ea8079",
    "reliability_lock_payload_sha256": "5c86a3ecd4648112762c6b9e9d954f8135430ea8f01fc55ff005b3bf2dec0a02",
    "reliability_audit_sha256": "adaaad83069fe139c2cb9d532b7fe6cf11602d0d24efc6520727b035cd67deeb",
    "reliability_oof_sha256": "1ab4245efee14c353a5d79dc67297e4108c888c3bbd490b220ecd5ea53496678",
    "reliability_params_sha256": "2bb57cb268e3795bfe2264268a4b2f179af39c0291f0980e3419bca05ae90595",
    "reliability_fold_sha256": "a1acbb8c4ddef174b189659e258519f994678366cafb9820674df61bf52801a7",
    "reliability_seed_sha256": "09e73fe6e823d2a7ffcd203230196b032aa789dabc40e6d1c59bfe40f373e3b6",
    "reliability_q1_sha256": "66557624a6b0afe00a66f4fecf380c9878b63f9851657d2b27b93bf02b3df505",
    "d1_lock_sha256": "8b78022007a3978ab416c6d2c88a7805ae92539aabda520f46ec1ac8bf2f39c4",
    "d1_lock_payload_sha256": "97244bc8a3ffc6e3ecc3826f33da74a530ddc20b520b19013f22bfbe7efdf2c9",
    "d1_audit_sha256": "f386d51c43950e022a44ebea04a211a9a1e1b6053564c6f4b0df4d9c046c63c2",
    "t4_oof_sha256": "35b678ebf76ba58468a1c8cde6718b61e5cdd106e16bb5324446c920a55c08a7",
    "d1_pair_sha256": "2b1acc591e091f170f9e55c02fa596f7704f6e5f152461a10a758e7ff814ae36",
}

RELIABILITY_LOCK_REL = Path("locks/attempt5_final_anchor_reliability_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_LOCK_v1.0.json")
RELIABILITY_AUDIT_REL = Path("audits/attempt5_final_anchor_reliability_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_AUDIT.json")
RELIABILITY_OOF_REL = Path("results/attempt5_final_anchor_reliability_v1/RELIABILITY_OOF_PREDICTIONS.csv")
RELIABILITY_PARAMS_REL = Path("results/attempt5_final_anchor_reliability_v1/TABLE_RELIABILITY_CALIBRATION_PARAMETERS.csv")
RELIABILITY_FOLD_REL = Path("results/attempt5_final_anchor_reliability_v1/TABLE_RELIABILITY_FOLD_METRICS.csv")
RELIABILITY_SEED_REL = Path("results/attempt5_final_anchor_reliability_v1/TABLE_RELIABILITY_SEED_SUMMARY.csv")
RELIABILITY_Q1_REL = Path("reports/attempt5_final_anchor_reliability_v1/Q1_ASSET_MANIFEST.json")
AMEND_STAGE = "attempt5_final_anchor_reliability_amendment_v1"
AMEND_REL = Path(f"audits/{AMEND_STAGE}/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_TECHNICAL_AMENDMENT_v1.0.1.json")
AMEND_TABLE_REL = Path(f"audits/{AMEND_STAGE}/TABLE_D1_FULL_PRECISION_THRESHOLD_RECONSTRUCTION.csv")
D1_LOCK_REL = Path("locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json")
D1_AUDIT_REL = Path("audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json")
D1_PAIR_REL = Path("results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv")
T4_OOF_REL = Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv")
LOCK_REL = Path(f"locks/{STAGE}/ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_LOCK_v1.0.json")
RESULT_REL = Path(f"results/{STAGE}")
AUDIT_REL = Path(f"audits/{STAGE}")
REPORT_REL = Path(f"reports/{STAGE}")

UNCERTAINTY_SPEC = {
  "anchor":"T4 + D1",
  "probability_source":"raw T4 probability; both temperature maps rejected in closed reliability stage",
  "threshold_source":"full-precision D1 threshold reconstructed from hash-bound outer-training inner-OOF state; never serialized CSV threshold for decisions",
  "selective_prediction":{
    "confidence":"absolute logit distance |logit(p)-logit(D1_threshold)|; larger is more confident",
    "retention_grid":RETENTION_GRID,
    "primary_retention":PRIMARY_RETENTION,
    "ranking":"held-out fold only, descending confidence, row_index ascending tie-break; descriptive risk-coverage, no coverage tuning",
    "signal_gate":{
      "mean_fold_error_detection_auroc_gt_0_5":True,
      "minimum_error_detection_fold_wins":15,
      "mean_fold_error_rate_delta_at_80pct_lt_0":True,
      "minimum_80pct_risk_fold_wins":15,
      "minimum_80pct_risk_seed_wins":4,
    }
  },
  "conformal_diagnostic":{
    "method":"class-conditional (Mondrian) score s(x,y)=1-p_y",
    "calibration":"outer-training inner-OOF probabilities only",
    "alphas":CONFORMAL_ALPHAS,
    "primary_alpha":PRIMARY_ALPHA,
    "quantile":"finite-sample ceil((n_class+1)*(1-alpha)) order statistic, clipped to available class count",
    "claim_guardrail":"cross-fitted development diagnostic with empirical held-out coverage only; NOT claimed as an exact finite-sample conformal guarantee for the outer model or protected benchmark",
  },
  "bootstrap":{
    "replicates":5000,
    "seed":20260829,
    "unit":"unique development peptide row_index; retain all five repeated-seed predictions and precomputed uncertainty/conformal decisions",
    "interval":"percentile 95%",
  },
  "new_model_training":False,
  "protected_benchmark_accessed":False,
}

FORBIDDEN = [
  "new representation search","new model-family search","new feature/K search","TabPFN retraining",
  "temperature refitting","D1 threshold refitting on outer validation labels","selective coverage tuning on outer validation labels",
  "protected benchmark prediction","protected benchmark conformal calibration","protected benchmark uncertainty threshold tuning"
]

class UncertaintyError(RuntimeError): pass

def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def sha256_text(s:str)->str: return hashlib.sha256(s.encode('utf-8')).hexdigest()
def canonical_hash(obj:Any)->str: return sha256_text(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=True))
def index_hash(idx)->str: return hashlib.sha256(np.asarray(idx,dtype=np.int64).tobytes()).hexdigest()
def require(p:Path,label='file')->Path:
    if not p.is_file(): raise FileNotFoundError(f"Missing {label}: {p}")
    return p

def read_json(p:Path)->dict: return json.loads(require(p).read_text(encoding='utf-8'))
def verify_self_hash(obj:dict,key:str)->str:
    stored=obj.get(key);body=dict(obj);body.pop(key,None);actual=canonical_hash(body)
    if stored!=actual: raise UncertaintyError(f"Self-hash mismatch {key}: stored={stored} actual={actual}")
    return str(stored)
def atomic_json(path:Path,obj:Any)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n'
    if path.exists():
        if path.read_text(encoding='utf-8')==raw:return
        raise UncertaintyError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}");tmp.write_text(raw,encoding='utf-8');os.replace(tmp,path)
def atomic_csv(path:Path,df:pd.DataFrame)->None:
    path.parent.mkdir(parents=True,exist_ok=True);raw=df.to_csv(index=False,float_format='%.17g')
    if path.exists():
        if path.read_text(encoding='utf-8')==raw:return
        raise UncertaintyError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}");tmp.write_text(raw,encoding='utf-8');os.replace(tmp,path)

def state_base(root:Path,seed:int,fold:int)->Path:
    stage='stage4b3c_tabpfn26_v1' if seed in (101,202,303) else 'stage4b3d_t4_5seed_v1'
    return root/f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}"
def state_paths(root:Path)->list[Path]:
    out=[]
    for seed in SEEDS:
      for fold in range(1,6):
        b=state_base(root,seed,fold);out += [b/'T4_STATE.json',b/'T4_STATE.npz']
    return out

def load_parent_chain(root:Path,verify_states:bool=True)->dict:
    checks=[
      (RELIABILITY_LOCK_REL,'reliability_lock_file_sha256'),(RELIABILITY_AUDIT_REL,'reliability_audit_sha256'),
      (RELIABILITY_OOF_REL,'reliability_oof_sha256'),(RELIABILITY_PARAMS_REL,'reliability_params_sha256'),
      (RELIABILITY_FOLD_REL,'reliability_fold_sha256'),(RELIABILITY_SEED_REL,'reliability_seed_sha256'),
      (RELIABILITY_Q1_REL,'reliability_q1_sha256'),(D1_LOCK_REL,'d1_lock_sha256'),(D1_AUDIT_REL,'d1_audit_sha256'),
      (T4_OOF_REL,'t4_oof_sha256'),(D1_PAIR_REL,'d1_pair_sha256')]
    for rel,key in checks:
      p=require(root/rel,str(rel));got=sha256_file(p)
      if got!=EXPECTED[key]: raise UncertaintyError(f"Parent hash drift: {rel} got={got} expected={EXPECTED[key]}")
    rl=read_json(root/RELIABILITY_LOCK_REL)
    if verify_self_hash(rl,'lock_payload_sha256')!=EXPECTED['reliability_lock_payload_sha256']: raise UncertaintyError('Unexpected reliability lock payload')
    ra=read_json(root/RELIABILITY_AUDIT_REL)
    if ra.get('status')!='PASS' or ra.get('source_calibration_decision')!='DO_NOT_RETAIN_SOURCE_TEMPERATURE' or ra.get('target_calibration_decision')!='DO_NOT_RETAIN_TARGET_PRIOR_TEMPERATURE': raise UncertaintyError('Reliability closure is not the expected double DO_NOT_RETAIN PASS')
    if ra.get('protected_benchmark_accessed') is not False: raise UncertaintyError('Reliability protected-benchmark guardrail failed')
    dl=read_json(root/D1_LOCK_REL)
    if verify_self_hash(dl,'execution_lock_sha256')!=EXPECTED['d1_lock_payload_sha256']: raise UncertaintyError('Unexpected D1 lock payload')
    da=read_json(root/D1_AUDIT_REL)
    if da.get('status')!='PASS' or da.get('decision')!='PROMOTE_D1_TARGET_PRIOR_POLICY' or da.get('protected_test_loaded') is not False: raise UncertaintyError('D1 parent is not clean promoted evidence')
    amendment=read_json(require(root/AMEND_REL,'reliability technical amendment'))
    if amendment.get('status')!='PASS' or amendment.get('scientific_change') is not False or amendment.get('retraining_performed') is not False: raise UncertaintyError('Reliability technical amendment missing/invalid')
    if amendment.get('parent_confusion_matrices_reproduced')!=25: raise UncertaintyError('Amendment did not restore 25/25 parent D1 decisions')
    if verify_states:
      arts=dl.get('artifact_sha256',{});n=0
      for p in state_paths(root):
        rel=str(p.relative_to(root));exp=arts.get(rel)
        if exp is None: raise UncertaintyError(f'D1 lock does not bind {rel}')
        if sha256_file(require(p))!=exp: raise UncertaintyError(f'T4 state hash drift: {rel}')
        n+=1
      if n!=50: raise UncertaintyError('Expected 50 state artifacts')
    return {'reliability_lock':rl,'reliability_audit':ra,'d1_lock':dl,'d1_audit':da,'amendment':amendment}

def load_t4_oof(root:Path)->tuple[pd.DataFrame,np.ndarray,list[str]]:
    df=pd.read_csv(require(root/T4_OOF_REL))
    req={'seed','outer_fold','row_index','row_id','label','probability'}
    if req-set(df.columns): raise UncertaintyError(f'T4 OOF missing {sorted(req-set(df.columns))}')
    if len(df)!=EXPECTED_ROWS*5 or df.duplicated(['seed','row_index']).any(): raise UncertaintyError('T4 OOF cardinality/duplicate failure')
    if set(df.seed.astype(int))!=set(SEEDS): raise UncertaintyError('T4 seed universe mismatch')
    base=df[df.seed.astype(int)==101].sort_values('row_index')
    if base.row_index.astype(int).tolist()!=list(range(EXPECTED_ROWS)): raise UncertaintyError('Base row coverage failure')
    y=base.label.to_numpy(np.int8);ids=base.row_id.astype(str).tolist()
    if int((y==1).sum())!=EXPECTED_POS or int((y==0).sum())!=EXPECTED_NEG: raise UncertaintyError('Class counts drift')
    for seed,g in df.groupby('seed',sort=True):
      g=g.sort_values('row_index')
      if g.row_index.astype(int).tolist()!=list(range(EXPECTED_ROWS)) or not np.array_equal(g.label.to_numpy(np.int8),y) or g.row_id.astype(str).tolist()!=ids: raise UncertaintyError(f'Row identity drift seed={seed}')
    p=df.probability.to_numpy(float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise UncertaintyError('Invalid T4 probability')
    return df,y,ids

def read_inner_oof(root:Path,d1_lock:dict,seed:int,fold:int,outer_tr:np.ndarray)->np.ndarray:
    b=state_base(root,seed,fold);js,npz=b/'T4_STATE.json',b/'T4_STATE.npz';arts=d1_lock.get('artifact_sha256',{})
    for p in (js,npz):
      rel=str(p.relative_to(root))
      if arts.get(rel)!=sha256_file(require(p)): raise UncertaintyError(f'Locked state mismatch: {rel}')
    meta=read_json(js)
    if meta.get('outer_train_hash')!=index_hash(outer_tr): raise UncertaintyError(f'Outer-train hash mismatch seed={seed} fold={fold}')
    with np.load(npz,allow_pickle=False) as z:
      inner=np.asarray(z['inner_oof'],float);done=np.asarray(z['inner_done'],np.int8)
    if inner.shape!=(len(outer_tr),) or not np.array_equal(done,np.ones(3,np.int8)): raise UncertaintyError(f'Incomplete inner OOF {seed}/{fold}')
    if not np.isfinite(inner).all() or np.any((inner<0)|(inner>1)): raise UncertaintyError('Invalid inner probability')
    return inner

def logit(p):
    q=np.clip(np.asarray(p,float),EPS,1-EPS);return np.log(q)-np.log1p(-q)
def target_mcc(sens:float,spec:float,pi:float=TARGET_PRIOR)->float:
    tp=pi*sens;fn=pi*(1-sens);tn=(1-pi)*spec;fp=(1-pi)*(1-spec);d=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return float((tp*tn-fp*fn)/d) if d else 0.0
def target_threshold(y:np.ndarray,p:np.ndarray,pi:float=TARGET_PRIOR)->tuple[float,dict]:
    y=np.asarray(y,np.int8);p=np.asarray(p,float);order=np.argsort(-p,kind='mergesort');ps=p[order];ys=y[order]
    ctp=np.cumsum(ys==1,dtype=np.int64);cfp=np.cumsum(ys==0,dtype=np.int64);npos=int((y==1).sum());nneg=int((y==0).sum())
    ends=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1];thr=ps[ends].astype(float);tp=ctp[ends].astype(float);fp=cfp[ends].astype(float);fn=npos-tp;tn=nneg-fp
    se=tp/npos;sp=tn/nneg;thr=np.r_[np.nextafter(float(ps[0]),math.inf),thr];se=np.r_[0.,se];sp=np.r_[1.,sp]
    vals=np.array([target_mcc(float(a),float(b),pi) for a,b in zip(se,sp)],float)
    best=max(range(len(thr)),key=lambda i:(float(vals[i]),-abs(float(thr[i])-.5),-float(thr[i])))
    return float(thr[best]),{'target_mcc':float(vals[best]),'candidate_count':int(len(thr))}
def exact_d1_threshold(root:Path,d1_lock:dict,y:np.ndarray,seed:int,fold:int,tr:np.ndarray)->tuple[float,np.ndarray]:
    inner=read_inner_oof(root,d1_lock,seed,fold,tr);thr,_=target_threshold(y[tr],inner,TARGET_PRIOR);return thr,inner

def decision_metrics(y,pred)->dict:
    y=np.asarray(y,np.int8);pred=np.asarray(pred,np.int8);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel();se=float(tp/(tp+fn)) if tp+fn else float('nan');sp=float(tn/(tn+fp)) if tn+fp else float('nan')
    return {'accuracy':float(np.mean(y==pred)),'mcc':float(matthews_corrcoef(y,pred)) if len(np.unique(y))==2 else float('nan'),'balanced_accuracy':float((se+sp)/2),'sensitivity':se,'specificity':sp,'target_mcc':target_mcc(se,sp),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
def confidence_margin(p:np.ndarray,threshold:float)->np.ndarray: return np.abs(logit(p)-float(logit(threshold)))
def deterministic_topk(conf:np.ndarray,row_index:np.ndarray,k:int)->np.ndarray:
    order=np.lexsort((np.asarray(row_index,np.int64),-np.asarray(conf,float)));sel=np.zeros(len(conf),bool);sel[order[:int(k)]]=True;return sel
def aurc(errors:np.ndarray,confidence:np.ndarray,row_index:np.ndarray)->dict:
    e=np.asarray(errors,np.int8);order=np.lexsort((np.asarray(row_index,np.int64),-np.asarray(confidence,float)));s=e[order];risk=np.cumsum(s)/np.arange(1,len(s)+1);a=float(np.mean(risk));oracle=float(np.mean(np.cumsum(np.sort(e))/np.arange(1,len(e)+1)))
    return {'aurc':a,'oracle_aurc':oracle,'excess_aurc':a-oracle}
def conformal_quantile(scores:np.ndarray,alpha:float)->float:
    s=np.sort(np.asarray(scores,float),kind='mergesort');n=len(s)
    if n<1: raise UncertaintyError('Empty conformal class calibration scores')
    k=int(math.ceil((n+1)*(1-float(alpha))));k=min(max(k,1),n);return float(s[k-1])
def mondrian_thresholds(y:np.ndarray,p:np.ndarray,alpha:float)->tuple[float,float]:
    y=np.asarray(y,np.int8);p=np.asarray(p,float);return conformal_quantile(p[y==0],alpha),conformal_quantile(1-p[y==1],alpha)
def conformal_membership(p:np.ndarray,q0:float,q1:float)->tuple[np.ndarray,np.ndarray]:
    p=np.asarray(p,float);return p<=float(q0),(1-p)<=float(q1)

def self_test()->None:
    y=np.array([0,0,0,0,1,1,1,1],np.int8);p=np.array([.02,.10,.20,.35,.55,.70,.85,.95]);thr,_=target_threshold(y,p);c=confidence_margin(p,thr);sel=deterministic_topk(c,np.arange(len(y)),4);assert sel.sum()==4
    q0,q1=mondrian_thresholds(y,p,.10);i0,i1=conformal_membership(p,q0,q1);assert i0.shape==i1.shape==p.shape
    a=aurc((p>=thr).astype(int)!=y,c,np.arange(len(y)));assert all(np.isfinite(list(a.values())))
    print('ATTEMPT5 UNCERTAINTY COMMON SELF-TEST: PASS')
    print('Frozen D1 logit-margin ranking : PASS')
    print('Mondrian quantile construction : PASS')
    print('Protected benchmark            : NOT ACCESSED')
if __name__=='__main__': self_test()
