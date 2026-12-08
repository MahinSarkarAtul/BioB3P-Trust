#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4C Nested TabPFN-3 Modern Challenger v1.0

PRE-LOCKED branches
-------------------
M0: v3 default checkpoint + MI700 + SCALED input (controlled T4-preprocessing comparison)
M1: v3 default checkpoint + MI700 + UNSCALED input (official-style no external scaling)
M2: v3 binary-specialized checkpoint + MI700 + UNSCALED input
M3: v3 binary-specialized checkpoint + 5x Stability-MI700 + UNSCALED input

All branches:
* B-PRIMARY development only (7121 = 341 positive + 6780 negative)
* FULL training distribution; no class weights/undersampling
* 3 screening seeds x 5 outer folds x 3 inner folds
* threshold selected from inner OOF only by MCC
* protected 85+85 test is never loaded or referenced
* atomic inner and branch checkpoints; Ctrl+C resume safe
* no automatic scientific-setting change after OOM

Run order
---------
python code/36_stage4c_nested_tabpfn3_modern_v1.py --preflight-only
python code/36_stage4c_nested_tabpfn3_modern_v1.py --seeds 101 --outer-folds 1
python code/36_stage4c_nested_tabpfn3_modern_v1.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as md
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "2")  # performance-only built-model cache; two locked checkpoints

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"
EXPECTED_ROWS=7121; EXPECTED_POS=341; EXPECTED_NEG=6780; EXPECTED_FUSED=2121; EXPECTED_RAW_NAN=72
EXPECTED_DATASET_SIGNATURE="a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_TABPFN="8.4.0"
SEEDS=[101,202,303]; N_OUTER=5; N_INNER=3; K=700; STAB_REPEATS=5; STAB_FRAC=0.80
THRESHOLD_GRID=np.linspace(0.05,0.95,181)
BRANCHES={
 "M0":{"checkpoint":"v3_default","selector":"MI700","model_input":"scaled"},
 "M1":{"checkpoint":"v3_default","selector":"MI700","model_input":"unscaled"},
 "M2":{"checkpoint":"v3_binary","selector":"MI700","model_input":"unscaled"},
 "M3":{"checkpoint":"v3_binary","selector":"STABMI700","model_input":"unscaled"},
}
CORE_METRICS=["mcc","auprc","auroc","balanced_accuracy","sensitivity","specificity","precision","npv","f1","accuracy","brier"]

# ---------- integrity utilities ----------
def sha256_file(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def sha256_text(s:str)->str:return hashlib.sha256(s.encode()).hexdigest()
def canonical_hash(o)->str:return sha256_text(json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True))
def atomic_json(path:Path,obj)->None:
 path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f".tmp.{os.getpid()}"); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n"); os.replace(tmp,path)
def atomic_npz(path:Path,**arrays)->None:
 path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f".tmp.{os.getpid()}.npz"); np.savez_compressed(tmp,**arrays); os.replace(tmp,path)
def require(path:Path,label:str)->None:
 if not path.is_file(): raise FileNotFoundError(f"Missing {label}: {path}")
def hms(sec:float)->str:
 if not np.isfinite(sec) or sec<0:return "--:--:--"
 sec=int(round(sec)); h,rem=divmod(sec,3600); m,s=divmod(rem,60); return f"{h:02d}:{m:02d}:{s:02d}"
def stable_seed(*parts:int)->int:
 v=int(hashlib.sha256("|".join(map(str,map(int,parts))).encode()).hexdigest()[:8],16); return int(v%2_000_000_000+1)
def index_hash(idx:np.ndarray)->str:return hashlib.sha256(np.asarray(idx,dtype=np.int64).tobytes()).hexdigest()
def dataset_signature(df:pd.DataFrame)->str:
 lines=[f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}" for r in df.itertuples(index=False)]
 return sha256_text("\n".join(lines)+"\n")

# ---------- metrics ----------
def choose_threshold(y_true,prob)->float:
 best=None
 for t in THRESHOLD_GRID:
  pred=(np.asarray(prob)>=t).astype(np.int8); m=float(matthews_corrcoef(y_true,pred)); key=(m,-abs(float(t)-0.5),-float(t))
  if best is None or key>best[0]: best=(key,float(t))
 if best is None: raise RuntimeError('Threshold selection failed')
 return best[1]
def metric_dict_from_labels(y_true,prob,pred)->dict:
 y_true=np.asarray(y_true,dtype=np.int8); prob=np.asarray(prob,float); pred=np.asarray(pred,dtype=np.int8)
 if prob.shape!=y_true.shape or pred.shape!=y_true.shape or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)): raise ValueError('Invalid metric arrays/probabilities')
 tn,fp,fn,tp=confusion_matrix(y_true,pred,labels=[0,1]).ravel()
 return {"mcc":float(matthews_corrcoef(y_true,pred)),"auprc":float(average_precision_score(y_true,prob)),"auroc":float(roc_auc_score(y_true,prob)),"balanced_accuracy":float(balanced_accuracy_score(y_true,pred)),"sensitivity":float(tp/(tp+fn)) if tp+fn else float('nan'),"specificity":float(tn/(tn+fp)) if tn+fp else float('nan'),"precision":float(precision_score(y_true,pred,zero_division=0)),"npv":float(tn/(tn+fn)) if tn+fn else float('nan'),"f1":float(f1_score(y_true,pred,zero_division=0)),"accuracy":float(accuracy_score(y_true,pred)),"brier":float(brier_score_loss(y_true,prob)),"tp":int(tp),"tn":int(tn),"fp":int(fp),"fn":int(fn)}
def metric_dict(y_true,prob,threshold)->dict:
 pred=(np.asarray(prob)>=threshold).astype(np.int8); out=metric_dict_from_labels(y_true,prob,pred); out['threshold']=float(threshold); return out
def t_ci95(values:Sequence[float])->tuple[float,float]:
 x=np.asarray(values,float); x=x[np.isfinite(x)]
 if len(x)<2:return float('nan'),float('nan')
 mean=float(x.mean()); sd=float(x.std(ddof=1)); half=float(student_t.ppf(.975,df=len(x)-1)*sd/math.sqrt(len(x))); return mean-half,mean+half

# ---------- lock/data ----------
def load_lock(root:Path,runner:Path)->dict:
 p=root/'locks/stage4c_tabpfn3_modern_v1/STAGE4C_TABPFN3_MODERN_EXECUTION_LOCK_v1.0.json'; require(p,'Stage 4C execution lock'); lock=json.loads(p.read_text())
 recorded=lock.get('execution_lock_sha256'); tmp=dict(lock); tmp.pop('execution_lock_sha256',None)
 if recorded!=canonical_hash(tmp): raise RuntimeError('Stage 4C lock self-hash mismatch')
 if lock.get('status')!='LOCKED_BEFORE_TABPFN3_RESULTS': raise RuntimeError('Wrong Stage 4C lock status')
 if lock.get('protected_test_loaded') is not False: raise RuntimeError('Protected-test lock violation')
 expected=lock['artifact_sha256'].get(str(runner.relative_to(root)))
 if expected!=sha256_file(runner): raise RuntimeError('Runner changed after lock; version a new protocol instead of editing in place')
 if md.version('tabpfn')!=EXPECTED_TABPFN: raise RuntimeError(f"TabPFN distribution drift: {md.version('tabpfn')} != {EXPECTED_TABPFN}")
 if [b['id'] for b in lock['branches']]!=list(BRANCHES): raise RuntimeError('Locked branch universe changed')
 return lock

def load_data(root:Path,lock:dict):
 manifest=root/'cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv'; fused=root/'cache/stage4b3b_fusion2121_v1/FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy'; namesp=root/'cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json'
 for p in [manifest,fused,namesp]:
  require(p,str(p)); rel=str(p.relative_to(root)); expected=lock['artifact_sha256'].get(rel)
  if expected is None or sha256_file(p)!=expected: raise RuntimeError(f'Locked development artifact drift: {rel}')
 df=pd.read_csv(manifest)
 if len(df)!=EXPECTED_ROWS or df.row_index.astype(int).tolist()!=list(range(EXPECTED_ROWS)) or set(df.source_split.astype(str))!={"B-PRIMARY-development"}: raise RuntimeError('Development manifest/order/split contract changed')
 if dataset_signature(df)!=EXPECTED_DATASET_SIGNATURE: raise RuntimeError('Dataset signature changed')
 y=df.label.to_numpy(np.int8)
 if int((y==1).sum())!=EXPECTED_POS or int((y==0).sum())!=EXPECTED_NEG: raise RuntimeError('Class count changed')
 X=np.load(fused,mmap_mode='r')
 if X.shape!=(EXPECTED_ROWS,EXPECTED_FUSED): raise RuntimeError(f'Fusion shape changed: {X.shape}')
 if int(np.isnan(X).sum())!=EXPECTED_RAW_NAN or int(np.isinf(X).sum())!=0: raise RuntimeError('Fusion NaN/Inf contract changed')
 nobj=json.loads(namesp.read_text()); names=nobj['feature_names'] if isinstance(nobj,dict) else nobj
 if len(names)!=EXPECTED_FUSED or len(set(names))!=EXPECTED_FUSED: raise RuntimeError('Feature-name contract changed')
 return df,X,y,list(map(str,names))

# ---------- feature selection ----------
def _base_impute_variance(Xtr_raw,Xva_raw,names):
 imp=SimpleImputer(strategy='constant',fill_value=0.0,keep_empty_features=True); Xtr_i=imp.fit_transform(np.asarray(Xtr_raw)); Xva_i=imp.transform(np.asarray(Xva_raw))
 var=VarianceThreshold(0.0); Xtr_v=var.fit_transform(Xtr_i); Xva_v=var.transform(Xva_i); kept=np.flatnonzero(var.get_support())
 if len(kept)<K: raise RuntimeError(f'Variance filter left {len(kept)} features < K={K}')
 return Xtr_v,Xva_v,kept,np.asarray(names,dtype=object)[kept]

def fit_mi_view(Xtr_raw,ytr,Xva_raw,names,mi_seed):
 Xtr_v,Xva_v,kept,kept_names=_base_impute_variance(Xtr_raw,Xva_raw,names)
 scaler=StandardScaler(); Xtr_s=scaler.fit_transform(Xtr_v); Xva_s=scaler.transform(Xva_v)
 mi=mutual_info_classif(Xtr_s,ytr,random_state=int(mi_seed))
 if len(mi)!=Xtr_s.shape[1] or not np.isfinite(mi).all(): raise RuntimeError('MI produced invalid scores')
 order=np.lexsort((kept,-mi)); top=order[:K]; src=kept[top]
 if len(np.unique(src))!=K: raise RuntimeError('MI selected duplicate source indices')
 return {'scaled_train':Xtr_s[:,top].astype(np.float32,copy=False),'scaled_val':Xva_s[:,top].astype(np.float32,copy=False),'unscaled_train':Xtr_v[:,top].astype(np.float32,copy=False),'unscaled_val':Xva_v[:,top].astype(np.float32,copy=False),'top_original':src.astype(np.int64),'top_names':kept_names[top].tolist(),'variance_kept':int(len(kept)),'selector':'MI700'}

def _percentile_scores(scores,src_idx):
 order=np.lexsort((np.asarray(src_idx),-np.asarray(scores,float))); p=len(order); out=np.empty(p,float)
 if p==1: out[order[0]]=1.0; return out
 vals=np.linspace(1.0,0.0,p); out[order]=vals; return out

def fit_stabmi_view(Xtr_raw,ytr,Xva_raw,names,base_seed):
 Xtr_v,Xva_v,kept,kept_names=_base_impute_variance(Xtr_raw,Xva_raw,names); p=Xtr_v.shape[1]
 freq=np.zeros(p,np.int16); pct=np.zeros((STAB_REPEATS,p),np.float32); raw=np.zeros((STAB_REPEATS,p),np.float32)
 for r in range(STAB_REPEATS):
  rs=stable_seed(base_seed,r,8801); splitter=StratifiedShuffleSplit(n_splits=1,train_size=STAB_FRAC,random_state=rs); sub,_=next(splitter.split(np.zeros(len(ytr)),ytr))
  sc=StandardScaler(); Xs=sc.fit_transform(Xtr_v[sub]); mi=mutual_info_classif(Xs,ytr[sub],random_state=stable_seed(base_seed,r,8802))
  if not np.isfinite(mi).all(): raise RuntimeError('Stability MI produced non-finite scores')
  raw[r]=mi.astype(np.float32); pct[r]=_percentile_scores(mi,kept).astype(np.float32); top=np.lexsort((kept,-mi))[:K]; freq[top]+=1
 med=np.median(pct,axis=0); meanpct=pct.mean(axis=0); meanraw=raw.mean(axis=0)
 order=np.lexsort((kept,-meanraw,-meanpct,-med,-freq)); top=order[:K]; src=kept[top]
 if len(np.unique(src))!=K: raise RuntimeError('STABMI selected duplicate source indices')
 return {'scaled_train':None,'scaled_val':None,'unscaled_train':Xtr_v[:,top].astype(np.float32,copy=False),'unscaled_val':Xva_v[:,top].astype(np.float32,copy=False),'top_original':src.astype(np.int64),'top_names':kept_names[top].tolist(),'variance_kept':int(len(kept)),'selector':'STABMI700','selection_frequency_selected':freq[top].astype(np.int16),'median_percentile_selected':med[top].astype(np.float32),'mean_percentile_selected':meanpct[top].astype(np.float32)}

# ---------- views ----------
def build_views(outer_tr,outer_va,seed,fold,X,y,names):
 inner=StratifiedKFold(N_INNER,shuffle=True,random_state=seed+fold*10000+17); inner_items=[]; t0=time.time()
 print('  PREPROCESS: train-only MI700 + Stability-MI700 views for 3 inner folds...',flush=True)
 for i,(trloc,valoc) in enumerate(inner.split(np.zeros(len(outer_tr)),y[outer_tr]),start=1):
  tri=outer_tr[trloc]; vai=outer_tr[valoc]
  mi=fit_mi_view(X[tri],y[tri],X[vai],names,stable_seed(seed,fold,i,4101)); st=fit_stabmi_view(X[tri],y[tri],X[vai],names,stable_seed(seed,fold,i,4201))
  inner_items.append({'inner_fold':i,'tr_local':trloc,'va_local':valoc,'mi':mi,'stab':st})
  print(f"    inner {i}/{N_INNER}: train={len(tri)} val={len(vai)} | kept={mi['variance_kept']} | MI={K} | STABMI={K}",flush=True)
 outer_mi=fit_mi_view(X[outer_tr],y[outer_tr],X[outer_va],names,stable_seed(seed,fold,5101)); outer_st=fit_stabmi_view(X[outer_tr],y[outer_tr],X[outer_va],names,stable_seed(seed,fold,5201))
 print(f'  PREPROCESS complete in {hms(time.time()-t0)}',flush=True)
 return inner_items,{'mi':outer_mi,'stab':outer_st}

def branch_arrays(item,bid):
 b=BRANCHES[bid]; view=item['mi'] if b['selector']=='MI700' else item['stab']; prefix='scaled' if b['model_input']=='scaled' else 'unscaled'; return view[f'{prefix}_train'],view[f'{prefix}_val'],view

# ---------- TabPFN ----------
def make_model(lock,bid,model_seed):
 from tabpfn import TabPFNClassifier
 b=BRANCHES[bid]; cp=lock['tabpfn3']['checkpoint'][b['checkpoint']]['path']
 return TabPFNClassifier(model_path=cp,n_estimators=int(lock['tabpfn3']['base_n_estimators']),auto_scale_n_estimators=True,device='cuda',fit_mode='low_memory',memory_saving_mode=True,inference_precision='auto',balance_probabilities=False,average_before_softmax=False,random_state=int(model_seed),show_progress_bar=False,n_preprocessing_jobs=1)

def fit_predict(lock,bid,Xtr,ytr,Xva,model_seed):
 if Xtr.shape[1]!=K or Xva.shape[1]!=K: raise RuntimeError(f'{bid}: model input must have exactly {K} features')
 if not np.isfinite(Xtr).all() or not np.isfinite(Xva).all(): raise RuntimeError(f'{bid}: model input contains NaN/Inf after frozen preprocessing')
 model=None
 try:
  gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); model=make_model(lock,bid,model_seed); model.fit(Xtr,ytr); prob=np.asarray(model.predict_proba(Xva)[:,1],float); peak=float(torch.cuda.max_memory_allocated()/(1024**2)); actual_n=int(getattr(model,'n_estimators_',getattr(model,'n_estimators',-1)))
 except torch.OutOfMemoryError as exc:
  peak=float(torch.cuda.max_memory_allocated()/(1024**2)); raise RuntimeError(f'CUDA OOM under LOCKED Stage 4C branch {bid} (torch peak allocated ~{peak:.0f} MiB). No automatic change was applied; completed checkpoints are safe.') from exc
 finally:
  if model is not None: del model
  gc.collect(); torch.cuda.empty_cache()
 if prob.shape!=(len(Xva),) or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)): raise RuntimeError(f'{bid}: invalid probabilities')
 return prob,peak,actual_n

# ---------- resume paths ----------
def branch_dir(result_root,seed,fold):return result_root/'checkpoints'/f'seed_{seed:04d}'/f'fold_{fold:02d}'
def final_paths(result_root,seed,fold,bid):d=branch_dir(result_root,seed,fold); return d/f'{bid}.json',d/f'{bid}.npz'
def state_paths(result_root,seed,fold,bid):d=branch_dir(result_root,seed,fold); return d/f'{bid}_STATE.json',d/f'{bid}_STATE.npz'
def valid_final(p,lock_sha,trh,vah,bid):
 if not p.is_file():return None
 try:
  o=json.loads(p.read_text());
  if o.get('status')!='PASS' or o.get('stage')!='4C' or o.get('execution_lock_sha256')!=lock_sha or o.get('outer_train_hash')!=trh or o.get('outer_val_hash')!=vah or o.get('branch')!=bid:return None
  return o
 except Exception:return None

def load_state(result_root,seed,fold,bid,lock_sha,trh,n):
 js,npz=state_paths(result_root,seed,fold,bid); oof=np.full(n,np.nan,float); done=np.zeros(N_INNER,np.int8); meta=[]
 if js.is_file() and npz.is_file():
  try:
   o=json.loads(js.read_text())
   if o.get('execution_lock_sha256')==lock_sha and o.get('outer_train_hash')==trh and o.get('branch')==bid:
    with np.load(npz) as a: o2=np.asarray(a['inner_oof'],float); d2=np.asarray(a['inner_done'],np.int8)
    if o2.shape==oof.shape and d2.shape==done.shape:oof,done,meta=o2,d2,list(o.get('inner_meta',[]))
  except Exception:pass
 return js,npz,oof,done,meta
def save_state(js,npz,lock_sha,trh,bid,oof,done,meta):
 atomic_npz(npz,inner_oof=oof,inner_done=done); atomic_json(js,{'status':'IN_PROGRESS','execution_lock_sha256':lock_sha,'outer_train_hash':trh,'branch':bid,'inner_meta':meta})

def evaluate_branch(inner_items,outer_views,outer_tr,outer_va,y,seed,fold,bid,lock,result_root):
 lock_sha=lock['execution_lock_sha256']; trh,vah=index_hash(outer_tr),index_hash(outer_va); fj,fn=final_paths(result_root,seed,fold,bid); existing=valid_final(fj,lock_sha,trh,vah,bid)
 if existing is not None and fn.is_file(): print(f'REUSE seed={seed} fold={fold} branch={bid}',flush=True); return existing
 js,snpz,oof,done,meta=load_state(result_root,seed,fold,bid,lock_sha,trh,len(outer_tr)); t0=time.time()
 for i,item in enumerate(inner_items,start=1):
  if done[i-1]==1: print(f'    inner {i}/{N_INNER}: REUSE',flush=True); continue
  Xtr,Xva,_=branch_arrays(item,bid); ytr=y[outer_tr[item['tr_local']]]; ms=stable_seed(seed,fold,i,6000+int(bid[1:]))
  print(f'    inner {i}/{N_INNER}: fit train={len(ytr)} val={len(Xva)} features={K}',flush=True); p,peak,actual_n=fit_predict(lock,bid,Xtr,ytr,Xva,ms); oof[item['va_local']]=p; done[i-1]=1
  meta=[m for m in meta if int(m.get('inner_fold',-1))!=i]; meta.append({'inner_fold':i,'model_seed':ms,'peak_cuda_allocated_mib':peak,'actual_n_estimators':actual_n}); meta.sort(key=lambda z:z['inner_fold']); save_state(js,snpz,lock_sha,trh,bid,oof,done,meta)
 if np.isnan(oof).any() or np.isinf(oof).any(): raise RuntimeError(f'{bid}: inner OOF incomplete')
 th=choose_threshold(y[outer_tr],oof); inner_metrics=metric_dict(y[outer_tr],oof,th); b=BRANCHES[bid]; v=outer_views['mi'] if b['selector']=='MI700' else outer_views['stab']; prefix='scaled' if b['model_input']=='scaled' else 'unscaled'; Xtr=v[f'{prefix}_train']; Xva=v[f'{prefix}_val']; ms=stable_seed(seed,fold,9000+int(bid[1:]))
 print(f'    OUTER: train={len(outer_tr)} val={len(outer_va)} features={K} threshold={th:.3f}',flush=True); p,peak,actual_n=fit_predict(lock,bid,Xtr,y[outer_tr],Xva,ms); pred=(p>=th).astype(np.int8); om=metric_dict_from_labels(y[outer_va],p,pred); om['threshold']=float(th)
 arrays={'outer_val_indices':np.asarray(outer_va,np.int64),'outer_probabilities':p.astype(np.float64),'outer_pred_labels':pred,'selected_source_indices':np.asarray(v['top_original'],np.int64)}
 if b['selector']=='STABMI700': arrays.update({'selected_stability_frequency':np.asarray(v['selection_frequency_selected'],np.int16),'selected_stability_median_percentile':np.asarray(v['median_percentile_selected'],np.float32)})
 atomic_npz(fn,**arrays)
 obj={'status':'PASS','stage':'4C','version':'1.0','completed_local':datetime.now().astimezone().isoformat(timespec='seconds'),'execution_lock_sha256':lock_sha,'seed':int(seed),'outer_fold':int(fold),'outer_train_hash':trh,'outer_val_hash':vah,'branch':bid,'branch_spec':b,'inner_threshold':float(th),'inner_metrics':inner_metrics,'outer_metrics':om,'outer_train_rows_model':int(len(outer_tr)),'outer_validation_rows':int(len(outer_va)),'feature_count_model':K,'model_seed':ms,'actual_n_estimators':actual_n,'selected_source_indices':np.asarray(v['top_original'],int).tolist(),'selected_feature_names':list(v['top_names']),'inner_meta':meta,'peak_outer_cuda_allocated_mib':peak,'elapsed_seconds':round(time.time()-t0,3),'protected_test_loaded':False}
 if b['selector']=='STABMI700': obj['selected_stability_frequency']=np.asarray(v['selection_frequency_selected'],int).tolist()
 atomic_json(fj,obj); print(f"PASS seed={seed} fold={fold} branch={bid} MCC={om['mcc']:.4f} AUPRC={om['auprc']:.4f} AUROC={om['auroc']:.4f} Sens={om['sensitivity']:.4f} Spec={om['specificity']:.4f} | time={hms(obj['elapsed_seconds'])} | CUDA-alloc-peak={peak:.0f} MiB | n_est={actual_n}",flush=True); return obj

# ---------- parent / aggregate ----------
def load_parent_t4(root,lock):
 p=root/'results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv'; rel=str(p.relative_to(root)); require(p,'parent T4 metrics')
 if sha256_file(p)!=lock['artifact_sha256'][rel]: raise RuntimeError('Parent T4 metrics drift after Stage4C lock')
 d=pd.read_csv(p); d=d[d.seed.astype(int).isin(SEEDS)].copy();
 if len(d)!=15 or set(d.branch.astype(str))!={'T4'}: raise RuntimeError('Parent T4 comparison universe is not exactly 15 screening folds')
 return d

def feature_family(name):return 'RichRep' if str(name).startswith('RICHREP::') or str(name).startswith('RichRep::') else ('ESM2' if str(name).startswith('ESM') else 'OTHER')
def aggregate(root,result_root,audit_root,lock,manifest,y,names):
 records=[]; oof_rows=[]; counts=defaultdict(Counter); srcidx=defaultdict(dict); overlap=[]
 for seed in SEEDS:
  skf=StratifiedKFold(N_OUTER,shuffle=True,random_state=seed)
  splits=list(skf.split(np.zeros(len(y)),y))
  for fold,(tr,va) in enumerate(splits,start=1):
   selected={}
   for bid in BRANCHES:
    fj,fn=final_paths(result_root,seed,fold,bid); obj=valid_final(fj,lock['execution_lock_sha256'],index_hash(tr),index_hash(va),bid)
    if obj is None or not fn.is_file():continue
    om=obj['outer_metrics']; records.append({'branch':bid,**BRANCHES[bid],'seed':seed,'outer_fold':fold,'threshold':float(obj['inner_threshold']),**{k:om[k] for k in CORE_METRICS+['tp','tn','fp','fn']},'peak_cuda_allocated_mib':float(obj['peak_outer_cuda_allocated_mib']),'elapsed_seconds':float(obj['elapsed_seconds']),'actual_n_estimators':int(obj.get('actual_n_estimators',-1))})
    with np.load(fn) as a:
     idx=np.asarray(a['outer_val_indices'],np.int64); prob=np.asarray(a['outer_probabilities'],float); pred=np.asarray(a['outer_pred_labels'],np.int8); sel=np.asarray(a['selected_source_indices'],np.int64)
    if not np.array_equal(idx,np.asarray(va,np.int64)): raise RuntimeError(f'Outer index mismatch {seed}/{fold}/{bid}')
    selected[bid]=set(sel.tolist())
    for s in sel:
     nm=names[int(s)]; counts[bid][nm]+=1; srcidx[bid][nm]=int(s)
    for ii,pp,pr in zip(idx,prob,pred): oof_rows.append({'branch':bid,'seed':seed,'outer_fold':fold,'row_index':int(ii),'row_id':str(manifest.iloc[ii].row_id),'label':int(y[ii]),'probability':float(pp),'pred_label':int(pr),'threshold':float(obj['inner_threshold'])})
   if 'M2' in selected and 'M3' in selected:
    inter=len(selected['M2']&selected['M3']); union=len(selected['M2']|selected['M3']); overlap.append({'seed':seed,'outer_fold':fold,'intersection':inter,'union':union,'jaccard':inter/union,'m2_only':len(selected['M2']-selected['M3']),'m3_only':len(selected['M3']-selected['M2'])})
 rec=pd.DataFrame(records).sort_values(['seed','outer_fold','branch']).reset_index(drop=True) if records else pd.DataFrame(); oof=pd.DataFrame(oof_rows).sort_values(['branch','seed','row_index']).reset_index(drop=True) if oof_rows else pd.DataFrame()
 recp=result_root/'STAGE4C_OUTER_METRICS.csv'; oofp=result_root/'STAGE4C_OOF_PREDICTIONS.csv'; result_root.mkdir(parents=True,exist_ok=True); rec.to_csv(recp,index=False); oof.to_csv(oofp,index=False)
 summary=[]
 if len(rec):
  for bid,g in rec.groupby('branch',sort=True):
   row={'branch':bid,**BRANCHES[bid],'outer_fold_evaluations':len(g)}
   for m in CORE_METRICS:
    vals=g[m].astype(float).to_numpy(); lo,hi=t_ci95(vals); row[f'{m}_mean']=vals.mean(); row[f'{m}_sd']=vals.std(ddof=1) if len(vals)>1 else np.nan; row[f'{m}_ci95_low']=lo; row[f'{m}_ci95_high']=hi
   row['threshold_mean']=g.threshold.mean(); row['threshold_sd']=g.threshold.std(ddof=1); row['peak_cuda_allocated_mib_max']=g.peak_cuda_allocated_mib.max(); row['elapsed_seconds_mean']=g.elapsed_seconds.mean(); summary.append(row)
 sumdf=pd.DataFrame(summary)
 if len(sumdf): sumdf=sumdf.sort_values(['mcc_mean','auprc_mean','auroc_mean','mcc_sd','branch'],ascending=[False,False,False,True,True]).reset_index(drop=True)
 sump=result_root/'TABLE_STAGE4C_NESTED_SUMMARY.csv'; sumdf.to_csv(sump,index=False)
 # pooled OOF by seed only when full 5-fold coverage exists for that seed/branch
 pooled=[]
 if len(oof):
  for (bid,seed),g in oof.groupby(['branch','seed'],sort=True):
   if len(g)!=EXPECTED_ROWS or g.row_index.nunique()!=EXPECTED_ROWS:continue
   calc=metric_dict_from_labels(g.label.to_numpy(np.int8),g.probability.to_numpy(float),g.pred_label.to_numpy(np.int8)); pooled.append({'branch':bid,'seed':int(seed),**{k:calc[k] for k in CORE_METRICS+['tp','tn','fp','fn']}})
 pd.DataFrame(pooled).to_csv(result_root/'TABLE_STAGE4C_POOLED_OOF_BY_SEED.csv',index=False)
 # feature frequency
 fr=[]
 for bid in BRANCHES:
  nfold=int((rec.branch==bid).sum()) if len(rec) else 0
  for nm,c in counts[bid].items(): fr.append({'branch':bid,'source_feature_index':srcidx[bid][nm],'feature_name':nm,'feature_family':feature_family(nm),'outer_folds_selected':c,'selection_frequency':c/nfold if nfold else np.nan})
 freq=pd.DataFrame(fr)
 if len(freq):freq=freq.sort_values(['branch','outer_folds_selected','feature_name'],ascending=[True,False,True])
 freq.to_csv(result_root/'TABLE_STAGE4C_FEATURE_FREQUENCY.csv',index=False)
 pd.DataFrame(overlap).to_csv(result_root/'TABLE_STAGE4C_MI_VS_STABMI_OVERLAP.csv',index=False)
 # paired descriptive deltas versus frozen T4 on same folds
 parent=load_parent_t4(root,lock); paired=[]
 for bid in BRANCHES:
  g=rec[rec.branch==bid]
  merged=parent.merge(g,on=['seed','outer_fold'],suffixes=('_t4','_modern'))
  if not len(merged):continue
  row={'branch':bid,'pairs':len(merged)}
  for m in ['mcc','auprc','auroc','balanced_accuracy','sensitivity','specificity','brier']:
   d=merged[f'{m}_modern'].to_numpy(float)-merged[f'{m}_t4'].to_numpy(float); row[f'{m}_delta_mean']=d.mean(); row[f'{m}_delta_sd']=d.std(ddof=1) if len(d)>1 else np.nan; row[f'{m}_wins']=int((d>1e-12).sum()) if m!='brier' else int((d<-1e-12).sum()); row[f'{m}_ties']=int((np.abs(d)<=1e-12).sum()); row[f'{m}_losses']=len(d)-row[f'{m}_wins']-row[f'{m}_ties']
  paired.append(row)
 pd.DataFrame(paired).to_csv(result_root/'TABLE_STAGE4C_PAIRED_VS_T4.csv',index=False)
 # integrity
 full_expected=len(SEEDS)*N_OUTER*len(BRANCHES); full=(len(rec)==full_expected)
 integrity={'stage':'4C','status':'PASS' if full else 'PARTIAL_PASS','outer_records':int(len(rec)),'outer_records_expected_full':full_expected,'oof_records':int(len(oof)),'oof_records_expected_full':EXPECTED_ROWS*len(SEEDS)*len(BRANCHES),'duplicate_branch_seed_row':int(oof.duplicated(['branch','seed','row_index']).sum()) if len(oof) else 0,'protected_test_loaded':False,'branches':list(BRANCHES),'seeds':SEEDS,'winner_if_full':None}
 if full:
  if len(oof)!=EXPECTED_ROWS*len(SEEDS)*len(BRANCHES) or integrity['duplicate_branch_seed_row']!=0: raise RuntimeError('Full-run OOF integrity failure')
  for (bid,seed),g in oof.groupby(['branch','seed']):
   if len(g)!=EXPECTED_ROWS or g.row_index.nunique()!=EXPECTED_ROWS: raise RuntimeError(f'Incomplete OOF coverage {bid}/{seed}')
  if len(sumdf)!=len(BRANCHES): raise RuntimeError('Full summary missing branch')
  winner=str(sumdf.iloc[0].branch); integrity['winner_if_full']=winner
 atomic_json(audit_root/'STAGE4C_INTEGRITY_REPORT.json',integrity)
 return integrity,sumdf

# ---------- self-test / CLI ----------
def logic_self_test():
 rng=np.random.default_rng(7); n=320; p=900; X=rng.normal(size=(n,p)).astype(np.float32); y=np.zeros(n,np.int8); y[:40]=1; rng.shuffle(y); X[y==1,:8]+=1.2; X[0,20]=np.nan
 tr=np.arange(0,240); va=np.arange(240,320); names=[f'F{i}' for i in range(p)]
 a=fit_mi_view(X[tr],y[tr],X[va],names,11); b=fit_stabmi_view(X[tr],y[tr],X[va],names,22); b2=fit_stabmi_view(X[tr],y[tr],X[va],names,22)
 assert a['unscaled_train'].shape==(240,K) and a['scaled_val'].shape==(80,K); assert b['unscaled_train'].shape==(240,K); assert np.array_equal(b['top_original'],b2['top_original']); assert len(set(b['top_original'].tolist()))==K
 prob=np.clip(0.1+0.8*y[tr]+rng.normal(0,.05,len(tr)),0,1); th=choose_threshold(y[tr],prob); m=metric_dict(y[tr],prob,th); assert m['mcc']>.8
 print('STAGE 4C LOGIC SELF-TEST: PASS')

def parse_ints(s):return [int(x) for x in s.split(',') if x.strip()]
def parse_branches(s):
 out=[x.strip() for x in s.split(',') if x.strip()]; bad=[x for x in out if x not in BRANCHES]
 if bad:raise ValueError(f'Unknown branches: {bad}')
 return out

def main()->int:
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT_DEFAULT); ap.add_argument('--seeds',default=','.join(map(str,SEEDS))); ap.add_argument('--outer-folds',default='1,2,3,4,5'); ap.add_argument('--branches',default=','.join(BRANCHES)); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--logic-self-test',action='store_true'); a=ap.parse_args()
 if a.logic_self_test:logic_self_test(); return 0
 root=a.root.expanduser().resolve(); runner=Path(__file__).resolve(); lock=load_lock(root,runner); manifest,X,y,names=load_data(root,lock); seeds=parse_ints(a.seeds); folds=parse_ints(a.outer_folds); bids=parse_branches(a.branches)
 if not set(seeds)<=set(SEEDS) or not set(folds)<=set(range(1,N_OUTER+1)):raise RuntimeError('Requested seed/fold outside locked Stage4C universe')
 result=root/'results/stage4c_tabpfn3_modern_v1'; audit=root/'audits/stage4c_tabpfn3_modern_v1'; result.mkdir(parents=True,exist_ok=True); audit.mkdir(parents=True,exist_ok=True)
 print('='*112); print('STAGE 4C NESTED TABPFN-3 MODERN CHALLENGER'); print('='*112); print(f'Root              : {root}'); print(f'Seeds             : {seeds}'); print(f'Outer folds       : {folds}'); print(f'Branches          : {bids}'); print(f'TabPFN            : distribution {md.version("tabpfn")}, explicit v3 checkpoints'); print('Scientific config : base n_estimators=8, auto_scale=True, fit_mode=low_memory, memory_saving=True'); print('Feature selection : MI700 and 5x Stability-MI700; training-partition only'); print('Protected test    : NOT LOADED / no protected-test path exists in this runner'); print(f'Rows              : {len(y)} ({int((y==1).sum())} positive + {int((y==0).sum())} negative)'); print(f'Fusion            : {X.shape}, raw NaN={int(np.isnan(X).sum())}, raw Inf={int(np.isinf(X).sum())}'); print('PREFLIGHT         : PASS')
 if a.preflight_only:return 0
 # Determine reusable requested finals
 requested=[]; reusable=0
 split_cache={}
 for seed in seeds:
  splits=list(StratifiedKFold(N_OUTER,shuffle=True,random_state=seed).split(np.zeros(len(y)),y)); split_cache[seed]=splits
  for fold in folds:
   tr,va=splits[fold-1]
   for bid in bids:
    requested.append((seed,fold,bid))
    fj,fn=final_paths(result,seed,fold,bid)
    if valid_final(fj,lock['execution_lock_sha256'],index_hash(tr),index_hash(va),bid) is not None and fn.is_file():reusable+=1
 print(f'Tasks             : {len(requested)} requested, {len(requested)-reusable} pending, {reusable} reusable')
 start=time.time(); completed_new=0; durations=[]
 for seed in seeds:
  for fold in folds:
   tr,va=split_cache[seed][fold-1]; pending=[]
   for bid in bids:
    fj,fn=final_paths(result,seed,fold,bid)
    if valid_final(fj,lock['execution_lock_sha256'],index_hash(tr),index_hash(va),bid) is None or not fn.is_file():pending.append(bid)
   if not pending:
    print(f'\nSEED {seed} | OUTER FOLD {fold}/{N_OUTER} | all requested branches reusable'); continue
   print('\n'+'-'*112); print(f'SEED {seed} | OUTER FOLD {fold}/{N_OUTER} | train={len(tr)} val={len(va)} | pending={pending}'); print('-'*112)
   inner_items,outer_views=build_views(tr,va,seed,fold,X,y,names)
   for bid in bids:
    fj,fn=final_paths(result,seed,fold,bid); pre=valid_final(fj,lock['execution_lock_sha256'],index_hash(tr),index_hash(va),bid)
    if pre is not None and fn.is_file(): print(f'REUSE seed={seed} fold={fold} branch={bid}',flush=True); continue
    n=len(requested); ordinal=sum(1 for s,f,b in requested if (s<seed) or (s==seed and f<fold) or (s==seed and f==fold and list(bids).index(b)<=list(bids).index(bid)))
    print(f'[{ordinal:03d}/{n:03d}] START seed={seed} fold={fold} branch={bid} {BRANCHES[bid]}',flush=True); t=time.time(); evaluate_branch(inner_items,outer_views,tr,va,y,seed,fold,bid,lock,result); dt=time.time()-t; durations.append(dt); completed_new+=1; remain=(len(requested)-reusable)-completed_new; eta=np.mean(durations)*remain if durations else float('nan'); print(f'    GLOBAL elapsed={hms(time.time()-start)} | mean-new-task={hms(np.mean(durations))} | rough ETA={hms(eta)}',flush=True)
 integrity,sumdf=aggregate(root,result,audit,lock,manifest,y,names)
 print('\n'+'='*112); print(f"STAGE 4C NESTED TABPFN-3 MODERN: {integrity['status']}"); print('='*112)
 if len(sumdf): print(sumdf[['branch','checkpoint','selector','model_input','outer_fold_evaluations','mcc_mean','mcc_sd','auprc_mean','auroc_mean','sensitivity_mean','specificity_mean','brier_mean','peak_cuda_allocated_mib_max']].to_string(index=False))
 print(f"\nResults        : {result}"); print(f"Audits         : {audit}"); print('Protected test : False')
 if integrity['status']=='PASS': print(f"Screen winner   : {integrity['winner_if_full']} (locked primary rule: MCC, then AUPRC/AUROC ties)\nNEXT: generate Q1 tables/figures, then package evidence for audit before any 404/505 expansion.")
 else: print('NEXT: resume the same full command; completed atomic checkpoints will be reused.')
 return 0
if __name__=='__main__':raise SystemExit(main())
