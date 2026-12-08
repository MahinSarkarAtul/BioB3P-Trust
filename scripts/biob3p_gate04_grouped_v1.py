#!/usr/bin/env python3
"""Fixed, development-only grouped comparison. Reuse Gate03 v2 outer scores.
Run from scripts/ alongside the verified Gate03 v2 script. No protected inputs.
"""
import argparse, gc, hashlib, json, os, sys, time
from pathlib import Path
from datetime import datetime
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix, f1_score, brier_score_loss
import biob3p_gate03_pilot_v2 as base
BRANCHES=('fusion_tabpfn','esm_tabpfn','rich_tabpfn','fusion_logistic','length_logistic')
PILOT_LOCK='aa8784961a8c545c07afbbad3016e059565bc4427b1bca92e719e4685291b2bd'
PILOT_PRED='24e4abb1627ecb4f0952a35aac61f80a4bd6d3ebabf42dc78cea30eb2d6879e5'
sha=base.sha; require=base.require

def atomic_json(p,obj):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(tmp,p)
def atomic_npz(p,**kw):
 tmp=p.with_suffix('.tmp');
 with tmp.open('wb') as f: np.savez_compressed(f,**kw)
 os.replace(tmp,p)
def prob_check(p,n):
 require(p.shape==(n,) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)),'Invalid probability vector')
def split_jobs(folds,inn):
 for f in range(1,6):
  tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f)
  sub=inn[inn.outer_fold==f].sort_values('row_index')
  for k in range(1,4):
   yield f,k,sub.loc[sub.inner_fold!=k,'row_index'].to_numpy(int),sub.loc[sub.inner_fold==k,'row_index'].to_numpy(int)
  yield f,0,tr,va

def metrics(y,p,d,bio):
 tn,fp,fn,tp=map(int,confusion_matrix(y,d,labels=[0,1]).ravel());se=tp/(tp+fn);sp=tn/(tn+fp)
 return dict(n=len(y),positive=int(y.sum()),tn=tn,fp=fp,fn=fn,tp=tp,mcc=float(matthews_corrcoef(y,d)),target_mcc=float(bio.target_mcc(se,sp)),auroc=float(roc_auc_score(y,p)),auprc=float(average_precision_score(y,p)),target_auprc=float(bio.target_ap(y,p)),sensitivity=se,specificity=sp,balanced_accuracy=(se+sp)/2,f1=float(f1_score(y,d,zero_division=0)),brier=float(brier_score_loss(y,p)))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gate02',type=Path,required=True);ap.add_argument('--pilot',type=Path,required=True);a=ap.parse_args()
 root=a.root.resolve();g=a.gate02.resolve();pilot=a.pilot.resolve(); require(g.parent==root/'results' and pilot.parent==root/'results','Input paths outside results')
 for rel,h in base.FILES.items():require(sha(root/rel)==h,'Historical hash mismatch: '+rel)
 require(sha(pilot/'lock.json')==PILOT_LOCK and sha(pilot/'outer_pilot.npz')==PILOT_PRED,'Pilot hash mismatch')
 pl=json.loads((pilot/'lock.json').read_text());pr=json.loads((pilot/'report.json').read_text());require(pr['status']=='GROUPED_OUTER_PILOT_PASS' and pr['effective_n_estimators']==8 and pr['lock_sha256']==PILOT_LOCK and pr['prediction_npz_sha256']==PILOT_PRED,'Pilot report mismatch')
 require(pl['script_sha256']==sha(Path(base.__file__)),'Gate03 script hash mismatch')
 sh={n:sha(g/n) for n in ('groups.csv','outer_folds.csv','inner_folds.csv','report.json')};require(sh==pl['split_hashes'],'Saved split hashes differ from pilot')
 paths=list(base.FILES);m=pd.read_csv(root/paths[0]);y=m.label.to_numpy(int);require(len(y)==7121 and y.sum()==341,'Cohort mismatch')
 require(np.array_equal(m.row_index,np.arange(len(y))),'Manifest order')
 require(np.array_equal(m.canonical_sequence.map(lambda s:hashlib.sha256(str(s).encode()).hexdigest()),m.sequence_sha256),'Sequence hash mismatch')
 folds=base.read_splits(g,m);inn=pd.read_csv(g/'inner_folds.csv');groups=pd.read_csv(g/'groups.csv').sort_values('row_index').group.to_numpy(int)
 X=np.load(root/paths[1],mmap_mode='r',allow_pickle=False);names=base.read_feature_names(root/paths[2],2121);require(X.shape==(7121,2121),'Matrix shape mismatch')
 require(np.isnan(X[:,:841]).sum()==72 and np.isfinite(X[:,841:]).all() and not np.isinf(X).any(),'Matrix nonfinite audit mismatch')
 old=base.load_module(root/paths[3],'g04_original_stage4b3c');bio=base.load_module(root/paths[4],'g04_original_biofusion');require(old.dataset_signature(m)==base.DATASET,'Dataset signature mismatch')
 import torch
 env=bio.check_env();require(env==pl['environment'],'Environment differs from pilot');require(torch.cuda.is_available(),'CUDA unavailable')
 ck=Path.home()/'.cache/tabpfn/tabpfn-v2.6-classifier-v2.6_default.ckpt';require(sha(ck)==base.CK,'Checkpoint mismatch')
 require(pl['outer_fold']==3 and pl['K']==700 and pl['MI_seed']==old.stable_seed(101,3,5201) and pl['model_seed']==old.stable_seed(101,3,9101),'Pilot seeds/config differ')
 views={'fusion':(X,names),'esm':(X[:,841:],names[841:]),'rich':(X[:,:841],names[:841])};length=m.canonical_sequence.str.len().to_numpy(float).reshape(-1,1)
 jobs=list(split_jobs(folds,inn));require(len(jobs)==20,'Job count mismatch')
 # Verify all three branches have 700 nonconstant features before any fit.
 for f,k,tr,va in jobs:
  for key,(mat,_) in views.items():
   keep=int(np.count_nonzero(np.ptp(np.nan_to_num(mat[tr],nan=0.),axis=0)>0))
   require(keep>=700,f'K700 infeasible {key} fold={f}/{k}: {keep}')
 print('GATE04_PREFLIGHT_PASS: 20 partitions; all K700 feasible',flush=True)
 out=root/'results'/'BioB3P_Gate04_grouped_v1';out.mkdir(exist_ok=True)
 lock=dict(status='LOCKED_FIXED_GROUPED_EVALUATION',script_sha256=sha(Path(__file__)),pilot_script_sha256=sha(Path(base.__file__)),pilot_lock_sha256=PILOT_LOCK,pilot_prediction_sha256=PILOT_PRED,pilot_report_sha256=sha(pilot/'report.json'),inputs=base.FILES,splits=sh,checkpoint=base.CK,environment=env,seed=101,branches=list(BRANCHES),K=700,threshold='original target_threshold; pi=0.50; pooled inner OOF only',query='intact validation matrix; ascending manifest row order; no chunks',training='all training rows; ascending manifest row order',model='archived 8.4.0 constructor; 8 estimators; not historical 7.1.1 replication',logistic='L2 C=1 lbfgs max_iter=3000; no class weights; scaled length only for length branch',seed_rule='outer: stable_seed(101,f,5201/9101); inner: stable_seed(101,f,k,5201/9101)',protected_data_read=False)
 lp=out/'lock.json'
 if lp.exists():require(json.loads(lp.read_text())==lock,'Existing Gate04 lock mismatch; preserve old run')
 else:
  require(not any(out.iterdir()),'Unexpected pre-existing output files');atomic_json(lp,lock)
 lockhash=sha(lp); print('OUTPUT:',out,flush=True)
 def read_job(branch,f,k,tr,va):
  stem=out/f'{branch}_outer{f}_inner{k}';npz=stem.with_suffix('.npz');js=stem.with_suffix('.json')
  if not js.exists():return None
  r=json.loads(js.read_text());require(r['lock_sha256']==lockhash and r['npz_sha256']==sha(npz),'Job hash mismatch '+str(stem))
  with np.load(npz,allow_pickle=False) as z:
   require(np.array_equal(z['train_index'],tr) and np.array_equal(z['validation_index'],va),'Job split mismatch');p=z['probabilities'].copy();selected=z['selected_indices'].copy()
  prob_check(p,len(va)); require(selected.shape==((1,) if branch=='length_logistic' else (700,)),'Selection size mismatch');return p,selected
 def save_job(branch,f,k,tr,va,p,sel,meta):
  prob_check(p,len(va));stem=out/f'{branch}_outer{f}_inner{k}';npz=stem.with_suffix('.npz');js=stem.with_suffix('.json');require(not js.exists(),'Refusing overwrite completed job')
  atomic_npz(npz,train_index=tr,validation_index=va,probabilities=p,selected_indices=sel)
  atomic_json(js,dict(meta,lock_sha256=lockhash,npz_sha256=sha(npz),branch=branch,outer=f,inner=k))
 # Reuse exact pilot scores, no new prediction. Verify row indices and selections.
 tr=np.flatnonzero(folds!=3);va=np.flatnonzero(folds==3)
 with np.load(pilot/'outer_pilot.npz',allow_pickle=False) as z:
  require(np.array_equal(z['train_index'],tr) and np.array_equal(z['validation_index'],va),'Pilot row mismatch');pp=z['probabilities'].copy();ps=z['selected_indices'].copy()
 require(ps.shape==(700,) and len(np.unique(ps))==700 and np.all((ps>=0)&(ps<2121)),'Pilot feature selection mismatch')
 cached=read_job('fusion_tabpfn',3,0,tr,va)
 if cached is None:save_job('fusion_tabpfn',3,0,tr,va,pp,ps,{'reused_pilot':True,'config':pr['config'],'effective_n_estimators':8,'preprocess_seconds':pr['preprocess_seconds'],'fit_seconds':pr['fit_seconds'],'predict_seconds':pr['predict_seconds']})
 else:require(np.array_equal(cached[0],pp) and np.array_equal(cached[1],ps),'Reused pilot drift')
 print('PILOT_REUSE_PASS',flush=True)
 for f,k,tr,va in jobs:
  mi=old.stable_seed(101,f,5201) if k==0 else old.stable_seed(101,f,k,5201)
  ms=old.stable_seed(101,f,9101) if k==0 else old.stable_seed(101,f,k,9101)
  for key,(mat,nms) in views.items():
   branch=key+'_tabpfn'; existing=read_job(branch,f,k,tr,va)
   need_lr=key=='fusion' and read_job('fusion_logistic',f,k,tr,va) is None
   if existing is not None and not need_lr:continue
   t=time.monotonic();view=old.fit_ranked_view(mat[tr],y[tr],mat[va],nms,700,mi);prep=time.monotonic()-t;sel=view['top_original'];require(view['train'].shape==(len(tr),700),'Preprocess dimension')
   if existing is not None:require(np.array_equal(existing[1],sel),'Resumed MI selection drift')
   if need_lr:
    lr=LogisticRegression(C=1.,solver='lbfgs',max_iter=3000,random_state=ms);t=time.monotonic();lr.fit(view['train'],y[tr]);require(lr.n_iter_.max()<3000,'Fusion logistic nonconvergence');p=lr.predict_proba(view['val'])[:,1];save_job('fusion_logistic',f,k,tr,va,p,sel,{'fit_predict_seconds':time.monotonic()-t,'MI_seed':mi,'model_seed':ms})
   if existing is None:
    bio.seed_all(ms);model,config=bio.build_tabpfn(ck,ms);require({key:v for key,v in config.items() if key!='random_state'}=={key:v for key,v in pr['config'].items() if key!='random_state'},'Constructor config drift')
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic();model.fit(view['train'],y[tr]);bio.verify_fitted_tabpfn(model);require(int(model.n_estimators_)==8 and list(model.classes_)==[0,1],'Fitted config drift');torch.cuda.synchronize();fit=time.monotonic()-t;t=time.monotonic();p=np.asarray(model.predict_proba(view['val'])[:,1],float);torch.cuda.synchronize();pred=time.monotonic()-t
    save_job(branch,f,k,tr,va,p,sel,{'reused_pilot':False,'config':config,'effective_n_estimators':8,'MI_seed':mi,'model_seed':ms,'preprocess_seconds':prep,'fit_seconds':fit,'predict_seconds':pred,'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30})
    print(f'FIT_SAVED {branch} outer={f} inner={k} seconds={prep+fit+pred:.1f}',flush=True);del model;gc.collect();torch.cuda.empty_cache()
   del view
  if read_job('length_logistic',f,k,tr,va) is None:
   sc=StandardScaler();xt=sc.fit_transform(length[tr]);xv=sc.transform(length[va]);lr=LogisticRegression(C=1.,solver='lbfgs',max_iter=3000,random_state=ms);lr.fit(xt,y[tr]);require(lr.n_iter_.max()<3000,'Length logistic nonconvergence');save_job('length_logistic',f,k,tr,va,lr.predict_proba(xv)[:,1],np.array([0]),{'model_seed':ms})
  print(f'PARTITION_COMPLETE outer={f} inner={k} (0=outer)',flush=True)
 # All jobs complete before outcome metrics. Threshold per outer training OOF only.
 rows=[];fold_metrics=[];summary=[];inner_rows=[]
 for branch in BRANCHES:
  p_all=np.full(len(y),np.nan);d_all=np.full(len(y),-1,int)
  for f in range(1,6):
   tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f);io=np.full(len(y),np.nan)
   for ff,k,it,iv in jobs:
    if ff==f and k:
     p,_=read_job(branch,f,k,it,iv);require(np.isnan(io[iv]).all(),'Duplicate inner predictions');io[iv]=p
     inner_rows.extend(dict(branch=branch,outer_fold=f,inner_fold=k,row_index=int(i),label=int(y[i]),probability=float(v)) for i,v in zip(iv,p))
   require(np.isfinite(io[tr]).all() and np.isnan(io[va]).all(),'Inner OOF coverage mismatch');threshold,detail=bio.target_threshold(y[tr],io[tr],pi=.5)
   p,_=read_job(branch,f,0,tr,va);d=(p>=threshold).astype(int);p_all[va]=p;d_all[va]=d
   fold_metrics.append(dict(branch=branch,outer_fold=f,threshold=threshold,inner_target_mcc=detail['target_mcc'],**metrics(y[va],p,d,bio)))
   rows.extend(dict(branch=branch,row_index=int(i),group=int(groups[i]),outer_fold=f,label=int(y[i]),probability=float(v),decision=int(dd),threshold=threshold) for i,v,dd in zip(va,p,d))
  require(np.isfinite(p_all).all() and np.isin(d_all,[0,1]).all(),'Outer OOF coverage mismatch');pooled=metrics(y,p_all,d_all,bio);sub=pd.DataFrame([r for r in fold_metrics if r['branch']==branch]);metric_keys=('mcc','target_mcc','auroc','auprc','target_auprc','sensitivity','specificity','balanced_accuracy','f1','brier');summary.append(dict(branch=branch,**{'pooled_'+k:v for k,v in pooled.items()},**{'fold_mean_'+k:float(sub[k].mean()) for k in metric_keys},**{'fold_sd_'+k:float(sub[k].std(ddof=1)) for k in metric_keys}))
 for filename,records in [('outer_oof.csv',rows),('inner_oof.csv',inner_rows),('fold_metrics.csv',fold_metrics),('summary.csv',summary)]:
  dest=out/filename;tmp=dest.with_suffix('.tmp');pd.DataFrame(records).to_csv(tmp,index=False);os.replace(tmp,dest)
 report=dict(status='GROUPED_FIXED_COMPARISONS_COMPLETE',protected_data_read=False,tabpfn_total_jobs=60,pilot_reused=1,tabpfn_new_job_results=59,cpu_job_results=40,outer_oof_rows=len(rows),inner_oof_rows=len(inner_rows),lock_sha256=lockhash,output_sha256={n:sha(out/n) for n in ('outer_oof.csv','inner_oof.csv','fold_metrics.csv','summary.csv')},summary=summary,limitations='One grouped split seed, fixed historically chosen configuration; conditional assessment, not independent model selection; no causal attribution of historical score differences to grouping alone; pooled raw scores combine folds; no significance claim.')
 atomic_json(out/'report.json',report);print(pd.DataFrame(summary)[['branch','pooled_mcc','pooled_target_mcc','pooled_auroc','pooled_auprc','fold_mean_mcc']].to_string(index=False));print('GROUPED_FIXED_COMPARISONS_COMPLETE',flush=True);print('OUTPUT:',out)
if __name__=='__main__':main()
