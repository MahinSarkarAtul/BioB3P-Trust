#!/usr/bin/env python3
"""One development-only grouped Fusion-MI700 TabPFN fit; no protected input.
Uses original archived preprocessing and 8.4.0 model constructor. Pilot scores
are saved for subsequent nested evaluation; no threshold or metrics selected.
"""
import argparse, hashlib, importlib.util, json, os, sys, time, tempfile
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

FILES={
 'cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv':'8193da1c795e95bec80df34dc71a2b1da1db468b2f8291fbac394740964e5d19',
 'cache/stage4b3b_fusion2121_v1/FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy':'1ad142a3e3daa33136ac68324349fbe3a9f5a9d8411928efa3a32444d062f844',
 'cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json':'d8e3e6d9e90418fb2efa5132fdba5d981a77f4df238816bde5cbb0c9816d75ae',
 'code/29_stage4b3c_nested_tabpfn26_v1.py':'81127e6d0d70c9612b1e5e131087aa39c88544069d1ea4ca0cad63e7e445d6ff',
 'code/attempt5_biofusion_common_v1_2.py':'0b86bcd43662351cfa940f47ca1ffce6107239772d0b560e014ef49ef144d566',
 'code/attempt5_deployment_challenge_common_v1.py':'9ef1f7e2c87b006d98265977292d0651c311790e96b57a24cf719200799af363',
 'code/attempt5_final_protected_common_v1.py':'58191cc22afb1b40479e87b98a10b2acbbe4b9eba1763b8c2caf281b51000757',
 'code/136_attempt5_predict_protected_85x85_once_v1.py':'0d98787100117bfd41529a62b02be376b18eba050b4ee2dc9ab0434d54189dd5',
}
CK='0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a'
DATASET='a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def require(ok,msg):
 if not ok: raise RuntimeError(msg)
def load_module(p,name):
 spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def read_feature_names(path, expected):
 obj=json.loads(path.read_text())
 # The original stage4b3c loader accepts a list or a feature_names object.
 names=obj.get('feature_names') if isinstance(obj,dict) else obj
 require(isinstance(names,list),f'Invalid feature-name schema: {type(obj).__name__}')
 require(len(names)==expected,f'Feature-name dimension drift: {len(names)} != {expected}')
 require(all(isinstance(v,str) and v for v in names),'Invalid feature-name entries')
 require(len(set(names))==expected,'Duplicate feature names')
 return names

def read_splits(gate, manifest):
 n=len(manifest); y=manifest.label.to_numpy(dtype=int)
 g=pd.read_csv(gate/'groups.csv').sort_values('row_index'); o=pd.read_csv(gate/'outer_folds.csv').sort_values('row_index'); inn=pd.read_csv(gate/'inner_folds.csv')
 require(np.array_equal(g.row_index,np.arange(n)) and np.array_equal(o.row_index,np.arange(n)), 'Missing or duplicate split rows')
 require(np.array_equal(g.label,y) and np.array_equal(g.sequence_sha256.astype(str),manifest.sequence_sha256.astype(str)), 'Group/manifest row drift')
 groups=g.group.to_numpy(); folds=o.outer_fold.to_numpy()
 require(set(folds)==set(range(1,6)), 'Invalid outer folds')
 def check(tr,va):
  require(not(set(groups[tr])&set(groups[va])), 'Group overlap')
  require(set(y[tr])=={0,1} and set(y[va])=={0,1}, 'Missing class')
 for f in range(1,6):
  tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f); check(tr,va)
  sub=inn.loc[inn.outer_fold==f].sort_values('row_index')
  require(np.array_equal(sub.row_index,tr) and set(sub.inner_fold)=={1,2,3}, 'Invalid inner coverage')
  for k in range(1,4): check(sub.loc[sub.inner_fold!=k,'row_index'].to_numpy(dtype=int),sub.loc[sub.inner_fold==k,'row_index'].to_numpy(dtype=int))
 require(len(inn)==4*n, 'Unexpected inner assignments')
 return folds

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gate02',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();gate=a.gate02.resolve()
 require(gate.parent==root/'results','Gate02 must be under project results')
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';sys.dont_write_bytecode=True
 for rel,expected in FILES.items(): require(sha(root/rel)==expected,'Historical hash mismatch: '+rel)
 print('HISTORICAL_SOURCE_AND_FEATURE_HASHES_PASS',flush=True)
 report=json.loads((gate/'report.json').read_text()); require(report['status']=='GROUP_SPLIT_FEASIBLE' and report['manifest_sha256']==FILES[next(iter(FILES))] and report['seed']==101,'Gate02 report mismatch')
 paths=list(FILES);manifest=pd.read_csv(root/paths[0]);require(len(manifest)==7121 and int(manifest.label.sum())==341,'Cohort drift')
 require(np.array_equal(manifest.row_index,np.arange(7121)),'Manifest row index drift')
 seqhash=manifest.canonical_sequence.map(lambda s:hashlib.sha256(str(s).encode()).hexdigest());require(np.array_equal(seqhash,manifest.sequence_sha256),'Sequence hash drift')
 folds=read_splits(gate,manifest);y=manifest.label.to_numpy(dtype=int)
 # Fixed largest outer training partition, independent of predictive scores.
 f=3;tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f);require(len(tr)==5914 and len(va)==1207,'Unexpected fold 3 size')
 X=np.load(root/paths[1],mmap_mode='r',allow_pickle=False)
 require(X.shape==(7121,2121),f'Feature matrix shape drift: {X.shape}')
 names=read_feature_names(root/paths[2],2121)
 print(f'FEATURE_SCHEMA_PASS matrix={X.shape} names={len(names)}',flush=True)
 old=load_module(root/paths[3],'gate03_original_stage4b3c');bio=load_module(root/paths[4],'gate03_original_biofusion');require(old.dataset_signature(manifest)==DATASET,'Dataset signature drift')
 import torch
 env=bio.check_env();require(torch.cuda.is_available(),'CUDA unavailable')
 ck=Path.home()/'.cache/tabpfn/tabpfn-v2.6-classifier-v2.6_default.ckpt';require(sha(ck)==CK,'Checkpoint mismatch')
 out=Path(tempfile.mkdtemp(prefix='BioB3P_Gate03_pilot_',dir=root/'results'))
 lock={'status':'PILOT_LOCKED_BEFORE_FIT','seed':101,'outer_fold':f,'train_n':len(tr),'query_n':len(va),'representation':'Fusion2121','K':700,'MI_seed':old.stable_seed(101,f,5201),'model_seed':old.stable_seed(101,f,9101),'query_policy':'intact outer validation matrix, original manifest row order; no query chunking','model_constructor':'archived 8.4.0 biofusion builder, not 7.1.1 reproduction','checkpoint_sha256':CK,'environment':env,'input_hashes':FILES,'split_hashes':{n:sha(gate/n) for n in ('groups.csv','outer_folds.csv','inner_folds.csv','report.json')},'script_sha256':sha(Path(__file__)),'created':datetime.now().astimezone().isoformat(),'protected_data_read':False}
 (out/'lock.json').write_text(json.dumps(lock,indent=2)+'\n');print('OUTPUT:',out,flush=True)
 t=time.monotonic();view=old.fit_ranked_view(X[tr],y[tr],X[va],names,700,lock['MI_seed']);prep_sec=time.monotonic()-t
 print('MI700_PASS seconds=',round(prep_sec,2),flush=True)
 bio.seed_all(lock['model_seed']);m,config=bio.build_tabpfn(ck,lock['model_seed']);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic();m.fit(view['train'],y[tr]);bio.verify_fitted_tabpfn(m);torch.cuda.synchronize();fit_sec=time.monotonic()-t
 require(list(m.classes_)==[0,1],'Class order drift')
 t=time.monotonic();p=np.asarray(m.predict_proba(view['val'])[:,1],dtype=float);torch.cuda.synchronize();predict_sec=time.monotonic()-t
 require(p.shape==(len(va),) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)),'Invalid probabilities')
 np.savez_compressed(out/'outer_pilot.npz',train_index=tr,validation_index=va,probabilities=p,selected_indices=view['top_original'])
 # Fixed, label-independent two-row query context diagnostic. No outcome metrics.
 q=view['val'][[0, len(va)-1]]
 b=np.asarray(m.predict_proba(q)[:,1],float);rev=np.asarray(m.predict_proba(q[::-1].copy())[:,1],float)[::-1];single=np.array([m.predict_proba(q[i:i+1])[0,1] for i in range(2)],float)
 require(np.isfinite(np.r_[b,rev,single]).all(),'Invalid query diagnostic')
 result={'status':'GROUPED_OUTER_PILOT_PASS','protected_data_read':False,'outer_fit_count':1,'threshold_selected':False,'performance_metrics_computed':False,'config':config,'effective_n_estimators':getattr(m,'n_estimators_',None),'preprocess_seconds':prep_sec,'fit_seconds':fit_sec,'predict_seconds':predict_sec,'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30,'query_context_diagnostic':{'rows':va[[0,-1]].tolist(),'max_abs_two_vs_full':float(np.max(np.abs(b-p[[0,-1]]))),'max_abs_reordered_two':float(np.max(np.abs(b-rev))),'max_abs_single_vs_two':float(np.max(np.abs(single-b)))},'prediction_npz_sha256':sha(out/'outer_pilot.npz'),'lock_sha256':sha(out/'lock.json')}
 (out/'report.json').write_text(json.dumps(result,indent=2,default=str)+'\n');print(json.dumps(result,indent=2,default=str));print('OUTPUT:',out)
if __name__=='__main__':main()
