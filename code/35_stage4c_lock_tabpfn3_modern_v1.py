#!/usr/bin/env python3
"""BioB3P-Trust — Stage 4C TabPFN-3 Modern Challenger immutable lock v1.1."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata as md, json, os, platform, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT_DEFAULT=Path.home()/"BioB3P_Trust"
EXPECTED_DATASET_SIGNATURE="a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_ROWS=7121; EXPECTED_POS=341; EXPECTED_NEG=6780; EXPECTED_FUSED=2121; K=700
SCREENING_SEEDS=[101,202,303]; N_OUTER=5; N_INNER=3
EXPECTED_TABPFN="8.4.0"
# Freeze the *verified Stage-4C environment-gate snapshot*, rather than stale
# historical patch versions from Stage 4B3D.  This prevents a false lock failure
# when the safe in-place TabPFN upgrade was performed in an environment whose
# protected stack had already moved by a patch release (e.g. SciPy 1.15.3).
SOFTWARE_DIST_TO_GATE_KEY={
 "tabpfn":"tabpfn",
 "torch":"torch",
 "numpy":"numpy",
 "scipy":"scipy",
 "scikit-learn":"scikit_learn",
 "pandas":"pandas",
 "transformers":"transformers",
}
EXPECTED_PARENT={
"results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv":"2ba4ff9519f5ddc61a9a30f5ee07b8e6b1c7d0d8280783748a714bccb01af4cf",
"results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv":"35b678ebf76ba58468a1c8cde6718b61e5cdd106e16bb5324446c920a55c08a7",
"results/stage4b3d_t4_5seed_v1/TABLE_STAGE4B3D_T4_5SEED_SUMMARY.csv":"9c19b58748a4cac0c189923c284958b4143851df21bdb91897fbfdae774f8a9f",
"results/stage4b3d_t4_5seed_v1/TABLE_STAGE4B3D_T4_5SEED_FEATURE_FREQUENCY.csv":"a8aaa95ff7dfe98e160e7b4f03d8e4afe87f8fd2bdd130e7766cb8ba86c52b13",
"audits/stage4b3d_t4_5seed_v1/STAGE4B3D_INTEGRITY_REPORT.json":"fc36929420873edec39b80abc228739d20dae37e391ae7c7715947fd37d5c67e",
"locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json":"fdd9926c9de89fb0f81ecb079598d5f68ed2d580298dcd93ec54a5418d494ba7",
}
BRANCHES=[
{"id":"M0","checkpoint":"v3_default","selector":"MI700","model_input":"scaled","description":"TabPFN-3 default; exact T4 external preprocessing including StandardScaler"},
{"id":"M1","checkpoint":"v3_default","selector":"MI700","model_input":"unscaled","description":"TabPFN-3 default; no external scaling fed to model"},
{"id":"M2","checkpoint":"v3_binary","selector":"MI700","model_input":"unscaled","description":"TabPFN-3 binary-specialized checkpoint; MI700; unscaled model input"},
{"id":"M3","checkpoint":"v3_binary","selector":"STABMI700","model_input":"unscaled","description":"TabPFN-3 binary-specialized; 5x stability-MI700; unscaled model input"},
]

def sha256_file(p:Path)->str:
 h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def sha256_text(s:str)->str:return hashlib.sha256(s.encode()).hexdigest()
def canonical_hash(o)->str:return sha256_text(json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True))
def version(n):
 try:return md.version(n)
 except md.PackageNotFoundError:return "<NOT_INSTALLED>"
def dataset_signature(df):
 lines=[f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}" for r in df.itertuples(index=False)]
 return sha256_text("\n".join(lines)+"\n")
def require(p:Path,label:str):
 if not p.is_file(): raise FileNotFoundError(f"Missing {label}: {p}")

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT_DEFAULT); ap.add_argument('--lock',action='store_true'); a=ap.parse_args()
 root=a.root.expanduser().resolve(); code=root/'code'; audit=root/'audits/stage4c_tabpfn3_modern_v1'; lockdir=root/'locks/stage4c_tabpfn3_modern_v1'; result=root/'results/stage4c_tabpfn3_modern_v1'
 audit.mkdir(parents=True,exist_ok=True); lockdir.mkdir(parents=True,exist_ok=True)
 out=lockdir/'STAGE4C_TABPFN3_MODERN_EXECUTION_LOCK_v1.0.json'
 if out.exists():
  old=json.loads(out.read_text()); recorded=old.get('execution_lock_sha256'); tmp=dict(old); tmp.pop('execution_lock_sha256',None)
  if recorded!=canonical_hash(tmp): raise RuntimeError('Existing Stage 4C lock has invalid self-hash')
  print('='*112); print('STAGE 4C TABPFN-3 MODERN CHALLENGER LOCK: PASS (EXISTING IMMUTABLE LOCK)'); print('='*112); print(f'Execution lock   : {out}'); print(f'Lock SHA256      : {recorded}'); print('Protected test   : NOT LOADED / SEALED'); return 0
 envp=audit/'STAGE4C_TABPFN3_ENV_GATE.json'; require(envp,'Stage 4C environment gate')
 env=json.loads(envp.read_text())
 if env.get('status')!='PASS' or env.get('protected_test_loaded') is not False: raise RuntimeError('Environment gate not PASS/clean')
 gate_sw=env.get('software',{})
 if not isinstance(gate_sw,dict): raise RuntimeError('Environment gate software snapshot missing/invalid')
 if str(gate_sw.get('tabpfn'))!=EXPECTED_TABPFN:
  raise RuntimeError(f"Environment gate was created with tabpfn={gate_sw.get('tabpfn')}, expected {EXPECTED_TABPFN}")
 for dist,gate_key in SOFTWARE_DIST_TO_GATE_KEY.items():
  expected=str(gate_sw.get(gate_key,'<MISSING>'))
  actual=version(dist)
  if expected=='<MISSING>': raise RuntimeError(f"Environment gate missing software field: {gate_key}")
  if actual!=expected: raise RuntimeError(f"Software drift since Stage 4C environment gate: {dist}={actual}, gate={expected}")
 if sys.version.split()[0]!=str(gate_sw.get('python')):
  raise RuntimeError(f"Python drift since Stage 4C environment gate: {sys.version.split()[0]} vs {gate_sw.get('python')}")
 if str(torch.version.cuda)!=str(gate_sw.get('cuda_runtime')):
  raise RuntimeError(f"CUDA runtime drift since Stage 4C environment gate: {torch.version.cuda} vs {gate_sw.get('cuda_runtime')}")
 if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
 # parent evidence hashes
 for rel,expected in EXPECTED_PARENT.items():
  p=root/rel; require(p,rel); actual=sha256_file(p)
  if actual!=expected: raise RuntimeError(f"Parent Stage 4B3D artifact drift: {rel}\nexpected {expected}\nactual   {actual}")
 # dev assets and signature
 manifest=root/'cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv'; fused=root/'cache/stage4b3b_fusion2121_v1/FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy'; names=root/'cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json'
 for p in [manifest,fused,names]:require(p,str(p))
 df=pd.read_csv(manifest); y=df.label.to_numpy(np.int8)
 if len(df)!=EXPECTED_ROWS or int((y==1).sum())!=EXPECTED_POS or int((y==0).sum())!=EXPECTED_NEG: raise RuntimeError('Development class/row contract changed')
 if set(df.source_split.astype(str))!={"B-PRIMARY-development"}: raise RuntimeError('Non-development rows found')
 if dataset_signature(df)!=EXPECTED_DATASET_SIGNATURE: raise RuntimeError('Dataset signature mismatch')
 X=np.load(fused,mmap_mode='r')
 if X.shape!=(EXPECTED_ROWS,EXPECTED_FUSED): raise RuntimeError(f'Fusion shape changed: {X.shape}')
 # required Stage 4C code files must already be installed before lock
 code_names=['34_stage4c_tabpfn3_env_gate_v1.py','35_stage4c_lock_tabpfn3_modern_v1.py','36_stage4c_nested_tabpfn3_modern_v1.py','37_stage4c_q1_tables_figures_v1.py','38_pack_stage4c_evidence.sh']
 artifact={}
 for n in code_names:
  p=code/n; require(p,n); artifact[str(p.relative_to(root))]=sha256_file(p)
 artifact[str(envp.relative_to(root))]=sha256_file(envp)
 for p in [manifest,fused,names]: artifact[str(p.relative_to(root))]=sha256_file(p)
 for rel,expected in EXPECTED_PARENT.items(): artifact[rel]=expected
 # checkpoint hashes come from passed env gate
 checkpoints={}
 for key in ['v3_default','v3_binary']:
  spec=env['checkpoints'][key]; p=Path(spec['path']); require(p,key)
  actual=sha256_file(p)
  if actual!=spec['sha256']: raise RuntimeError(f'Checkpoint changed after env gate: {key}')
  artifact[f"external_checkpoint::{key}"]=actual
  checkpoints[key]={k:spec[k] for k in ['filename','path','sha256','max_features','max_samples','feature_subsampling_method']}
 # no performance result may exist before lock
 prior=[]
 if result.exists():
  prior=[str(p.relative_to(root)) for p in result.rglob('*') if p.is_file() and ('checkpoint' in str(p) or p.suffix in {'.csv','.json','.npz'})]
  prior=[p for p in prior if 'README' not in p]
 if prior: raise RuntimeError('Stage 4C performance/result artifacts already exist before lock:\n'+'\n'.join(prior[:30]))
 parent_summary=pd.read_csv(root/'results/stage4b3d_t4_5seed_v1/TABLE_STAGE4B3D_T4_5SEED_SUMMARY.csv').iloc[0].to_dict()
 lock={
  'stage':'4C','version':'1.1','status':'LOCKED_BEFORE_TABPFN3_RESULTS','created_local':datetime.now().astimezone().isoformat(timespec='seconds'),
  'dataset':{'track':'B-PRIMARY','role':'development only','rows':EXPECTED_ROWS,'positive':EXPECTED_POS,'negative':EXPECTED_NEG,'dataset_signature_sha256':EXPECTED_DATASET_SIGNATURE,'protected_test_status':'SEALED_AND_FORBIDDEN'},
  'parent_anchor':{'model':'T4 Fusion2121 -> MI700 -> FULL -> TabPFN-2.6','five_seed_summary':parent_summary,'user_reported_peak_vram_gb':6.5},
  'cv':{'screening_seeds':SCREENING_SEEDS,'outer_folds':N_OUTER,'inner_folds':N_INNER,'outer_split':'StratifiedKFold(shuffle=True, random_state=seed)','inner_split':'StratifiedKFold(shuffle=True, random_state=seed + outer_fold*10000 + 17)','threshold_grid':'0.05..0.95 inclusive step 0.005; maximize inner-OOF MCC; tie closest to 0.5 then lower'},
  'branches':BRANCHES,
  'feature_selection':{
   'MI700':'NaN->0 constant; train-only variance filter; train-only StandardScaler used for MI ranking; mutual_info_classif; exact top700; source-index tie break.',
   'STABMI700':'Five deterministic 80% stratified subsamples of the current training partition; per-repeat NaN->0, variance filter, StandardScaler, mutual_info_classif; rank by top700 selection frequency then median MI percentile then mean MI percentile then mean raw MI then source index; exact top700. No validation/test labels used.',
   'stability_repeats':5,'stability_fraction':0.80,'k':K,
  },
  'tabpfn3':{'package_version':'8.4.0','base_n_estimators':8,'auto_scale_n_estimators':True,'device':'cuda','fit_mode':'low_memory','memory_saving_mode':True,'inference_precision':'auto','balance_probabilities':False,'average_before_softmax':False,'show_progress_bar':False,'n_preprocessing_jobs':1,'checkpoint':checkpoints,'validation_prediction_batching':'FORBIDDEN'},
  'selection_rule':{'primary':'highest mean outer-fold MCC across 15 screening evaluations','tie_breaks':['higher mean AUPRC','higher mean AUROC','lower MCC SD','branch id lexical'],'note':'No protected-test result participates.'},
  'q1_reporting':{'primary_metrics':['MCC','AUPRC','AUROC'],'secondary_metrics':['balanced_accuracy','sensitivity','specificity','precision','NPV','F1','accuracy'],'probability_metrics':['Brier'],'development_uncertainty':'mean, SD, descriptive t-based 95% CI; paired fold deltas vs T4 reported descriptively without independence-based p-value claims','figures':'PDF vector + PNG 600 dpi, bold readable labels/numbers'},
  'closed':['protected test','new K search','new Stage4C branch creation after lock','test-driven threshold/calibration','reopening TabPFN-2.6 tuning'],
  'software':{**{dist:version(dist) for dist in SOFTWARE_DIST_TO_GATE_KEY},'python':sys.version.split()[0],'platform':platform.platform(),'cuda_runtime':str(torch.version.cuda),'environment_gate_snapshot':gate_sw},
  'gpu':{'name':torch.cuda.get_device_name(0),'total_vram_bytes':int(torch.cuda.get_device_properties(0).total_memory),'oom_policy':'Fail loudly; never alter scientific settings automatically; completed atomic checkpoints remain reusable.'},
  'artifact_sha256':artifact,
  'protected_test_loaded':False,
 }
 tmp=dict(lock); lock['execution_lock_sha256']=canonical_hash(tmp)
 if not a.lock: raise RuntimeError('Lock file absent. Re-run with --lock to create it before performance evaluation.')
 t=out.with_suffix(out.suffix+'.tmp'); t.write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n'); os.replace(t,out)
 print('='*112); print('STAGE 4C TABPFN-3 MODERN CHALLENGER LOCK: PASS'); print('='*112)
 print(f'Root             : {root}'); print(f'Branches         : {[b["id"] for b in BRANCHES]}'); print(f'Seeds            : {SCREENING_SEEDS}'); print(f'Outer folds      : {N_OUTER}'); print(f'K                : {K}')
 print(f'TabPFN           : {version("tabpfn")} | v3 default + binary specialized checkpoints')
 print(f'Execution lock   : {out}'); print(f'Lock SHA256      : {lock["execution_lock_sha256"]}'); print('Protected test   : NOT LOADED / SEALED'); print('NEXT: mandatory Stage 4C preflight + one-fold pilot before full screen.')
 return 0
if __name__=='__main__': raise SystemExit(main())
