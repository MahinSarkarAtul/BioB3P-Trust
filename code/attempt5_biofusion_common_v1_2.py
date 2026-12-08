#!/usr/bin/env python3
from __future__ import annotations
import hashlib, importlib.metadata as metadata, inspect, json, math, os, random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np, pandas as pd
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

STAGE="attempt5_biofusion700_matched_v1_2"; VERSION="1.2.0"; TARGET_PRIOR=.50
SEEDS=[101,202,303,404,505]; N_OUTER=5; N_INNER=3
EXPECTED_ROWS=7121; EXPECTED_POS=341; EXPECTED_NEG=6780; EXPECTED_FUSION_DIM=2121
EXPECTED_DATASET_SIGNATURE="a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_V26_SHA="0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a"
BIOCORE_NAMES=["length","molecular_weight","net_charge_pH7_4","charge_density_pH7_4","isoelectric_point","gravy","aromatic_fraction","hydrophobic_fraction","polar_fraction","positive_residue_fraction","negative_residue_fraction","proline_fraction","glycine_fraction"]
KNOWN_HASHES={
"cache/stage4b1_richrep_v1_1/RICHREP_841_RAW_FLOAT64.npy":"1dcffd18ff96bd21f5c3ad86ca998c6d63e489490b1ada7f116f5a787b1090e9",
"cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json":"ffa445ccd734478021547d4af1a1e8797ea70862bd7b5f4063334fb844805a50",
"results/phase1/b_primary_train_features.csv":"1be9d8bfc9250daa4e399996e0d4762830cfe9d14ba7c76e2d8d977c4b8800b8",
"code/05_stage0_1_physchem_baselines.py":"1c3ad1aeef1ccca27480a177273b6fae9b96279cb24c20620683c9cf15484f8e",
"audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json":"f386d51c43950e022a44ebea04a211a9a1e1b6053564c6f4b0df4d9c046c63c2",
"locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json":"8b78022007a3978ab416c6d2c88a7805ae92539aabda520f46ec1ac8bf2f39c4"}
EXPECTED_ENV={"numpy":"1.26.4","pandas":"2.3.3","scipy":"1.15.2","scikit-learn":"1.7.2","tabpfn":"8.4.0"}

class StageError(RuntimeError): pass
def sha256_file(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
 return h.hexdigest()
def sha256_text(s:str)->str:return hashlib.sha256(s.encode()).hexdigest()
def canonical_hash(o:Any)->str:return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False,default=str).encode()).hexdigest()
def stable_seed(*parts:int)->int:
 v=int(hashlib.sha256("|".join(map(str,map(int,parts))).encode()).hexdigest()[:8],16);return v%2_000_000_000+1
def index_hash(x)->str:return sha256_text("\n".join(map(str,np.asarray(x,int).tolist()))+"\n")
def dataset_signature(df):
 return sha256_text("\n".join(f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}" for r in df.itertuples(index=False))+"\n")
def require(p:Path,label="file"):
 if not p.is_file():raise FileNotFoundError(f"Missing {label}: {p}")
 return p
def atomic_json(p:Path,o):
 p.parent.mkdir(parents=True,exist_ok=True);raw=json.dumps(o,indent=2,sort_keys=True,allow_nan=False,default=str)+"\n"
 if p.exists():
  if p.read_text()==raw:return
  raise StageError(f"Refusing to overwrite non-identical evidence: {p}")
 t=p.with_name(p.name+f".tmp.{os.getpid()}");t.write_text(raw);os.replace(t,p)
def atomic_csv(p:Path,df):
 p.parent.mkdir(parents=True,exist_ok=True);raw=df.to_csv(index=False,float_format="%.17g",lineterminator="\n")
 if p.exists():
  if p.read_text()==raw:return
  raise StageError(f"Refusing to overwrite non-identical evidence: {p}")
 t=p.with_name(p.name+f".tmp.{os.getpid()}");t.write_text(raw);os.replace(t,p)
def check_env():
 import platform,torch
 errs=[];vers={}
 if ".".join(platform.python_version().split(".")[:2])!="3.10":errs.append("Python must be 3.10.x")
 for p,e in EXPECTED_ENV.items():
  try:v=metadata.version(p)
  except:v="MISSING"
  vers[p]=v
  if v!=e:errs.append(f"{p} expected {e}, found {v}")
 if not metadata.version("torch").startswith("2.7.0"):errs.append(f"torch expected 2.7.0*, found {metadata.version('torch')}")
 if not torch.cuda.is_available():errs.append("CUDA unavailable")
 if errs:raise StageError("Frozen environment gate failed:\n- "+"\n- ".join(errs))
 return {"python":platform.python_version(),"versions":vers,"torch":str(torch.__version__),"cuda":str(torch.version.cuda),"gpu":torch.cuda.get_device_name(0)}

def _names_json(p,n):
 try:o=json.loads(p.read_text())
 except:return None
 if isinstance(o,dict):
  for k in ("feature_names","names","columns"):
   if isinstance(o.get(k),list):o=o[k];break
 return [str(x) for x in o] if isinstance(o,list) and len(o)==n and len(set(map(str,o)))==n else None

def resolve_fusion(root:Path,rich_names):
 d=root/"cache/stage4b3b_fusion2121_v1"
 if not d.is_dir():raise FileNotFoundError(d)
 cand=[]
 for p in d.glob("*.npy"):
  try:
   if np.load(p,mmap_mode="r",allow_pickle=False).shape==(7121,2121):cand.append(p)
  except:pass
 if len(cand)!=1:raise StageError(f"Expected one (7121,2121) Fusion NPY, found {[p.name for p in cand]}")
 js=[(p,_names_json(p,2121)) for p in d.glob("*.json")];js=[x for x in js if x[1] is not None]
 if len(js)==1:names,src=js[0][1],f"authoritative:{js[0][0].name}"
 elif not js:names,src=list(rich_names)+[f"ESM2_650M_SUM_{i:04d}" for i in range(1280)],"constructed-reporting-names"
 elif len({canonical_hash(x[1]) for x in js})==1:names,src=js[0][1],"multiple-identical-jsons"
 else:raise StageError("Conflicting Fusion name JSON files")
 return cand[0],names,src

def find_v26_checkpoint():
 roots=[Path.home()/".cache/tabpfn",Path.home()/".cache/torch",Path.home()/".cache/huggingface/hub",Path.home()/"BioB3P_Trust"]
 seen=set()
 for r in roots:
  if not r.exists():continue
  for p in r.rglob("*"):
   if not p.is_file() or p in seen:continue
   seen.add(p);n=p.name.lower()
   if not any(x in n for x in ("tabpfn","classifier","v2.6","v2_6","model")):continue
   try:
    if p.stat().st_size>=1_000_000 and sha256_file(p)==EXPECTED_V26_SHA:return p
   except:pass
 raise StageError(f"Could not locate frozen TabPFN-2.6 checkpoint SHA {EXPECTED_V26_SHA}; do not substitute/download silently.")

@dataclass
class DataBundle:
 manifest:pd.DataFrame;y:np.ndarray;X_bio:np.ndarray;X_fusion:np.ndarray;fusion_names:list[str];fusion_path:Path;fusion_names_source:str;t4_oof:pd.DataFrame;phase1_paired:pd.DataFrame;input_hashes:dict

def load_data(root:Path,verify=True):
 paths={"manifest":root/"cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv","richrep":root/"cache/stage4b1_richrep_v1_1/RICHREP_841_RAW_FLOAT64.npy","rich_names":root/"cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json","biocore_csv":root/"results/phase1/b_primary_train_features.csv","biocore_code":root/"code/05_stage0_1_physchem_baselines.py","target_prior_audit":root/"audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json","target_prior_lock":root/"locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json","target_prior_paired":root/"results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv","t4_oof":root/"results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv"}
 for k,p in paths.items():require(p,k)
 if verify:
  for rel,h in KNOWN_HASHES.items():
   if sha256_file(require(root/rel,rel))!=h:raise StageError(f"Authoritative input hash mismatch: {rel}")
 phase=json.loads(paths["target_prior_audit"].read_text())
 if phase.get("status")!="PASS" or phase.get("decision")!="PROMOTE_D1_TARGET_PRIOR_POLICY" or phase.get("protected_test_loaded") is not False:raise StageError("Phase1 D1 provenance invalid")
 if int(phase.get("fold_level_descriptive",{}).get("D1_target_mcc_wins",-1))!=25:raise StageError("Phase1 D1 25/25 evidence missing")
 m=pd.read_csv(paths["manifest"]);req={"row_index","row_id","label","canonical_sequence","sequence_sha256","source_split"}
 if req-set(m.columns) or len(m)!=7121 or dataset_signature(m)!=EXPECTED_DATASET_SIGNATURE:raise StageError("Manifest integrity failure")
 y=m.label.to_numpy(np.int8)
 if int(y.sum())!=341 or int((y==0).sum())!=6780 or m.canonical_sequence.duplicated().any():raise StageError("Development universe changed")
 rich=np.load(paths["richrep"],mmap_mode="r",allow_pickle=False)
 if rich.shape!=(7121,841) or int(np.isnan(rich).sum())!=72 or int(np.isinf(rich).sum())!=0:raise StageError("RichRep integrity failure")
 o=json.loads(paths["rich_names"].read_text());rn=o.get("feature_names",o if isinstance(o,list) else None)
 if not isinstance(rn,list) or len(rn)!=841 or len(set(map(str,rn)))!=841:raise StageError("Rich names invalid")
 fp,fn,src=resolve_fusion(root,[str(x) for x in rn]);fusion=np.load(fp,mmap_mode="r",allow_pickle=False)
 if int(np.isnan(fusion).sum())!=72 or int(np.isinf(fusion).sum())!=0:raise StageError("Fusion nonfinite profile changed")
 bio=pd.read_csv(paths["biocore_csv"]);rb={"sha256","sequence","label",*BIOCORE_NAMES}
 if rb-set(bio.columns) or len(bio)!=7121:raise StageError("BioCore schema failure")
 if not np.array_equal(bio.label.to_numpy(np.int8),y) or not np.array_equal(bio.sha256.astype(str),m.sequence_sha256.astype(str)) or not np.array_equal(bio.sequence.astype(str),m.canonical_sequence.astype(str)):raise StageError("BioCore alignment failure")
 xb=bio[BIOCORE_NAMES].to_numpy(float)
 if not np.isfinite(xb).all():raise StageError("BioCore nonfinite")
 t4=pd.read_csv(paths["t4_oof"]);reqt={"seed","outer_fold","row_index","row_id","label","probability","threshold","branch"}
 if reqt-set(t4.columns) or len(t4)!=35605 or t4.duplicated(["seed","row_index"]).any() or set(t4.branch.astype(str))!={"T4"}:raise StageError("T4 OOF failure")
 pair=pd.read_csv(paths["target_prior_paired"])
 if len(pair)!=25 or "D1_threshold" not in pair.columns:raise StageError("Phase1 paired failure")
 ih={k:sha256_file(p) for k,p in paths.items()};ih["fusion_matrix"]=sha256_file(fp)
 return DataBundle(m,y,xb,fusion,fn,fp,src,t4,pair,ih)

def resolve_t4_state(root,seed,fold):
 stage="stage4b3c_tabpfn26_v1" if seed in (101,202,303) else "stage4b3d_t4_5seed_v1"
 return require(root/f"results/{stage}/checkpoints/seed_{seed:04d}/fold_{fold:02d}/T4_STATE.npz","T4 state")

def target_mcc(sens,spec,pi=.5):
 tp=pi*sens;fn=pi*(1-sens);tn=(1-pi)*spec;fp=(1-pi)*(1-spec);d=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
 return (tp*tn-fp*fn)/d if d else 0.
def target_threshold(y,p,pi=.5):
 # Exact score-boundary search copied from the already-promoted Phase-1
 # policy and the original locked BioView Phase-2 runner. Do NOT replace
 # these score thresholds with midpoints: although the inner classification
 # partition can be identical, the numeric threshold is later applied to
 # held-out outer probabilities and therefore is scientifically material.
 y=np.asarray(y,np.int8);p=np.asarray(p,float)
 if y.shape!=p.shape or y.ndim!=1:raise StageError("Threshold arrays must be same-shape 1D")
 if not np.isfinite(p).all() or np.any((p<0.)|(p>1.)):raise StageError("Invalid probabilities")
 if set(np.unique(y))!={0,1}:raise StageError("Threshold selection requires both classes")
 order=np.argsort(-p,kind="mergesort");ps=p[order];ys=y[order]
 cum_tp=np.cumsum(ys==1,dtype=np.int64);cum_fp=np.cumsum(ys==0,dtype=np.int64)
 total_pos=int((y==1).sum());total_neg=int((y==0).sum())
 group_end=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
 thresholds=ps[group_end].astype(float)
 tp=cum_tp[group_end].astype(float);fp=cum_fp[group_end].astype(float)
 fn=float(total_pos)-tp;tn=float(total_neg)-fp
 sens=tp/float(total_pos);spec=tn/float(total_neg)
 thresholds=np.r_[np.nextafter(float(ps[0]),math.inf),thresholds]
 sens=np.r_[0.,sens];spec=np.r_[1.,spec]
 ttp=pi*sens;tfn=pi*(1.-sens);ttn=(1.-pi)*spec;tfp=(1.-pi)*(1.-spec)
 num=ttp*ttn-tfp*tfn
 den=np.sqrt((ttp+tfp)*(ttp+tfn)*(ttn+tfp)*(ttn+tfn))
 tmcc=np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den>0)
 best_i=None;best_key=None
 for i,t in enumerate(thresholds):
  key=(float(tmcc[i]),-abs(float(t)-.5),-float(t))
  if best_key is None or key>best_key:best_key=key;best_i=i
 if best_i is None:raise StageError("Target-prior threshold selection failed")
 return float(thresholds[best_i]),{"candidate_count":int(len(thresholds)),"target_mcc":float(tmcc[best_i]),"sensitivity":float(sens[best_i]),"specificity":float(spec[best_i]),"boundary_rule":"exact observed score boundaries; >max all-negative sentinel","tie_break":"higher target-MCC, then closer to 0.5, then lower threshold"}

def target_ap(y,p,pi=.5):
 # Exact prevalence-reconstructed average precision convention copied from
 # the original locked BioView runner / promoted Phase-1 policy.
 y=np.asarray(y,np.int8);p=np.asarray(p,float)
 if y.shape!=p.shape or y.ndim!=1 or set(np.unique(y))!={0,1}:raise StageError("Target AP requires same-shape binary labels and probabilities")
 if not (0.<float(pi)<1.) or not np.isfinite(p).all():raise StageError("Invalid target prior or probability vector")
 order=np.argsort(-p,kind="mergesort");ps=p[order];ys=y[order]
 group_end=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
 tp=np.cumsum(ys==1,dtype=np.int64)[group_end].astype(float)
 fp=np.cumsum(ys==0,dtype=np.int64)[group_end].astype(float)
 total_pos=float(np.sum(y==1));total_neg=float(np.sum(y==0))
 tpr=tp/total_pos;fpr=fp/total_neg
 denom=float(pi)*tpr+(1.-float(pi))*fpr
 precision_t=np.divide(float(pi)*tpr,denom,out=np.ones_like(tpr,dtype=float),where=denom>0)
 recall_prev=np.r_[0.,tpr[:-1]]
 ap=float(np.sum((tpr-recall_prev)*precision_t))
 return min(1.,max(0.,ap))

def metrics(y,p,t):
 pred=(p>=t).astype(np.int8);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel();se=tp/(tp+fn);sp=tn/(tn+fp);pb=float(np.mean((p[y==1]-1)**2));nb=float(np.mean(p[y==0]**2))
 return {"threshold":float(t),"mcc":float(matthews_corrcoef(y,pred)),"target_mcc":float(target_mcc(se,sp)),"auroc":float(roc_auc_score(y,p)),"auprc":float(average_precision_score(y,p)),"target_auprc":target_ap(y,p),"sensitivity":float(se),"specificity":float(sp),"balanced_accuracy":float((se+sp)/2),"precision":float(tp/(tp+fp)) if tp+fp else 0.,"brier":float(brier_score_loss(y,p)),"brier_positive":pb,"brier_negative":nb,"brier_balanced":float((pb+nb)/2),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

@dataclass
class View:
 train:np.ndarray;val:np.ndarray;selected:np.ndarray;names:list[str];kept:int
def fusion_view(xtr,y,xv,names,seed,k):
 imp=SimpleImputer(strategy="constant",fill_value=0.,keep_empty_features=True);a=imp.fit_transform(xtr);b=imp.transform(xv)
 var=VarianceThreshold(0.);a=var.fit_transform(a);b=var.transform(b);kept=np.flatnonzero(var.get_support())
 sc=StandardScaler();a=sc.fit_transform(a);b=sc.transform(b);mi=mutual_info_classif(a,y,random_state=seed)
 order=np.lexsort((kept,-mi));top=order[:k];orig=kept[top]
 return View(a[:,top].astype(np.float32),b[:,top].astype(np.float32),orig,[str(names[i]) for i in orig],len(kept))
def biofusion_view(ftr,btr,y,fv,bv,names,seed):
 v=fusion_view(ftr,y,fv,names,seed,687)
 if np.any(np.var(btr,axis=0)<=0):raise StageError("Mandatory BioCore feature constant")
 sc=StandardScaler();a=sc.fit_transform(btr);b=sc.transform(bv);xt=np.hstack([a,v.train]).astype(np.float32);xv=np.hstack([b,v.val]).astype(np.float32)
 if xt.shape[1]!=700:raise StageError("BioFusion dimension failure")
 return View(xt,xv,v.selected,v.names,v.kept)

def seed_all(s):
 import torch;random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
 torch.backends.cudnn.benchmark=False
def build_tabpfn(ckpt,seed):
 from tabpfn import TabPFNClassifier
 from tabpfn.constants import ModelVersion
 if sha256_file(ckpt)!=EXPECTED_V26_SHA:raise StageError("V2.6 weight SHA drift")
 # TabPFN 8.x changed constructor/factory defaults over time (including
 # n_estimators='auto' and auto-scaling behavior). The scientific lock says
 # EXACTLY 8 ensemble members. Therefore never infer this from package defaults:
 # explicitly override the V2.6 factory and fail closed if the constructed
 # object does not expose the requested settings.
 supported=set(inspect.signature(TabPFNClassifier.__init__).parameters)-{"self"}
 cand={
  "model_path":str(ckpt),
  "device":"cuda",
  "n_estimators":8,
  "softmax_temperature":.9,
  "balance_probabilities":False,
  "average_before_softmax":False,
  "ignore_pretraining_limits":True,
  "fit_mode":"low_memory",
  "memory_saving_mode":"auto",
  "random_state":int(seed),
  "inference_precision":"autocast",
  "n_preprocessing_jobs":1,
 }
 # Newer TabPFN releases may automatically increase the ensemble size for
 # feature coverage. That would violate the frozen n_estimators=8 specification.
 # Disable it whenever the installed API supports this switch.
 if "auto_scale_n_estimators" in supported:
  cand["auto_scale_n_estimators"]=False
 overrides={k:v for k,v in cand.items() if k in supported}
 # Use the official version factory rather than a raw constructor so any
 # V2.6-specific inference configuration remains version-correct; all
 # scientifically frozen settings are explicit overrides.
 m=TabPFNClassifier.create_default_for_version(ModelVersion.V2_6,**overrides)
 checks={
  "n_estimators":getattr(m,"n_estimators",None),
  "softmax_temperature":getattr(m,"softmax_temperature",None),
  "balance_probabilities":getattr(m,"balance_probabilities",None),
  "average_before_softmax":getattr(m,"average_before_softmax",None),
  "model_path":str(getattr(m,"model_path","")),
  "auto_scale_n_estimators":getattr(m,"auto_scale_n_estimators","UNAVAILABLE"),
 }
 try:nest=int(checks["n_estimators"])
 except Exception as e:raise StageError(f"V2.6 factory did not honor explicit n_estimators=8: {checks}") from e
 if nest!=8:raise StageError(f"V2.6 factory n_estimators drift: {checks}")
 if not math.isclose(float(checks["softmax_temperature"]),.9,rel_tol=0,abs_tol=1e-15):
  raise StageError(f"V2.6 softmax_temperature drift: {checks}")
 if bool(checks["balance_probabilities"]) is not False or bool(checks["average_before_softmax"]) is not False:
  raise StageError(f"V2.6 probability-setting drift: {checks}")
 if "auto_scale_n_estimators" in supported and checks["auto_scale_n_estimators"] is not False:
  raise StageError(f"V2.6 auto_scale_n_estimators was not disabled: {checks}")
 try:
  mp=Path(checks["model_path"]).expanduser().resolve()
  if not mp.is_file() or sha256_file(mp)!=EXPECTED_V26_SHA:
   raise StageError(f"V2.6 model_path does not resolve to frozen checkpoint: {checks}")
 except Exception as e:
  if isinstance(e,StageError):raise
  raise StageError(f"Could not validate constructed V2.6 model_path: {checks}") from e
 return m,{**overrides,"factory":"TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)"}

def verify_fitted_tabpfn(m):
 # In newer TabPFN, n_estimators_ is the actual post-fit ensemble count.
 # Enforce the scientific specification after fit as well as before fit.
 eff=getattr(m,"n_estimators_",None)
 if eff is not None and int(eff)!=8:
  raise StageError(f"Effective TabPFN ensemble size drifted after fit: n_estimators_={eff}, expected 8")
 return m

def predict_pos(m,x):
 out=[np.asarray(m.predict_proba(x[i:i+1000])[:,1],float) for i in range(0,len(x),1000)];p=np.concatenate(out)
 if not np.isfinite(p).all():raise StageError("Nonfinite probabilities")
 return p
def fit_predict(x,y,xv,ckpt,model_seed,mix_seed):
 seed_all(model_seed);perm=np.random.default_rng(mix_seed).permutation(len(y));m,par=build_tabpfn(ckpt,model_seed);m.fit(x[perm],y[perm]);verify_fitted_tabpfn(m);return predict_pos(m,xv),{"model_seed":model_seed,"mix_seed":mix_seed,"permutation_sha256":index_hash(perm),"params":{k:str(v) for k,v in par.items()}}
def historical(bundle,root,seed,fold,tr,va):
 with np.load(resolve_t4_state(root,seed,fold),allow_pickle=False) as z:io=np.asarray(z["inner_oof"],float);done=np.asarray(z["inner_done"],np.int8)
 if io.shape!=(len(tr),) or not np.all(done==1):raise StageError("Historical inner state invalid")
 g=bundle.t4_oof[(bundle.t4_oof.seed.astype(int)==seed)&(bundle.t4_oof.outer_fold.astype(int)==fold)].set_index("row_index");p=np.array([g.loc[int(i),"probability"] for i in va],float)
 t,_=target_threshold(bundle.y[tr],io);r=bundle.phase1_paired[(bundle.phase1_paired.seed.astype(int)==seed)&(bundle.phase1_paired.outer_fold.astype(int)==fold)]
 frozen=float(r.iloc[0]["D1_threshold"])
 if not math.isclose(t,frozen,abs_tol=1e-12):raise StageError("D1 threshold drift")
 return io,p,frozen
def configure_plot():
 import matplotlib as mpl;mpl.rcParams.update({"font.size":14,"axes.titlesize":18,"axes.titleweight":"bold","axes.labelsize":15,"axes.labelweight":"bold","xtick.labelsize":12,"ytick.labelsize":12,"legend.fontsize":12,"savefig.dpi":600,"pdf.fonttype":42,"ps.fonttype":42})
def bold_ticks(ax):
 for x in list(ax.get_xticklabels())+list(ax.get_yticklabels()):x.set_fontweight("bold")
def save_fig(fig,stem):
 fig.tight_layout();fig.savefig(stem.with_suffix(".png"),dpi=600,bbox_inches="tight");fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight");fig.savefig(stem.with_suffix(".svg"),bbox_inches="tight")
