#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,math,os,signal,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix,roc_auc_score
from attempt5_biofusion_common_v1_2 import *

STOP=False;SIGCOUNT=0
class SafePause(Exception):pass
def sig(signum,frame):
 global STOP,SIGCOUNT;SIGCOUNT+=1
 if SIGCOUNT==1:STOP=True;print("\n[PAUSE REQUESTED] Current TabPFN fit will finish, checkpoint, then stop.",flush=True)
 else:print("\n[EMERGENCY SECOND SIGNAL] Earlier atomic checkpoints remain valid.",flush=True);raise KeyboardInterrupt
def ckpause():
 if STOP:raise SafePause
def fdir(root,seed,fold):return root/f"checkpoints/seed_{seed:04d}/fold_{fold:02d}"
def fp(lock,seed,fold,tr,va,inputs):return canonical_hash({"lock":lock["lock_payload_sha256"],"seed":seed,"fold":fold,"tr":index_hash(tr),"va":index_hash(va),"inputs":dict(sorted(inputs.items()))})
def spaths(d):return d/"BIOFUSION_STATE.npz",d/"BIOFUSION_STATE.json"
def save_state(d,fingerprint,s,meta):
 d.mkdir(parents=True,exist_ok=True);npz,js=spaths(d);tmp=npz.with_name(npz.name+f".tmp.{os.getpid()}.npz")
 np.savez_compressed(tmp,fingerprint=np.asarray(fingerprint),m0i=s["m0i"],m1i=s["m1i"],done=s["done"],m0o=s["m0o"],m1o=s["m1o"],odone=s["odone"]);os.replace(tmp,npz)
 raw=json.dumps({"fingerprint":fingerprint,"status":"PARTIAL","npz_sha256":sha256_file(npz),"metadata":meta},indent=2,sort_keys=True,allow_nan=False,default=str)+"\n";t=js.with_name(js.name+f".tmp.{os.getpid()}");t.write_text(raw);os.replace(t,js)
def load_state(d,fingerprint,ntr,nva):
 npz,js=spaths(d);empty_meta={"inner":[],"outer":{}}
 if not npz.exists():
  return {"m0i":np.full(ntr,np.nan),"m1i":np.full(ntr,np.nan),"done":np.zeros((3,2),np.int8),"m0o":np.full(nva,np.nan),"m1o":np.full(nva,np.nan),"odone":np.zeros(2,np.int8)},empty_meta
 with np.load(npz,allow_pickle=False) as z:
  if str(z["fingerprint"].item())!=fingerprint:raise StageError("Checkpoint fingerprint mismatch")
  s={k:np.asarray(z[k]) for k in ("m0i","m1i","done","m0o","m1o","odone")}
 if s["m0i"].shape!=(ntr,) or s["m1i"].shape!=(ntr,) or s["done"].shape!=(3,2) or s["odone"].shape!=(2,):raise StageError("Checkpoint shape mismatch")
 # A completed branch must have finite persisted probabilities.
 if int(s["odone"][0])==1 and not np.isfinite(s["m0o"]).all():raise StageError("Resume state says M0 outer complete but probabilities are incomplete")
 if int(s["odone"][1])==1 and not np.isfinite(s["m1o"]).all():raise StageError("Resume state says M1 outer complete but probabilities are incomplete")
 meta=empty_meta
 if js.exists():
  try:
   jo=json.loads(js.read_text())
   # Trust metadata only when it is bound to this exact NPZ generation.
   if jo.get("fingerprint")==fingerprint and jo.get("npz_sha256")==sha256_file(npz):
    md=jo.get("metadata",{})
    if isinstance(md,dict):
     meta={"inner":list(md.get("inner",[])) if isinstance(md.get("inner",[]),list) else [],
           "outer":dict(md.get("outer",{})) if isinstance(md.get("outer",{}),dict) else {}}
  except Exception:
   # Numeric state remains authoritative; deterministic selector metadata can
   # be reconstructed below without re-fitting TabPFN or changing predictions.
   meta=empty_meta
 else:
  atomic_json(js,{"fingerprint":fingerprint,"status":"PARTIAL","npz_sha256":sha256_file(npz),"metadata":meta,"reconstructed_from_npz":True})
 return s,meta
def finalpaths(d):return d/"FOLD_FINAL.json",d/"FOLD_FINAL.npz"
def loadfinal(d,fingerprint):
 js,npz=finalpaths(d)
 if not(js.exists() and npz.exists()):return None
 o=json.loads(js.read_text())
 if o.get("status")!="PASS" or o.get("fingerprint")!=fingerprint or o.get("final_npz_sha256")!=sha256_file(npz):raise StageError("Final checkpoint validation failure")
 return o

def preflight(root,lock,bundle):
 env=check_env();parent_rel="code/65_attempt5_biofusion700_matched_v1_2.py";this_rel="code/65_attempt5_biofusion700_matched_v1_2_1.py"
 # The scientific lock remains immutable. This runner is allowed only through
 # a hash-bound technical amendment that changes resume metadata handling and
 # no scientific setting, split, selector, threshold, model, or prediction.
 if sha256_file(root/parent_rel)!=lock["code_sha256"][parent_rel]:raise StageError("Parent v1.2 runner differs from immutable scientific lock")
 ap=root/"locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_TECHNICAL_AMENDMENT_v1.2.1.json"
 if not ap.is_file():raise StageError("Technical amendment v1.2.1 missing; run the hotfix installer first")
 am=json.loads(ap.read_text());ah=am.get("amendment_payload_sha256");ab=dict(am);ab.pop("amendment_payload_sha256",None)
 if ah!=canonical_hash(ab):raise StageError("Technical amendment self-integrity failed")
 if am.get("scientific_lock_payload_sha256")!=lock.get("lock_payload_sha256"):raise StageError("Technical amendment is bound to a different scientific lock")
 if am.get("parent_runner_sha256")!=lock["code_sha256"][parent_rel]:raise StageError("Technical amendment parent-runner binding failed")
 if am.get("new_runner_sha256")!=sha256_file(root/this_rel):raise StageError("Technical amendment new-runner binding failed")
 if am.get("scientific_change") is not False:raise StageError("Technical amendment incorrectly declares a scientific change")
 if sha256_file(Path(lock["environment"]["checkpoint_path"]))!=lock["environment"]["checkpoint_sha256"]:raise StageError("Locked checkpoint changed")
 c=root/"audits/attempt5_biofusion700_v1_2/ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json"
 if not c.is_file():raise StageError("Run script 64 canary first")
 co=json.loads(c.read_text())
 if co.get("status")!="PASS" or co.get("reproducibility_gate_pass") is not True:raise StageError("Canary reproducibility gate failed")
 for seed in SEEDS:
  outer=StratifiedKFold(5,shuffle=True,random_state=seed)
  for fold,(tr,va) in enumerate(outer.split(np.zeros(7121),bundle.y),1):historical(bundle,root,seed,fold,tr,va)
 return env

def evalfold(root,lock,b,ckpt,seed,fold,tr,va,res):
 d=fdir(res,seed,fold);finger=fp(lock,seed,fold,tr,va,b.input_hashes);old=loadfinal(d,finger)
 if old is not None:return old,True
 s,meta=load_state(d,finger,len(tr),len(va))
 inner=StratifiedKFold(3,shuffle=True,random_state=seed+fold*10000+17);splits=list(inner.split(np.zeros(len(tr)),b.y[tr]))
 for j,(itl,ivl) in enumerate(splits,1):
  tg=tr[itl];vg=tr[ivl];miseed=stable_seed(seed,fold,j,4402);ms=stable_seed(seed,fold,j,8801);mix=stable_seed(seed,fold,j,7301)
  if s["done"][j-1,0]==0:
   v=fusion_view(b.X_fusion[tg],b.y[tg],b.X_fusion[vg],b.fusion_names,miseed,700);p,fm=fit_predict(v.train,b.y[tg],v.val,ckpt,ms,mix);s["m0i"][ivl]=p;s["done"][j-1,0]=1;meta["inner"].append({"fold":j,"branch":"M0","selected":v.selected.tolist(),"fit":fm});save_state(d,finger,s,meta);ckpause()
  if s["done"][j-1,1]==0:
   v=biofusion_view(b.X_fusion[tg],b.X_bio[tg],b.y[tg],b.X_fusion[vg],b.X_bio[vg],b.fusion_names,miseed);p,fm=fit_predict(v.train,b.y[tg],v.val,ckpt,ms,mix);s["m1i"][ivl]=p;s["done"][j-1,1]=1;meta["inner"].append({"fold":j,"branch":"M1","selected":v.selected.tolist(),"fit":fm});save_state(d,finger,s,meta);ckpause()
 if not np.all(s["done"]==1) or not np.isfinite(s["m0i"]).all() or not np.isfinite(s["m1i"]).all():raise StageError("Inner OOF incomplete")
 t0,tm0=target_threshold(b.y[tr],s["m0i"]);t1,tm1=target_threshold(b.y[tr],s["m1i"]);miseed=stable_seed(seed,fold,7701);ms=stable_seed(seed,fold,9901);mix=stable_seed(seed,fold,9902)
 if s["odone"][0]==0:
  v=fusion_view(b.X_fusion[tr],b.y[tr],b.X_fusion[va],b.fusion_names,miseed,700);p,fm=fit_predict(v.train,b.y[tr],v.val,ckpt,ms,mix);s["m0o"][:]=p;s["odone"][0]=1;meta["outer"]["M0"]={"selected":v.selected.tolist(),"fit":fm};save_state(d,finger,s,meta);ckpause()
 if s["odone"][1]==0:
  v=biofusion_view(b.X_fusion[tr],b.X_bio[tr],b.y[tr],b.X_fusion[va],b.X_bio[va],b.fusion_names,miseed);p,fm=fit_predict(v.train,b.y[tr],v.val,ckpt,ms,mix);s["m1o"][:]=p;s["odone"][1]=1;meta["outer"]["M1"]={"selected":v.selected.tolist(),"fit":fm};save_state(d,finger,s,meta);ckpause()
 # v1.2 resume bug repair: a prior process could have completed and persisted an
 # outer branch while a fresh process reset in-memory metadata to {}. Recover
 # the selector provenance without touching the persisted probabilities.
 # First preference is the hash-bound state JSON loaded above. If that metadata
 # is absent/stale, deterministically rerun ONLY the train-fold selector.
 if int(s["odone"][0])==1 and "M0" not in meta["outer"]:
  rv=fusion_view(b.X_fusion[tr],b.y[tr],b.X_fusion[va],b.fusion_names,miseed,700)
  meta["outer"]["M0"]={"selected":rv.selected.tolist(),"fit":{"resume_metadata_recovery":"selector-only; no TabPFN fit; persisted probabilities unchanged"}}
  save_state(d,finger,s,meta)
  print(f"[RESUME-METADATA] seed={seed} fold={fold} recovered M0 selector provenance without model refit",flush=True)
 if int(s["odone"][1])==1 and "M1" not in meta["outer"]:
  rv=biofusion_view(b.X_fusion[tr],b.X_bio[tr],b.y[tr],b.X_fusion[va],b.X_bio[va],b.fusion_names,miseed)
  meta["outer"]["M1"]={"selected":rv.selected.tolist(),"fit":{"resume_metadata_recovery":"selector-only; no TabPFN fit; persisted probabilities unchanged"}}
  save_state(d,finger,s,meta)
  print(f"[RESUME-METADATA] seed={seed} fold={fold} recovered M1 selector provenance without model refit",flush=True)
 _,hp,ht=historical(b,root,seed,fold,tr,va);mets={"HIST":metrics(b.y[va],hp,ht),"M0":metrics(b.y[va],s["m0o"],t0),"M1":metrics(b.y[va],s["m1o"],t1)}
 o={"status":"PASS","stage":STAGE,"version":VERSION,"fingerprint":finger,"seed":seed,"outer_fold":fold,"metrics":mets,"M0_threshold_meta":tm0,"M1_threshold_meta":tm1,"M0_selected_fusion_indices":meta["outer"]["M0"]["selected"],"M1_selected_fusion_indices":meta["outer"]["M1"]["selected"],"M1_mandatory_biocore_count":13,"M1_dimension":700,"training_row_policy":"deterministically mixed; same seed lineage M0/M1","protected_benchmark_accessed":False}
 js,npz=finalpaths(d);tmp=npz.with_name(npz.name+f".tmp.{os.getpid()}.npz");np.savez_compressed(tmp,row_index=va,label=b.y[va],hist_probability=hp,m0_probability=s["m0o"],m1_probability=s["m1o"],hist_prediction=(hp>=ht).astype(np.int8),m0_prediction=(s["m0o"]>=t0).astype(np.int8),m1_prediction=(s["m1o"]>=t1).astype(np.int8));os.replace(tmp,npz);o["final_npz_sha256"]=sha256_file(npz);atomic_json(js,o);return o,False

def gate(df,cand,ref,seeddf):
 d=df[f"{cand}_target_mcc"]-df[f"{ref}_target_mcc"];wins=int((d>0).sum());sw=int((seeddf[f"{cand}_target_mcc"]>seeddf[f"{ref}_target_mcc"]).sum());ad=float((df[f"{cand}_auroc"]-df[f"{ref}_auroc"]).mean());pd=float((df[f"{cand}_target_auprc"]-df[f"{ref}_target_auprc"]).mean())
 g={"mean_target_mcc_delta":float(d.mean()),"fold_wins":wins,"seed_wins":sw,"mean_auroc_delta":ad,"mean_target_auprc_delta":pd};g["pass"]=bool(g["mean_target_mcc_delta"]>0 and wins>=15 and sw>=4 and (ad>0 or pd>0) and ad>=-.002 and pd>=-.002);return g
def aggregate(root,b,lock,res,aud):
 rows=[];pr=[];fr=[]
 for seed in SEEDS:
  outer=StratifiedKFold(5,shuffle=True,random_state=seed)
  for fold,(tr,va) in enumerate(outer.split(np.zeros(7121),b.y),1):
   d=fdir(res,seed,fold);o=loadfinal(d,fp(lock,seed,fold,tr,va,b.input_hashes))
   if o is None:raise StageError(f"Missing final {seed}/{fold}")
   r={"seed":seed,"outer_fold":fold}
   for br in ("HIST","M0","M1"):
    for k,v in o["metrics"][br].items():r[f"{br}_{k}"]=v
   rows.append(r)
   with np.load(finalpaths(d)[1],allow_pickle=False) as z:
    for q,idx in enumerate(z["row_index"].astype(int)):pr.append({"seed":seed,"outer_fold":fold,"row_index":idx,"row_id":str(b.manifest.iloc[idx].row_id),"label":int(z["label"][q]),**{f"{br}_probability":float(z[f"{br.lower() if br!='HIST' else 'hist'}_probability"][q]) for br in ("HIST","M0","M1")},**{f"{br}_prediction":int(z[f"{br.lower() if br!='HIST' else 'hist'}_prediction"][q]) for br in ("HIST","M0","M1")}})
   for idx in o["M1_selected_fusion_indices"]:fr.append({"seed":seed,"outer_fold":fold,"fusion_index":int(idx),"feature_name":b.fusion_names[int(idx)],"block":"RichRep" if int(idx)<841 else "ESM2"})
 df=pd.DataFrame(rows).sort_values(["seed","outer_fold"]);pred=pd.DataFrame(pr)
 if len(df)!=25 or len(pred)!=35605 or pred.duplicated(["seed","row_index"]).any():raise StageError("Aggregate universe mismatch")
 sr=[]
 for seed,g in pred.groupby("seed"):
  rec={"seed":int(seed)};y=g.label.to_numpy(np.int8)
  for br in ("HIST","M0","M1"):
   pp=g[f"{br}_probability"].to_numpy();yp=g[f"{br}_prediction"].to_numpy();tn,fp0,fn,tp=confusion_matrix(y,yp,labels=[0,1]).ravel();se=tp/(tp+fn);sp=tn/(tn+fp0);rec[f"{br}_target_mcc"]=target_mcc(se,sp);rec[f"{br}_auroc"]=float(roc_auc_score(y,pp));rec[f"{br}_target_auprc"]=target_ap(y,pp)
  sr.append(rec)
 seeddf=pd.DataFrame(sr);gm0=gate(df,"M1","M0",seeddf);gh=gate(df,"M1","HIST",seeddf);decision="PROMOTE_BIOFUSION700" if gm0["pass"] and gh["pass"] else "DO_NOT_PROMOTE_BIOFUSION700"
 primary=[]
 for br in ("HIST","M0","M1"):
  rec={"branch":br}
  for k in ("target_mcc","auroc","target_auprc","sensitivity","specificity","balanced_accuracy","mcc","auprc","brier","brier_balanced","threshold"):
   v=df[f"{br}_{k}"].to_numpy(float);rec[k+"_mean"]=v.mean();rec[k+"_sd"]=v.std(ddof=1)
  primary.append(rec)
 freq=pd.DataFrame(fr).groupby(["fusion_index","feature_name","block"],as_index=False).size().rename(columns={"size":"selected_folds"}).sort_values(["selected_folds","fusion_index"],ascending=[False,True])
 for name,obj in [("TABLE_BIOFUSION_PAIRED_OUTER.csv",df),("BIOFUSION_OOF_PREDICTIONS.csv",pred),("TABLE_BIOFUSION_SEED_SUMMARY.csv",seeddf),("TABLE_BIOFUSION_PRIMARY_SUMMARY.csv",pd.DataFrame(primary)),("TABLE_BIOFUSION_M1_FEATURE_STABILITY.csv",freq)]:
  p=res/name
  if p.exists():p.unlink()
  atomic_csv(p,obj)
 aud.mkdir(parents=True,exist_ok=True);p=aud/"ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json"
 if p.exists():p.unlink()
 s={"status":"PASS","decision":decision,"fold_evaluations":25,"seed_evaluations":5,"M1_vs_M0_gate":gm0,"M1_vs_HIST_gate":gh,"protected_benchmark_accessed":False,"M0_claim_boundary":"Versioned current-environment refit, not exact historical TabPFN-7.1.1 reproduction.","HIST_claim_boundary":"Immutable historical T4+D1 reference."};atomic_json(p,s);return s
def selftest():
 y=np.array([0]*90+[1]*10,np.int8);p=np.clip(.15+.65*y+np.random.default_rng(3).normal(0,.15,len(y)),0,1);t,m=target_threshold(y,p);r=metrics(y,p,t);assert -1<=r["target_mcc"]<=1 and 0<=r["target_auprc"]<=1 and m["candidate_count"]>=2
 # Exact promoted Phase-1 boundary convention: selected threshold must be either
 # one observed score or the >max sentinel, never an arbitrary midpoint.
 allowed=set(map(float,np.unique(p)));allowed.add(float(np.nextafter(float(np.max(p)),math.inf)))
 assert float(t) in allowed
 print("BIOFUSION700 RUNNER SELF-TEST: PASS");print(f"Synthetic target MCC: {r['target_mcc']:.4f}");print("Exact Phase-1 score-boundary policy: PASS");return 0
def parse(s):return [int(x) for x in s.split(",") if x.strip()]
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path.home()/"BioB3P_Trust");ap.add_argument("--seeds",default="101,202,303,404,505");ap.add_argument("--outer-folds",default="1,2,3,4,5");ap.add_argument("--preflight-only",action="store_true");ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
 if a.self_test:return selftest()
 root=a.root.expanduser().resolve();lp=root/"locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json"
 if not lp.is_file():raise FileNotFoundError("Run script 63 first")
 lock=json.loads(lp.read_text());b=load_data(root,True);env=preflight(root,lock,b);seeds=parse(a.seeds);folds=parse(a.outer_folds)
 if not set(seeds).issubset(SEEDS) or not set(folds).issubset({1,2,3,4,5}):raise ValueError("Invalid execution subset")
 ckpt=Path(lock["environment"]["checkpoint_path"]);print("="*110);print("ATTEMPT-5 BIOFUSION700 MATCHED CHALLENGE");print("="*110);print("M0: Fusion2121 -> MI700 -> TabPFN-2.6");print("M1: BioCore13 + MI687(Fusion2121) = 700 -> TabPFN-2.6");print(f"TabPFN distribution: {env['versions']['tabpfn']} (matched refit)");print("Main row policy: deterministic mixed order for both branches");print("Protected benchmark: NOT ACCESSED");print("Pause/resume: ENABLED");print("Preflight: PASS")
 if a.preflight_only:print("ATTEMPT5 BIOFUSION700 PREFLIGHT: PASS");return 0
 signal.signal(signal.SIGINT,sig);signal.signal(signal.SIGTERM,sig);res=root/"results/attempt5_biofusion700_v1_2";aud=root/"audits/attempt5_biofusion700_v1_2";done=0;total=len(seeds)*len(folds)
 try:
  for seed in seeds:
   splits=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(7121),b.y))
   for fold in folds:
    tr,va=splits[fold-1];o,reused=evalfold(root,lock,b,ckpt,seed,fold,tr,va,res);done+=1;print(f"[{done:02d}/{total:02d}] {'REUSE' if reused else 'PASS'} seed={seed} fold={fold} | HIST={o['metrics']['HIST']['target_mcc']:.4f} M0={o['metrics']['M0']['target_mcc']:.4f} M1={o['metrics']['M1']['target_mcc']:.4f} ΔM1-M0={o['metrics']['M1']['target_mcc']-o['metrics']['M0']['target_mcc']:+.4f}",flush=True);ckpause()
 except SafePause:print("\nSAFE PAUSE COMPLETE\nResume with the exact same command.");return 130
 if set(seeds)==set(SEEDS) and set(folds)=={1,2,3,4,5}:
  s=aggregate(root,b,lock,res,aud);print("\nATTEMPT5 BIOFUSION700 MATCHED CHALLENGE: PASS");print("Decision:",s["decision"]);print("M1 vs M0:",s["M1_vs_M0_gate"]);print("M1 vs HIST:",s["M1_vs_HIST_gate"])
 else:print("Execution subset complete; no scientific decision until all 25 folds.")
 return 0
if __name__=="__main__":raise SystemExit(main())
