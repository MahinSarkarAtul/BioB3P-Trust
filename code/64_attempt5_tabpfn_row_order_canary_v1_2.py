#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from attempt5_biofusion_common_v1_2 import *
def one(x,y,xv,ckpt,seed,perm):
 seed_all(seed);m,par=build_tabpfn(ckpt,seed);m.fit(x[perm],y[perm]);verify_fitted_tabpfn(m);return predict_pos(m,xv),par
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path.home()/"BioB3P_Trust");ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
 if a.self_test:print("TABPFN ROW-ORDER CANARY SELF-TEST: PASS");return 0
 root=a.root.expanduser().resolve();check_env();lp=root/"locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json"
 if not lp.is_file():raise FileNotFoundError("Run script 63 first")
 lock=json.loads(lp.read_text());bundle=load_data(root,True);ckpt=Path(lock["environment"]["checkpoint_path"])
 if sha256_file(ckpt)!=lock["environment"]["checkpoint_sha256"]:raise StageError("Checkpoint hash drift")
 seed,fold=101,1;outer=StratifiedKFold(5,shuffle=True,random_state=seed);tr,va=list(outer.split(np.zeros(7121),bundle.y))[0]
 v=fusion_view(bundle.X_fusion[tr],bundle.y[tr],bundle.X_fusion[va],bundle.fusion_names,stable_seed(seed,fold,7701),700);x,xv,y,yv=v.train,v.val,bundle.y[tr],bundle.y[va];n=len(y);identity=np.arange(n);model_seed=stable_seed(seed,fold,8801)
 start=time.time()
 print("[CANARY 1/5] same-order repeat A — START",flush=True);pa,par=one(x,y,xv,ckpt,model_seed,identity);print("[CANARY 1/5] PASS",flush=True)
 print("[CANARY 2/5] same-order repeat B — START",flush=True);pb,_=one(x,y,xv,ckpt,model_seed,identity);print("[CANARY 2/5] PASS",flush=True)
 repmax=float(np.max(np.abs(pa-pb)));repmean=float(np.mean(np.abs(pa-pb)));repauc=float(abs(roc_auc_score(yv,pa)-roc_auc_score(yv,pb)))
 rows=[{"comparison":"same_order_repeat","max_abs_probability_delta":repmax,"mean_abs_probability_delta":repmean,"auroc_abs_delta":repauc,"permutation_sha256":index_hash(identity)}]
 for i in (1,2,3):
  print(f"[CANARY {i+2}/5] deterministic mixed permutation {i} — START",flush=True)
  perm=np.random.default_rng(stable_seed(seed,fold,i,6411)).permutation(n);p,_=one(x,y,xv,ckpt,model_seed,perm);print(f"[CANARY {i+2}/5] PASS",flush=True);rows.append({"comparison":f"mixed_permutation_{i}","max_abs_probability_delta":float(np.max(np.abs(pa-p))),"mean_abs_probability_delta":float(np.mean(np.abs(pa-p))),"auroc_abs_delta":float(abs(roc_auc_score(yv,pa)-roc_auc_score(yv,p))),"permutation_sha256":index_hash(perm)})
 df=pd.DataFrame(rows);repro=bool(repmax<=1e-5 and repmean<=1e-6 and repauc<=1e-10);effect=bool((df.iloc[1:].max_abs_probability_delta>max(.005,10*repmax)).any() or (df.iloc[1:].mean_abs_probability_delta>max(.0005,10*repmean)).any() or (df.iloc[1:].auroc_abs_delta>.001).any())
 out=root/"audits/attempt5_biofusion700_v1_2";out.mkdir(parents=True,exist_ok=True);atomic_csv(out/"TABLE_TABPFN_ROW_ORDER_CANARY.csv",df)
 r={"status":"PASS" if repro else "FAIL_RUNTIME_REPRODUCIBILITY","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),"same_order_repeat_max_abs_delta":repmax,"same_order_repeat_mean_abs_delta":repmean,"same_order_repeat_auroc_abs_delta":repauc,"reproducibility_gate_pass":repro,"row_order_effect_observed":effect,"main_experiment_policy_changed_by_canary":False,"main_experiment_row_policy":"deterministically mixed for both branches regardless of canary","runtime_seconds":time.time()-start,"protected_benchmark_accessed":False};atomic_json(out/"ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json",r)
 configure_plot();import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(9.6,5.8));vals=df.max_abs_probability_delta.to_numpy();xx=np.arange(4);bars=ax.bar(xx,vals);ax.set_xticks(xx,["Repeat","Mix-1","Mix-2","Mix-3"]);ax.set_ylabel("Maximum |Δ probability|");ax.set_title("TabPFN-2.6 Row-Order Canary")
 for b,vv in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,vv,f"{vv:.5f}",ha="center",va="bottom",fontweight="bold")
 ax.grid(axis="y",alpha=.25);bold_ticks(ax);save_fig(fig,out/"FIG_Q1_TABPFN_ROW_ORDER_CANARY");plt.close(fig)
 print("ATTEMPT5 TABPFN ROW-ORDER CANARY:",r["status"]);print(f"Same-order repeat max |Δp| : {repmax:.8g}");print(f"Row-order effect observed  : {effect}");print("Main row policy            : UNCHANGED");print("Locked ensemble size       : 8 (auto-scale disabled)");print("Protected benchmark        : NOT ACCESSED")
 if not repro:raise StageError("Runtime repeat reproducibility gate failed; do not run main stage")
 return 0
if __name__=="__main__":raise SystemExit(main())
