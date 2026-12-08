#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import attempt5_reliability_common_v1 as r

DPI=600

def savefig(base:Path):
    base.parent.mkdir(parents=True,exist_ok=True);plt.tight_layout();plt.savefig(base.with_suffix('.png'),dpi=DPI,bbox_inches='tight');plt.savefig(base.with_suffix('.pdf'),bbox_inches='tight');plt.savefig(base.with_suffix('.svg'),bbox_inches='tight');plt.close()

def reliability_points(y,p,w=None,bins=10):
    y=np.asarray(y,float);p=np.asarray(p,float);w=np.ones(len(y),float) if w is None else np.asarray(w,float);order=np.argsort(p,kind='mergesort');chunks=np.array_split(order,min(bins,len(order)));xs=[];ys=[];sizes=[]
    for idx in chunks:
        if len(idx)==0:continue
        ww=w[idx];s=float(ww.sum());xs.append(float(np.sum(ww*p[idx])/s));ys.append(float(np.sum(ww*y[idx])/s));sizes.append(s)
    return np.array(xs),np.array(ys),np.array(sizes)

def clustered_bootstrap(pred:pd.DataFrame,reps=5000,seed=20260829):
    # Exact cluster bootstrap at unique-peptide level. Each peptide contributes
    # all five seed-level predictions. Precompute per-peptide mean score deltas
    # so 5,000 replicates stay fast and deterministic.
    g=pred.sort_values(["row_index","seed"]).copy()
    counts=g.groupby("row_index").size()
    if len(counts)!=r.EXPECTED_ROWS or not np.all(counts.to_numpy()==5):
        raise r.ReliabilityError("Bootstrap requires exactly five seed records per peptide")
    def nll(y,p):
        p=np.clip(np.asarray(p,float),r.EPS,1-r.EPS);y=np.asarray(y,float)
        return -(y*np.log(p)+(1-y)*np.log1p(-p))
    yrec=g.label.to_numpy(np.int8)
    d_src_ll=nll(yrec,g.source_temp_probability)-nll(yrec,g.raw_probability)
    d_src_br=(g.source_temp_probability.to_numpy(float)-yrec)**2-(g.raw_probability.to_numpy(float)-yrec)**2
    d_tgt_ll=nll(yrec,g.target_temp_probability)-nll(yrec,g.target_shift_probability)
    d_tgt_br=(g.target_temp_probability.to_numpy(float)-yrec)**2-(g.target_shift_probability.to_numpy(float)-yrec)**2
    tmp=pd.DataFrame({"row_index":g.row_index.astype(int),"label":yrec,"sll":d_src_ll,"sbr":d_src_br,"tll":d_tgt_ll,"tbr":d_tgt_br})
    row=tmp.groupby("row_index",sort=True).agg({"label":"first","sll":"mean","sbr":"mean","tll":"mean","tbr":"mean"})
    labels=row.label.to_numpy(np.int8);sll=row.sll.to_numpy(float);sbr=row.sbr.to_numpy(float);tll=row.tll.to_numpy(float);tbr=row.tbr.to_numpy(float)
    rng=np.random.default_rng(seed);vals=np.empty((reps,4),float);base=np.arange(r.EXPECTED_ROWS)
    for b in range(reps):
        idx=rng.choice(base,size=r.EXPECTED_ROWS,replace=True);yy=labels[idx];pos=yy==1;neg=~pos
        if not np.any(pos) or not np.any(neg):raise r.ReliabilityError("Degenerate bootstrap replicate")
        vals[b,0]=float(np.mean(sll[idx]));vals[b,1]=float(np.mean(sbr[idx]))
        vals[b,2]=0.5*float(np.mean(tll[idx][pos]))+0.5*float(np.mean(tll[idx][neg]))
        vals[b,3]=0.5*float(np.mean(tbr[idx][pos]))+0.5*float(np.mean(tbr[idx][neg]))
    names=['source_delta_logloss','source_delta_brier','target_delta_logloss','target_delta_brier'];out={}
    for j,n in enumerate(names):out[n]={"mean":float(vals[:,j].mean()),"ci95_low":float(np.quantile(vals[:,j],.025)),"ci95_high":float(np.quantile(vals[:,j],.975))}
    return out

def run(root:Path):
    audit=r.read_json(r.require(root/r.AUDIT_REL/'ATTEMPT5_FINAL_ANCHOR_RELIABILITY_AUDIT.json'))
    if audit.get('status')!='PASS' or audit.get('protected_benchmark_accessed') is not False:raise r.ReliabilityError('Reliability audit not clean PASS')
    fold=pd.read_csv(root/r.RESULT_REL/'TABLE_RELIABILITY_FOLD_METRICS.csv');seeddf=pd.read_csv(root/r.RESULT_REL/'TABLE_RELIABILITY_SEED_SUMMARY.csv');par=pd.read_csv(root/r.RESULT_REL/'TABLE_RELIABILITY_CALIBRATION_PARAMETERS.csv');pred=pd.read_csv(root/r.RESULT_REL/'RELIABILITY_OOF_PREDICTIONS.csv')
    rep=root/r.REPORT_REL;rep.mkdir(parents=True,exist_ok=True)
    boot=clustered_bootstrap(pred,5000,20260829);r.atomic_json(rep/'RELIABILITY_CLUSTER_BOOTSTRAP.json',boot)
    # Primary summary.
    summary=pd.DataFrame([
      {'View':'SOURCE_RAW','LogLoss':fold.SOURCE_RAW_logloss.mean(),'Brier':fold.SOURCE_RAW_brier.mean(),'ECE15':fold.SOURCE_RAW_ece15.mean(),'CalIntercept':fold.SOURCE_RAW_calibration_intercept.mean(),'CalSlope':fold.SOURCE_RAW_calibration_slope.mean()},
      {'View':'SOURCE_TEMP','LogLoss':fold.SOURCE_TEMP_logloss.mean(),'Brier':fold.SOURCE_TEMP_brier.mean(),'ECE15':fold.SOURCE_TEMP_ece15.mean(),'CalIntercept':fold.SOURCE_TEMP_calibration_intercept.mean(),'CalSlope':fold.SOURCE_TEMP_calibration_slope.mean()},
      {'View':'TARGET_SHIFT','LogLoss':fold.TARGET_SHIFT_logloss.mean(),'Brier':fold.TARGET_SHIFT_brier.mean(),'ECE15':fold.TARGET_SHIFT_ece15.mean(),'CalIntercept':fold.TARGET_SHIFT_calibration_intercept.mean(),'CalSlope':fold.TARGET_SHIFT_calibration_slope.mean()},
      {'View':'TARGET_TEMP','LogLoss':fold.TARGET_TEMP_logloss.mean(),'Brier':fold.TARGET_TEMP_brier.mean(),'ECE15':fold.TARGET_TEMP_ece15.mean(),'CalIntercept':fold.TARGET_TEMP_calibration_intercept.mean(),'CalSlope':fold.TARGET_TEMP_calibration_slope.mean()},
    ])
    r.atomic_csv(rep/'TABLE_RELIABILITY_PRIMARY_SUMMARY.csv',summary);r.atomic_csv(rep/'TABLE_RELIABILITY_FOLD_METRICS_FULL.csv',fold);r.atomic_csv(rep/'TABLE_RELIABILITY_SEED_SUMMARY.csv',seeddf);r.atomic_csv(rep/'TABLE_RELIABILITY_CALIBRATION_PARAMETERS.csv',par)
    # Source reliability diagram.
    y=pred.label.to_numpy(np.int8)
    plt.figure(figsize=(7.5,6.2));plt.plot([0,1],[0,1],'--',label='Ideal')
    for col,label in [('raw_probability','Raw T4'),('source_temp_probability','Source temperature')]:
        x,z,_=reliability_points(y,pred[col].to_numpy(float),None,10);plt.plot(x,z,marker='o',label=label)
    plt.xlabel('Mean predicted probability');plt.ylabel('Observed positive fraction');plt.title('Source-prevalence reliability');plt.legend();savefig(rep/'FIG_RELIABILITY_SOURCE')
    # Target reliability diagram.
    w=r.target_weights(y)
    plt.figure(figsize=(7.5,6.2));plt.plot([0,1],[0,1],'--',label='Ideal')
    for col,label in [('target_shift_probability','Prior-shift baseline'),('target_temp_probability','Target temperature')]:
        x,z,_=reliability_points(y,pred[col].to_numpy(float),w,10);plt.plot(x,z,marker='o',label=label)
    plt.xlabel('Mean target-prior probability');plt.ylabel('Weighted observed positive fraction');plt.title('Target-prior (π*=0.50) reliability');plt.legend();savefig(rep/'FIG_RELIABILITY_TARGET_PRIOR')
    # Fold deltas logloss.
    plt.figure(figsize=(8.4,5.7));x=np.arange(len(fold));plt.axhline(0,linestyle='--');plt.scatter(x,fold.source_delta_logloss,label='Source temp - raw');plt.scatter(x,fold.target_delta_logloss,label='Target temp - shift');plt.xlabel('Outer evaluation (25 folds)');plt.ylabel('Δ log loss (negative is better)');plt.title('Held-out calibration effect across repeated outer folds');plt.legend();savefig(rep/'FIG_RELIABILITY_LOGLOSS_DELTAS')
    # Brier deltas.
    plt.figure(figsize=(8.4,5.7));plt.axhline(0,linestyle='--');plt.scatter(x,fold.source_delta_brier,label='Source temp - raw');plt.scatter(x,fold.target_delta_brier,label='Target temp - shift');plt.xlabel('Outer evaluation (25 folds)');plt.ylabel('Δ Brier score (negative is better)');plt.title('Held-out Brier-score effect');plt.legend();savefig(rep/'FIG_RELIABILITY_BRIER_DELTAS')
    # Temperatures.
    plt.figure(figsize=(8.4,5.7));plt.plot(x,par.source_temperature,marker='o',label='Source T');plt.plot(x,par.target_temperature,marker='o',label='Target T');plt.axhline(1,linestyle='--');plt.xlabel('Outer evaluation (25 folds)');plt.ylabel('Temperature');plt.title('Fold-local calibration parameter stability');plt.legend();savefig(rep/'FIG_RELIABILITY_TEMPERATURES')
    # Calibration slope.
    plt.figure(figsize=(8.4,5.7));plt.axhline(1,linestyle='--');plt.scatter(x,fold.SOURCE_RAW_calibration_slope,label='Source raw');plt.scatter(x,fold.SOURCE_TEMP_calibration_slope,label='Source temp');plt.scatter(x,fold.TARGET_SHIFT_calibration_slope,label='Target shift');plt.scatter(x,fold.TARGET_TEMP_calibration_slope,label='Target temp');plt.xlabel('Outer evaluation (25 folds)');plt.ylabel('Held-out calibration slope');plt.title('Calibration-slope diagnostics');plt.legend();savefig(rep/'FIG_RELIABILITY_CALIBRATION_SLOPE')
    # Human-/manuscript-facing closure JSON.
    closure={"stage":r.STAGE,"scope":"five-seed T4+D1 calibration/reliability closure","performance_anchor":"T4 + D1","performance_search":"CLOSED","source_calibration_decision":audit['source_calibration_decision'],"target_calibration_decision":audit['target_calibration_decision'],"hard_decision_policy":"T4 + D1 unchanged","bootstrap":boot,"protected_benchmark_accessed":False}
    r.atomic_json(rep/'RELIABILITY_Q1_CLOSURE.json',closure)
    # Asset manifest excluding itself.
    assets=[]
    for p in sorted(rep.iterdir()):
        if p.name=='Q1_ASSET_MANIFEST.json' or not p.is_file():continue
        assets.append({'file':p.name,'bytes':p.stat().st_size,'sha256':r.sha256_file(p)})
    manifest={'stage':r.STAGE,'status':'PASS','assets':assets,'asset_count':len(assets),'figures':'PNG 600 DPI + vector PDF + SVG','protected_benchmark_accessed':False}
    r.atomic_json(rep/'Q1_ASSET_MANIFEST.json',manifest)
    print('ATTEMPT5 FINAL ANCHOR RELIABILITY Q1 ASSETS: PASS')
    print(f"Assets   : {len(assets)}")
    print('Figures  : PNG 600 DPI + vector PDF + SVG')
    print(f"Source decision : {audit['source_calibration_decision']}")
    print(f"Target decision : {audit['target_calibration_decision']}")
    print('Protected benchmark: NOT ACCESSED')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=r.ROOT_DEFAULT);a=ap.parse_args();run(a.root.expanduser().resolve())
if __name__=='__main__':main()
