#!/usr/bin/env python3
from __future__ import annotations
import argparse,math
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import attempt5_uncertainty_common_v1 as u

def savefig(base:Path):
    plt.tight_layout();plt.savefig(base.with_suffix('.png'),dpi=600,bbox_inches='tight');plt.savefig(base.with_suffix('.pdf'),bbox_inches='tight');plt.savefig(base.with_suffix('.svg'),bbox_inches='tight');plt.close()

def ci(v):
    a=np.asarray(v,float);return {'mean':float(np.mean(a)),'ci95_low':float(np.quantile(a,.025)),'ci95_high':float(np.quantile(a,.975))}

def clustered_bootstrap(pred:pd.DataFrame,reps:int=5000,seed:int=20260829)->dict:
    # Fast unique-peptide cluster bootstrap over precomputed decisions. Each sampled row retains all five repeated-seed predictions.
    g=pred.sort_values(['row_index','seed']);rows=[]
    for ri,x in g.groupby('row_index',sort=True):
      if len(x)!=5: raise u.UncertaintyError('Bootstrap row cluster does not contain five seeds')
      yy=int(x.label.iloc[0]);e=x.error.to_numpy(np.int64);s=x.selected_at_80pct.to_numpy(np.int64);cov=x.conformal90_covered.to_numpy(np.int64);sz=x.conformal90_set_size.to_numpy(np.int64)
      rows.append((yy,int(e.sum()),int(s.sum()),int((e*s).sum()),int(cov.sum()),int(sz.sum())))
    a=np.asarray(rows,np.int64);n=len(a);rng=np.random.default_rng(seed);vals={k:[] for k in ['error_rate_full','error_rate_80','risk_reduction_80','errors_abstained_fraction_80','conformal90_coverage','conformal90_positive_coverage','conformal90_negative_coverage','conformal90_mean_set_size']}
    chunk=100
    for start in range(0,reps,chunk):
      b=min(chunk,reps-start);idx=rng.integers(0,n,size=(b,n),endpoint=False);x=a[idx]
      y=x[:,:,0];err=x[:,:,1].sum(1);sel=x[:,:,2].sum(1);selerr=x[:,:,3].sum(1);covered=x[:,:,4].sum(1);setsz=x[:,:,5].sum(1);den=5*n
      full=err/den;e80=selerr/sel;risk=1-e80/full;abst=1-selerr/err;cov=covered/den;posden=5*np.sum(y==1,axis=1);negden=5*np.sum(y==0,axis=1);poscov=np.where(posden>0,(x[:,:,4]*(y==1)).sum(1)/posden,np.nan);negcov=np.where(negden>0,(x[:,:,4]*(y==0)).sum(1)/negden,np.nan);mss=setsz/den
      for key,arr in [('error_rate_full',full),('error_rate_80',e80),('risk_reduction_80',risk),('errors_abstained_fraction_80',abst),('conformal90_coverage',cov),('conformal90_positive_coverage',poscov),('conformal90_negative_coverage',negcov),('conformal90_mean_set_size',mss)]: vals[key].extend(np.asarray(arr,float).tolist())
    return {'replicates':reps,'seed':seed,'unit':'unique peptide row_index; all five seed predictions retained; uncertainty/conformal decisions fixed before resampling','metrics':{k:ci(v) for k,v in vals.items()}}

def run(root:Path)->None:
    audit=u.read_json(u.require(root/u.AUDIT_REL/'ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_AUDIT.json'))
    if audit.get('status')!='PASS' or audit.get('protected_benchmark_accessed') is not False: raise u.UncertaintyError('Uncertainty audit not a clean PASS')
    fold=pd.read_csv(root/u.RESULT_REL/'TABLE_UNCERTAINTY_FOLD_SUMMARY.csv');sel=pd.read_csv(root/u.RESULT_REL/'TABLE_SELECTIVE_COVERAGE_METRICS.csv');conf=pd.read_csv(root/u.RESULT_REL/'TABLE_CONFORMAL_DIAGNOSTIC.csv');seeddf=pd.read_csv(root/u.RESULT_REL/'TABLE_UNCERTAINTY_SEED_SUMMARY.csv');pred=pd.read_csv(root/u.RESULT_REL/'UNCERTAINTY_OOF_PREDICTIONS.csv')
    rep=root/u.REPORT_REL;rep.mkdir(parents=True,exist_ok=True);boot=clustered_bootstrap(pred,5000,20260829);u.atomic_json(rep/'UNCERTAINTY_CLUSTER_BOOTSTRAP.json',boot)
    prim=[]
    for cov,g in sel.groupby('retention_target',sort=False): prim.append({'retention_target':float(cov),'mean_error_rate':float(g.error_rate.mean()),'sd_error_rate':float(g.error_rate.std(ddof=1)),'mean_target_mcc':float(g.target_mcc.mean()),'sd_target_mcc':float(g.target_mcc.std(ddof=1)),'mean_positive_retention':float(g.positive_retention.mean()),'mean_negative_retention':float(g.negative_retention.mean()),'mean_errors_abstained_fraction':float(g.errors_abstained_fraction.mean())})
    primary=pd.DataFrame(prim).sort_values('retention_target',ascending=False);u.atomic_csv(rep/'TABLE_UNCERTAINTY_PRIMARY_SUMMARY.csv',primary);u.atomic_csv(rep/'TABLE_UNCERTAINTY_FOLD_SUMMARY.csv',fold);u.atomic_csv(rep/'TABLE_SELECTIVE_COVERAGE_METRICS.csv',sel);u.atomic_csv(rep/'TABLE_CONFORMAL_DIAGNOSTIC.csv',conf);u.atomic_csv(rep/'TABLE_UNCERTAINTY_SEED_SUMMARY.csv',seeddf)
    # Risk-coverage.
    x=primary.retention_target.to_numpy(float);plt.figure(figsize=(7.8,5.8));plt.errorbar(x,primary.mean_error_rate,yerr=primary.sd_error_rate,marker='o');plt.gca().invert_xaxis();plt.xlabel('Retained fraction');plt.ylabel('Mean held-out error rate');plt.title('Selective risk–coverage for frozen T4+D1');savefig(rep/'FIG_UNCERTAINTY_RISK_COVERAGE')
    # Target MCC vs coverage.
    plt.figure(figsize=(7.8,5.8));plt.errorbar(x,primary.mean_target_mcc,yerr=primary.sd_target_mcc,marker='o');plt.gca().invert_xaxis();plt.xlabel('Retained fraction');plt.ylabel('Mean target-prior MCC on retained subset');plt.title('Decision quality across selective coverage');savefig(rep/'FIG_UNCERTAINTY_TARGET_MCC_COVERAGE')
    # Error-detection AUROC.
    plt.figure(figsize=(8.2,5.6));xx=np.arange(len(fold));plt.axhline(.5,linestyle='--');plt.scatter(xx,fold.error_detection_auroc);plt.xlabel('Outer evaluation (25 folds)');plt.ylabel('AUROC for identifying D1 errors');plt.title('Uncertainty discrimination across repeated folds');savefig(rep/'FIG_UNCERTAINTY_ERROR_DETECTION_AUROC')
    # Conformal coverage.
    csum=conf.groupby('nominal_coverage',sort=True).agg(empirical=('empirical_coverage','mean'),positive=('positive_coverage','mean'),negative=('negative_coverage','mean')).reset_index();plt.figure(figsize=(7.8,5.8));plt.plot(csum.nominal_coverage,csum.empirical,marker='o',label='Overall');plt.plot(csum.nominal_coverage,csum.positive,marker='o',label='Positive class');plt.plot(csum.nominal_coverage,csum.negative,marker='o',label='Negative class');plt.plot([.88,.97],[.88,.97],linestyle='--',label='Nominal');plt.xlabel('Nominal coverage');plt.ylabel('Mean empirical held-out coverage');plt.title('Cross-fitted Mondrian empirical coverage diagnostic');plt.legend();savefig(rep/'FIG_CONFORMAL_EMPIRICAL_COVERAGE')
    # Set composition.
    comp=conf.groupby('nominal_coverage').agg(singleton=('singleton_rate','mean'),ambiguous=('ambiguous_rate','mean'),empty=('empty_rate','mean')).reset_index();w=.22;xx=np.arange(len(comp));plt.figure(figsize=(7.8,5.8));plt.bar(xx-w,comp.singleton,width=w,label='Singleton');plt.bar(xx,comp.ambiguous,width=w,label='Ambiguous {0,1}');plt.bar(xx+w,comp.empty,width=w,label='Empty');plt.xticks(xx,[f"{v:.0%}" for v in comp.nominal_coverage]);plt.xlabel('Nominal coverage');plt.ylabel('Mean fraction of predictions');plt.title('Mondrian prediction-set composition');plt.legend();savefig(rep/'FIG_CONFORMAL_SET_COMPOSITION')
    # Margin distribution.
    correct=pred.loc[pred.error==0,'confidence_logit_margin'].to_numpy(float);wrong=pred.loc[pred.error==1,'confidence_logit_margin'].to_numpy(float);plt.figure(figsize=(7.8,5.8));plt.boxplot([correct,wrong],tick_labels=['Correct','Error'],showfliers=False);plt.ylabel('|logit(p) − logit(D1 threshold)|');plt.title('Frozen decision-margin confidence by outcome');savefig(rep/'FIG_UNCERTAINTY_MARGIN_BY_CORRECTNESS')
    closure={'stage':u.STAGE,'scope':'five-seed frozen T4+D1 selective uncertainty + cross-fitted Mondrian empirical diagnostic','performance_anchor':'T4 + D1','selective_uncertainty_decision':audit['selective_uncertainty_decision'],'conformal_claim_guardrail':audit['conformal_claim_guardrail'],'bootstrap':boot,'new_model_training_performed':False,'protected_benchmark_accessed':False};u.atomic_json(rep/'UNCERTAINTY_Q1_CLOSURE.json',closure)
    assets=[]
    for p in sorted(rep.iterdir()):
      if p.name=='Q1_ASSET_MANIFEST.json' or not p.is_file():continue
      assets.append({'file':p.name,'bytes':p.stat().st_size,'sha256':u.sha256_file(p)})
    manifest={'stage':u.STAGE,'status':'PASS','asset_count':len(assets),'assets':assets,'figures':'PNG 600 DPI + vector PDF + SVG','conformal_claim':'empirical cross-fitted development diagnostic only','protected_benchmark_accessed':False};u.atomic_json(rep/'Q1_ASSET_MANIFEST.json',manifest)
    print('ATTEMPT5 FINAL ANCHOR UNCERTAINTY Q1 ASSETS: PASS')
    print(f'Assets   : {len(assets)}')
    print('Figures  : PNG 600 DPI + vector PDF + SVG')
    print(f"Selective decision : {audit['selective_uncertainty_decision']}")
    print('Conformal claim     : EMPIRICAL DEVELOPMENT DIAGNOSTIC ONLY')
    print('Protected benchmark : NOT ACCESSED')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=u.ROOT_DEFAULT);a=ap.parse_args();run(a.root.expanduser().resolve())
if __name__=='__main__':main()
