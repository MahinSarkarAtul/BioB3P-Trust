#!/usr/bin/env python3
"""BioB3P-Trust — Stage 4C Q1-grade development tables and figures v1.0.

Generates editable CSV/LaTeX tables plus vector PDF and 600-dpi PNG figures.
All figure text and numeric annotations are bold/readable. No protected-test data are used.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score

ROOT_DEFAULT=Path.home()/"BioB3P_Trust"; SEEDS=[101,202,303]; N=7121
LABELS={"T4":"T4 · TabPFN-2.6 MI700", "M0":"M0 · V3 default MI700 scaled", "M1":"M1 · V3 default MI700 unscaled", "M2":"M2 · V3 binary MI700 unscaled", "M3":"M3 · V3 binary STAB-MI700 unscaled"}
METRIC_DIRECTION={"mcc":"up","auprc":"up","auroc":"up","balanced_accuracy":"up","sensitivity":"up","specificity":"up","precision":"up","npv":"up","f1":"up","accuracy":"up","brier":"down"}

def sha256_file(p:Path):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def canonical_hash(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
def t_ci(x):
 x=np.asarray(x,float); x=x[np.isfinite(x)]
 if len(x)<2:return np.nan,np.nan
 h=student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x)); return x.mean()-h,x.mean()+h
def ensure_lock(root):
 p=root/'locks/stage4c_tabpfn3_modern_v1/STAGE4C_TABPFN3_MODERN_EXECUTION_LOCK_v1.0.json'; o=json.loads(p.read_text()); r=o['execution_lock_sha256']; t=dict(o); t.pop('execution_lock_sha256',None)
 if r!=canonical_hash(t):raise RuntimeError('Stage4C lock self-hash mismatch')
 return o

def setup_fonts():
 plt.rcParams.update({'font.size':11,'font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold','axes.titlesize':13,'axes.labelsize':12,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':9,'figure.dpi':160,'savefig.dpi':600,'pdf.fonttype':42,'ps.fonttype':42})
def bold_ticks(ax):
 for lab in list(ax.get_xticklabels())+list(ax.get_yticklabels()): lab.set_fontweight('bold')
def save(fig,outbase:Path):
 fig.tight_layout(); fig.savefig(outbase.with_suffix('.pdf'),bbox_inches='tight'); fig.savefig(outbase.with_suffix('.svg'),bbox_inches='tight'); fig.savefig(outbase.with_suffix('.png'),dpi=600,bbox_inches='tight'); plt.close(fig)
def forest(df,metric,out,title,xlabel):
 order=['T4','M0','M1','M2','M3']; d=df.set_index('branch').loc[order].reset_index(); y=np.arange(len(d)); means=d[f'{metric}_mean'].to_numpy(float); lo=d[f'{metric}_ci95_low'].to_numpy(float); hi=d[f'{metric}_ci95_high'].to_numpy(float)
 fig,ax=plt.subplots(figsize=(9.2,4.8)); ax.errorbar(means,y,xerr=np.vstack([means-lo,hi-means]),fmt='o',capsize=5,linewidth=1.8,markersize=7); ax.set_yticks(y,labels=[LABELS[x] for x in d.branch]); ax.invert_yaxis(); ax.set_xlabel(xlabel,fontweight='bold'); ax.set_title(title,fontweight='bold'); ax.grid(axis='x',alpha=.25)
 for yi,m in zip(y,means): ax.annotate(f'{m:.4f}',(m,yi),xytext=(8,0),textcoords='offset points',va='center',fontweight='bold',fontsize=9)
 bold_ticks(ax); save(fig,out)
def latex_bold_best(df,metrics,path):
 d=df.copy(); formatted=d.copy()
 for m in metrics:
  vals=pd.to_numeric(d[m],errors='coerce'); best=vals.min() if METRIC_DIRECTION.get(m.replace('_mean',''),'up')=='down' else vals.max()
  formatted[m]=[f"\\textbf{{{v:.4f}}}" if np.isfinite(v) and np.isclose(v,best,atol=1e-12) else (f"{v:.4f}" if np.isfinite(v) else '--') for v in vals]
 path.write_text(formatted.to_latex(index=False,escape=False)+"\n")

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT_DEFAULT); a=ap.parse_args(); root=a.root.expanduser().resolve(); lock=ensure_lock(root)
 res=root/'results/stage4c_tabpfn3_modern_v1'; audit=root/'audits/stage4c_tabpfn3_modern_v1'; rep=root/'reports/stage4c_tabpfn3_modern_v1'; figs=rep/'figures_600dpi'; tabs=rep/'tables'; figs.mkdir(parents=True,exist_ok=True); tabs.mkdir(parents=True,exist_ok=True)
 integ=json.loads((audit/'STAGE4C_INTEGRITY_REPORT.json').read_text())
 if integ.get('status')!='PASS':raise RuntimeError('Stage4C is not full PASS; do not create final Stage4C report yet')
 metrics=pd.read_csv(res/'STAGE4C_OUTER_METRICS.csv'); oof=pd.read_csv(res/'STAGE4C_OOF_PREDICTIONS.csv'); summary=pd.read_csv(res/'TABLE_STAGE4C_NESTED_SUMMARY.csv'); paired=pd.read_csv(res/'TABLE_STAGE4C_PAIRED_VS_T4.csv'); freq=pd.read_csv(res/'TABLE_STAGE4C_FEATURE_FREQUENCY.csv'); overlap=pd.read_csv(res/'TABLE_STAGE4C_MI_VS_STABMI_OVERLAP.csv')
 if len(metrics)!=60 or len(oof)!=N*3*4:raise RuntimeError('Stage4C report input count mismatch')
 # Build T4 same-seed 15-fold reference summary for fair screening comparison.
 t4all=pd.read_csv(root/'results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv'); t4=t4all[t4all.seed.astype(int).isin(SEEDS)].copy(); row={'branch':'T4','checkpoint':'v2.6','selector':'MI700','model_input':'scaled','outer_fold_evaluations':len(t4)}
 for m in ['mcc','auprc','auroc','balanced_accuracy','sensitivity','specificity','precision','npv','f1','accuracy','brier']:
  x=t4[m].to_numpy(float); lo,hi=t_ci(x); row[f'{m}_mean']=x.mean(); row[f'{m}_sd']=x.std(ddof=1); row[f'{m}_ci95_low']=lo; row[f'{m}_ci95_high']=hi
 row['threshold_mean']=t4.threshold.mean(); row['threshold_sd']=t4.threshold.std(ddof=1); row['peak_cuda_allocated_mib_max']=np.nan; row['elapsed_seconds_mean']=np.nan
 q1=pd.concat([pd.DataFrame([row]),summary],ignore_index=True)
 q1['display_model']=q1.branch.map(LABELS); q1.to_csv(tabs/'TABLE_STAGE4C_Q1_PRIMARY_DEVELOPMENT.csv',index=False)
 cols=['display_model','mcc_mean','mcc_sd','auprc_mean','auprc_sd','auroc_mean','auroc_sd','balanced_accuracy_mean','sensitivity_mean','specificity_mean','precision_mean','f1_mean','brier_mean']
 latex_bold_best(q1[cols].rename(columns={'display_model':'Model'}),[c for c in cols if c.endswith('_mean')],tabs/'TABLE_STAGE4C_Q1_PRIMARY_DEVELOPMENT.tex')
 paired.to_csv(tabs/'TABLE_STAGE4C_PAIRED_DELTAS_VS_T4.csv',index=False); paired.to_latex(tabs/'TABLE_STAGE4C_PAIRED_DELTAS_VS_T4.tex',index=False,float_format='%.4f')
 # branch design table
 design=pd.DataFrame(lock['branches']); design.to_csv(tabs/'TABLE_STAGE4C_BRANCH_DESIGN.csv',index=False); design.to_latex(tabs/'TABLE_STAGE4C_BRANCH_DESIGN.tex',index=False)
 # seed summary
 seedrows=[]
 for (bid,seed),g in metrics.groupby(['branch','seed']):
  r={'branch':bid,'seed':seed};
  for m in ['mcc','auprc','auroc','sensitivity','specificity','brier']:r[m]=g[m].mean()
  seedrows.append(r)
 seeddf=pd.DataFrame(seedrows); seeddf.to_csv(tabs/'TABLE_STAGE4C_SEED_LEVEL_DEVELOPMENT.csv',index=False); seeddf.to_latex(tabs/'TABLE_STAGE4C_SEED_LEVEL_DEVELOPMENT.tex',index=False,float_format='%.4f')
 # feature stability concise
 if len(freq):
  stab=[]
  for bid,g in freq.groupby('branch'):
   stab.append({'branch':bid,'unique_features_ever_selected':len(g),'selected_all_15_folds':int((g.outer_folds_selected==15).sum()),'selected_ge_12_of_15':int((g.outer_folds_selected>=12).sum()),'RichRep_selected_all_15':int(((g.outer_folds_selected==15)&(g.feature_family=='RichRep')).sum()),'ESM2_selected_all_15':int(((g.outer_folds_selected==15)&(g.feature_family=='ESM2')).sum())})
  pd.DataFrame(stab).to_csv(tabs/'TABLE_STAGE4C_FEATURE_STABILITY_SUMMARY.csv',index=False)
 # winner summary json
 winner=str(summary.sort_values(['mcc_mean','auprc_mean','auroc_mean','mcc_sd','branch'],ascending=[False,False,False,True,True]).iloc[0].branch)
 report={'stage':'4C','status':'PASS','screen_winner_by_locked_rule':winner,'protected_test_loaded':False,'tables_dir':str(tabs),'figures_dir':str(figs),'figure_standard':{'vector':'PDF + SVG','raster':'PNG 600 dpi','bold_text':True}}
 (rep/'STAGE4C_Q1_REPORT_MANIFEST.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
 setup_fonts()
 forest(q1,'mcc',figs/'FIG_STAGE4C_01_MCC_FOREST','Stage 4C development MCC (15 outer folds)','MCC')
 forest(q1,'auprc',figs/'FIG_STAGE4C_02_AUPRC_FOREST','Stage 4C development AUPRC (15 outer folds)','AUPRC')
 forest(q1,'auroc',figs/'FIG_STAGE4C_03_AUROC_FOREST','Stage 4C development AUROC (15 outer folds)','AUROC')
 # Sensitivity-specificity tradeoff
 fig,ax=plt.subplots(figsize=(7.5,6));
 for _,r in q1.iterrows(): ax.scatter(r.sensitivity_mean,r.specificity_mean,s=75); ax.annotate(r.branch,(r.sensitivity_mean,r.specificity_mean),xytext=(6,5),textcoords='offset points',fontweight='bold')
 ax.set_xlabel('Sensitivity',fontweight='bold'); ax.set_ylabel('Specificity',fontweight='bold'); ax.set_title('Development sensitivity–specificity operating profile',fontweight='bold'); ax.grid(alpha=.25); bold_ticks(ax); save(fig,figs/'FIG_STAGE4C_04_SENSITIVITY_SPECIFICITY')
 # Threshold boxplot
 order=['M0','M1','M2','M3']; data=[metrics.loc[metrics.branch==b,'threshold'].to_numpy(float) for b in order]; fig,ax=plt.subplots(figsize=(8.5,5)); ax.boxplot(data,tick_labels=order,showmeans=True); ax.set_ylabel('Inner-OOF MCC-selected threshold',fontweight='bold'); ax.set_title('Threshold stability across outer folds',fontweight='bold'); bold_ticks(ax); save(fig,figs/'FIG_STAGE4C_05_THRESHOLD_STABILITY')
 # VRAM peak
 v=summary.set_index('branch').loc[order]; fig,ax=plt.subplots(figsize=(8.5,5)); bars=ax.bar(order,v.peak_cuda_allocated_mib_max/1024); ax.set_ylabel('Peak allocated CUDA memory (GiB)',fontweight='bold'); ax.set_title('Stage 4C GPU-memory profile',fontweight='bold');
 for bar,val in zip(bars,v.peak_cuda_allocated_mib_max/1024): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{val:.2f}',ha='center',va='bottom',fontweight='bold'); bold_ticks(ax); save(fig,figs/'FIG_STAGE4C_06_VRAM_PEAK')
 # Runtime
 fig,ax=plt.subplots(figsize=(8.5,5)); bars=ax.bar(order,v.elapsed_seconds_mean/60); ax.set_ylabel('Mean branch/fold time (min)',fontweight='bold'); ax.set_title('Stage 4C computational cost',fontweight='bold');
 for bar,val in zip(bars,v.elapsed_seconds_mean/60): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{val:.1f}',ha='center',va='bottom',fontweight='bold'); bold_ticks(ax); save(fig,figs/'FIG_STAGE4C_07_RUNTIME')
 # MI vs STABMI overlap
 if len(overlap):
  fig,ax=plt.subplots(figsize=(8.5,5)); x=np.arange(1,len(overlap)+1); ax.scatter(x,overlap.jaccard,s=55); ax.axhline(overlap.jaccard.mean(),linestyle='--',linewidth=1.5); ax.set_xlabel('Paired outer fold (1–15)',fontweight='bold'); ax.set_ylabel('M2 vs M3 selected-feature Jaccard',fontweight='bold'); ax.set_title('MI700 vs Stability-MI700 selection overlap',fontweight='bold'); ax.text(.98,.05,f'Mean = {overlap.jaccard.mean():.3f}',transform=ax.transAxes,ha='right',fontweight='bold'); bold_ticks(ax); save(fig,figs/'FIG_STAGE4C_08_MI_STABMI_JACCARD')
 # seed-averaged OOF curves, same three seeds for T4 and each modern branch
 t4o=pd.read_csv(root/'results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv'); t4o=t4o[t4o.seed.astype(int).isin(SEEDS)].copy(); curves={'T4':t4o}
 for bid in order:curves[bid]=oof[oof.branch==bid].copy()
 fig,ax=plt.subplots(figsize=(7,6))
 for bid,g in curves.items():
  av=g.groupby(['row_index','label'],as_index=False).probability.mean(); fpr,tpr,_=roc_curve(av.label,av.probability); auc=roc_auc_score(av.label,av.probability); ax.plot(fpr,tpr,linewidth=1.8,label=f'{bid} AUROC={auc:.4f}')
 ax.plot([0,1],[0,1],linestyle='--',linewidth=1); ax.set_xlabel('False-positive rate',fontweight='bold'); ax.set_ylabel('True-positive rate',fontweight='bold'); ax.set_title('Seed-averaged development OOF ROC',fontweight='bold'); leg=ax.legend(); [t.set_fontweight('bold') for t in leg.get_texts()]; bold_ticks(ax); save(fig,figs/'FIG_STAGE4C_09_OOF_ROC')
 fig,ax=plt.subplots(figsize=(7,6))
 for bid,g in curves.items():
  av=g.groupby(['row_index','label'],as_index=False).probability.mean(); pre,rec,_=precision_recall_curve(av.label,av.probability); ap=average_precision_score(av.label,av.probability); ax.plot(rec,pre,linewidth=1.8,label=f'{bid} AUPRC={ap:.4f}')
 ax.axhline(341/7121,linestyle='--',linewidth=1); ax.set_xlabel('Recall',fontweight='bold'); ax.set_ylabel('Precision',fontweight='bold'); ax.set_title('Seed-averaged development OOF precision–recall',fontweight='bold'); leg=ax.legend(); [t.set_fontweight('bold') for t in leg.get_texts()]; bold_ticks(ax); save(fig,figs/'FIG_STAGE4C_10_OOF_PRECISION_RECALL')
 # write checksums of report products
 items=[]
 for p in sorted(rep.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS_REPORT.txt':items.append(f'{sha256_file(p)}  {p.relative_to(root)}')
 (rep/'SHA256SUMS_REPORT.txt').write_text('\n'.join(items)+'\n')
 print('='*112); print('STAGE 4C Q1 TABLES / FIGURES: PASS'); print('='*112); print(f'Winner by locked rule : {winner}'); print(f'Tables                : {tabs}'); print(f'Figures               : {figs}'); print('Figure formats         : PDF/SVG vector + PNG 600 dpi'); print('Typography             : bold labels/ticks/annotations'); print('Protected test         : NOT LOADED')
 return 0
if __name__=='__main__':raise SystemExit(main())
