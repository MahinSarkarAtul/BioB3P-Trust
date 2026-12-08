#!/usr/bin/env python3
"""Final development-only RAIC statistical closure after all 25 folds complete."""
from __future__ import annotations
import argparse, math
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import attempt5_raic_common_v1 as R

FOLD_TABLE=R.REPORT_REL/'ATTEMPT5_RAIC_ALL25_FOLD_METRICS.csv'
OOF_TABLE=R.RESULT_REL/'RAIC_ALL25_OOF_PREDICTIONS.csv'
SEED_TABLE=R.REPORT_REL/'TABLE_RAIC_SEED_LEVEL.csv'
SUPPORT_TABLE=R.REPORT_REL/'TABLE_RAIC_SUPPORT_STRATA.csv'
BOOT_TABLE=R.REPORT_REL/'TABLE_RAIC_BOOTSTRAP_R2_VS_T4.csv'
SUMMARY=R.FINAL_Q1_REL

ARMS={
 'T4':('t4_probability','t4_prediction'),
 'RANDOM':('random_balanced_probability','random_balanced_prediction'),
 'R1':('r1_local_probability','r1_prediction'),
 'R2':('r2_fusion_probability','r2_prediction'),
 'DISTPFN':('t4_distpfn_probability','distpfn_prediction'),
}


def target_mcc_from_pred(y,pred):
    y=np.asarray(y,int); pred=np.asarray(pred,int)
    tp=int(np.sum((y==1)&(pred==1))); fn=int(np.sum((y==1)&(pred==0)))
    tn=int(np.sum((y==0)&(pred==0))); fp=int(np.sum((y==0)&(pred==1)))
    se=tp/(tp+fn) if tp+fn else 0.; sp=tn/(tn+fp) if tn+fp else 0.
    return float(_target_mcc(se,sp)),se,sp,tp,fn,tn,fp


def _target_mcc(se,sp,pi=R.TARGET_PRIOR):
    tp=pi*se; fn=pi*(1-se); tn=(1-pi)*sp; fp=(1-pi)*(1-sp)
    den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return (tp*tn-fp*fn)/den if den else 0.


def metric_row(df,arm):
    pcol,hcol=ARMS[arm]; y=df.label.to_numpy(int); p=df[pcol].to_numpy(float); h=df[hcol].to_numpy(int)
    tm,se,sp,tp,fn,tn,fp=target_mcc_from_pred(y,h)
    return {'arm':arm,'n':len(df),'target_mcc':tm,'auroc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan,'auprc':float(average_precision_score(y,p)) if np.sum(y==1)>0 else np.nan,'sensitivity':se,'specificity':sp,'balanced_accuracy':(se+sp)/2,'tp':tp,'fn':fn,'tn':tn,'fp':fp}


def support_column(s):
    for c in ['support_stratum','support_bin','support_group','similarity_stratum','stratum']:
        if c in s.columns: return c
    raise R.RAICError('Could not locate frozen S1-S4 stratum column in SIMILARITY_SUPPORT_OOF.csv; columns='+','.join(s.columns))


def clustered_bootstrap(oof):
    # Cluster = unique peptide row_index; all five repeated predictions stay together.
    rows=sorted(map(int,oof.row_index.unique())); n=len(rows)
    if n!=R.EXPECTED_ROWS: raise R.RAICError('Bootstrap unique-peptide count drift')
    idxmap={r:i for i,r in enumerate(rows)}
    y=np.empty(n,np.int8); t4_tp=np.zeros(n,int); t4_fn=np.zeros(n,int); t4_tn=np.zeros(n,int); t4_fp=np.zeros(n,int)
    r2_tp=np.zeros(n,int); r2_fn=np.zeros(n,int); r2_tn=np.zeros(n,int); r2_fp=np.zeros(n,int)
    for r,g in oof.groupby('row_index',sort=False):
        i=idxmap[int(r)]; labs=g.label.to_numpy(int)
        if len(g)!=5 or len(np.unique(labs))!=1: raise R.RAICError('Cluster bootstrap seed coverage/label failure')
        y[i]=labs[0]
        for prefix,arrs in [('t4',(t4_tp,t4_fn,t4_tn,t4_fp)),('r2',(r2_tp,r2_fn,r2_tn,r2_fp))]:
            h=g[f'{prefix}_prediction'].to_numpy(int); lab=int(labs[0]); tp,fn,tn,fp=arrs
            if lab==1: tp[i]=int(np.sum(h==1)); fn[i]=int(np.sum(h==0))
            else: tn[i]=int(np.sum(h==0)); fp[i]=int(np.sum(h==1))
    rng=np.random.default_rng(R.BOOT_SEED); delta=np.empty(R.BOOT_REPS,float)
    for b in range(R.BOOT_REPS):
        z=rng.integers(0,n,size=n)
        def m(tp,fn,tn,fp):
            TP=tp[z].sum(); FN=fn[z].sum(); TN=tn[z].sum(); FP=fp[z].sum()
            se=TP/(TP+FN) if TP+FN else 0.; sp=TN/(TN+FP) if TN+FP else 0.; return _target_mcc(se,sp)
        delta[b]=m(r2_tp,r2_fn,r2_tn,r2_fp)-m(t4_tp,t4_fn,t4_tn,t4_fp)
    lo,hi=np.quantile(delta,[.025,.975]); out=pd.DataFrame({'replicate':np.arange(1,R.BOOT_REPS+1),'delta_target_mcc_R2_minus_T4':delta})
    return out,{'mean':float(delta.mean()),'median':float(np.median(delta)),'ci95_low':float(lo),'ci95_high':float(hi),'positive_fraction':float(np.mean(delta>0)),'reps':R.BOOT_REPS,'seed':R.BOOT_SEED}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=R.ROOT_DEFAULT); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: R.pure_self_test(); print('ATTEMPT5 RAIC FINAL ANALYSIS SELF-TEST: PASS'); return 0
    root=a.root.expanduser().resolve(); protocol=R.load_protocol(root); R.require(root/R.AUDIT_REL/'ATTEMPT5_RAIC_FULL_EXECUTION_v1.0.json','full execution audit')
    bio,b,env,ckpt=R.load_bio(root); oof=pd.read_csv(R.require(root/OOF_TABLE,'all-25 OOF'))
    if len(oof)!=R.EXPECTED_ROWS*5 or oof.duplicated(['seed','row_index']).any() or set(oof.seed.astype(int))!=set(R.SEEDS): raise R.RAICError('OOF closure integrity failure')
    man=b.manifest.set_index('row_index')
    for r in oof.itertuples(index=False):
        if int(r.label)!=int(b.y[int(r.row_index)]) or str(r.row_id)!=str(man.loc[int(r.row_index),'row_id']): raise R.RAICError('OOF identity/label mismatch')

    # Seed-level pooled paired outcomes.
    srows=[]
    for seed,g in oof.groupby('seed',sort=True):
        rr={'seed':int(seed)}
        for arm in ['T4','RANDOM','R1','R2','DISTPFN']:
            m=metric_row(g,arm)
            for k,v in m.items():
                if k not in ('arm','n'): rr[f'{arm}_{k}']=v
        srows.append(rr)
    seeddf=pd.DataFrame(srows); R.atomic_csv(root/SEED_TABLE,seeddf)

    # Existing frozen support strata are merged; RAIC does not redefine them.
    s=pd.read_csv(R.require(root/R.SUPPORT_REL,'frozen support OOF'))
    if len(s)!=len(oof) or s.duplicated(['seed','row_index']).any(): raise R.RAICError('Support OOF integrity failure')
    scol=support_column(s)
    keep=['seed','row_index',scol]
    if 'support_similarity' in s.columns: keep.append('support_similarity')
    merged=oof.merge(s[keep],on=['seed','row_index'],how='left',validate='one_to_one')
    if merged[scol].isna().any(): raise R.RAICError('Support merge incomplete')
    sup=[]
    for stratum,g in merged.groupby(scol,sort=True):
        for arm in ['T4','RANDOM','R1','R2']:
            m=metric_row(g,arm); m['support_stratum']=str(stratum); sup.append(m)
    supdf=pd.DataFrame(sup); R.atomic_csv(root/SUPPORT_TABLE,supdf)

    boot,boot_summary=clustered_bootstrap(oof); R.atomic_csv(root/BOOT_TABLE,boot)
    folddf=pd.read_csv(R.require(root/FOLD_TABLE,'25-fold metric table'))

    # Locked mechanistic/promotion checks.
    d_rel_mcc=folddf['R1_BALANCED_NEAREST_D1__target_mcc']-folddf['C_BALANCED_RANDOM_D1__target_mcc']
    d_rel_ap=folddf['R1_BALANCED_NEAREST_D1__auprc']-folddf['C_BALANCED_RANDOM_D1__auprc']
    d_fus_ap=folddf['R2_FUSION_D1__auprc']-folddf['T4_D1__auprc']
    d_fus_auc=folddf['R2_FUSION_D1__auroc']-folddf['T4_D1__auroc']
    seed_rel=seeddf.R1_target_mcc-seeddf.RANDOM_target_mcc; seed_fus=seeddf.R2_target_mcc-seeddf.T4_target_mcc

    low_names=[x for x in map(str,merged[scol].unique()) if x.startswith('S1') or x.startswith('S2')]
    if not low_names: raise R.RAICError('No S1/S2 support strata found')
    low=merged[merged[scol].astype(str).isin(low_names)]
    low_t4=metric_row(low,'T4'); low_r2=metric_row(low,'R2')
    low_delta_tmcc=float(low_r2['target_mcc']-low_t4['target_mcc']); low_delta_sens=float(low_r2['sensitivity']-low_t4['sensitivity'])

    retrieval_pass=bool(d_rel_mcc.mean()>0 and d_rel_ap.mean()>0 and int(np.sum(seed_rel>0))>=4)
    fusion_core_pass=bool(boot_summary['ci95_low']>0 and int(np.sum(seed_fus>0))>=4 and d_fus_ap.mean()>=-0.002 and d_fus_auc.mean()>=-0.002)
    support_pass=bool(low_delta_tmcc>0)
    if not retrieval_pass: decision='RAIC_RETRIEVAL_RELEVANCE_NOT_SUPPORTED_DO_NOT_PROMOTE'
    elif not fusion_core_pass: decision='RAIC_LOCAL_RETRIEVAL_SIGNAL_ONLY_FUSION_NOT_PROMOTED'
    elif not support_pass: decision='RAIC_GLOBAL_GAIN_NOT_LOW_SUPPORT_RESCUE_DO_NOT_MAKE_SUPPORT_CLAIM'
    else: decision='RAIC_DEVELOPMENT_CANDIDATE_SUPPORTED_REQUIRES_HOMOLOGY_SENSITIVITY_AND_NEW_UNTOUCHED_EVALUATION_FOR_CORE_PREDICTOR'

    summary={
      'stage':R.STAGE,'version':R.VERSION,'status':'PASS','completed_local':datetime.now().astimezone().isoformat(timespec='seconds'),'protocol_lock_payload_sha256':protocol['lock_payload_sha256'],'technical_amendment_payload_sha256':protocol.get('technical_amendment_payload_sha256'),'technical_amendment_version':protocol.get('technical_amendment_version'),'scientific_batch_size':R.SCIENTIFIC_BATCH_SIZE,'protected_benchmark_accessed':False,
      'records':int(len(oof)),'unique_peptides':int(oof.row_index.nunique()),'seeds':R.SEEDS,
      'retrieval_relevance':{'mean_fold_delta_target_mcc_R1_minus_RANDOM':float(d_rel_mcc.mean()),'mean_fold_delta_auprc_R1_minus_RANDOM':float(d_rel_ap.mean()),'seed_wins_target_mcc':int(np.sum(seed_rel>0)),'pass':retrieval_pass},
      'fusion_vs_T4':{'bootstrap_delta_target_mcc':boot_summary,'seed_wins_target_mcc':int(np.sum(seed_fus>0)),'mean_fold_delta_auprc':float(d_fus_ap.mean()),'mean_fold_delta_auroc':float(d_fus_auc.mean()),'pass':fusion_core_pass},
      'low_support_S1_S2':{'strata':low_names,'delta_target_mcc_R2_minus_T4':low_delta_tmcc,'delta_sensitivity_R2_minus_T4':low_delta_sens,'pass':support_pass},
      'distpfn_guardrail':'DistPFN is reported as a cheap prior-effect diagnostic only; it does not replace frozen D1 or promote RAIC.',
      'homology_guardrail':'Normalized edit similarity in fold retrieval files is NOT sequence identity. A high-similarity-neighbor exclusion / appropriate homology sensitivity remains required before a strong retrieval-generalization claim.',
      'evaluation_guardrail':'This is post-protected development-only evidence. The already-opened 85+85 cannot become a fresh RAIC test. A genuinely new untouched evaluation panel is required if RAIC is promoted as a new core predictor.',
      'decision':decision,
      'artifact_sha256':{str(SEED_TABLE):R.sha256_file(root/SEED_TABLE),str(SUPPORT_TABLE):R.sha256_file(root/SUPPORT_TABLE),str(BOOT_TABLE):R.sha256_file(root/BOOT_TABLE),str(OOF_TABLE):R.sha256_file(root/OOF_TABLE),str(FOLD_TABLE):R.sha256_file(root/FOLD_TABLE)},
    }
    summary['summary_payload_sha256']=R.canonical_hash(summary); R.atomic_json(root/SUMMARY,summary)
    print('='*100); print('ATTEMPT5 RAIC FINAL DEVELOPMENT ANALYSIS: PASS'); print('Decision:',decision); print('R1 vs RANDOM mean Δ target-MCC:',summary['retrieval_relevance']['mean_fold_delta_target_mcc_R1_minus_RANDOM']); print('R2 vs T4 bootstrap Δ target-MCC 95% CI:',boot_summary['ci95_low'],boot_summary['ci95_high']); print('R2 vs T4 low-support Δ target-MCC:',low_delta_tmcc); print('Protected 85+85 accessed: FALSE'); return 0
if __name__=='__main__': raise SystemExit(main())
