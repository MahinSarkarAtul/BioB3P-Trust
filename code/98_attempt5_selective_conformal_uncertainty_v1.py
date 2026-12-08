#!/usr/bin/env python3
from __future__ import annotations
import argparse,datetime,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import StratifiedKFold
import attempt5_uncertainty_common_v1 as u

def safe_error_detection(error,uncertainty):
    e=np.asarray(error,np.int8);s=np.asarray(uncertainty,float)
    if len(np.unique(e))<2:return float('nan'),float('nan')
    return float(roc_auc_score(e,s)),float(average_precision_score(e,s))

def subset_row(seed,fold,cov,yy,pred,conf,ri,selected,total_pos,total_neg):
    m=u.decision_metrics(yy[selected],pred[selected]);err=(pred!=yy);sel_err=int(err[selected].sum());all_err=int(err.sum())
    fp_all=int(np.sum((pred==1)&(yy==0)));fn_all=int(np.sum((pred==0)&(yy==1)));fp_sel=int(np.sum((pred[selected]==1)&(yy[selected]==0)));fn_sel=int(np.sum((pred[selected]==0)&(yy[selected]==1)))
    return {'seed':seed,'outer_fold':fold,'retention_target':cov,'retained_n':int(selected.sum()),'retained_fraction':float(selected.mean()),'positive_retention':float(np.sum(selected&(yy==1))/total_pos),'negative_retention':float(np.sum(selected&(yy==0))/total_neg),'error_rate':float(sel_err/max(1,selected.sum())),'errors_retained':sel_err,'errors_total':all_err,'errors_abstained_fraction':float((all_err-sel_err)/all_err) if all_err else 0.0,'fp_abstained_fraction':float((fp_all-fp_sel)/fp_all) if fp_all else 0.0,'fn_abstained_fraction':float((fn_all-fn_sel)/fn_all) if fn_all else 0.0,**m}

def run(root:Path)->None:
    lock=u.read_json(u.require(root/u.LOCK_REL));lock_hash=u.verify_self_hash(lock,'lock_payload_sha256');parents=u.load_parent_chain(root,verify_states=True);oof,y,row_ids=u.load_t4_oof(root)
    fold_rows=[];sel_rows=[];conf_rows=[];pred_rows=[]
    for seed in u.SEEDS:
      splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
      for fold,(tr,va) in enumerate(splits,start=1):
        exact,inner=u.exact_d1_threshold(root,parents['d1_lock'],y,seed,fold,tr)
        g=oof[(oof.seed.astype(int)==seed)&(oof.outer_fold.astype(int)==fold)].copy().sort_values('row_index')
        ri=g.row_index.to_numpy(np.int64);yy=g.label.to_numpy(np.int8);raw=g.probability.to_numpy(float)
        if ri.tolist()!=sorted(map(int,va.tolist())): raise u.UncertaintyError('Outer split mismatch')
        pred=(raw>=exact).astype(np.int8);err=(pred!=yy).astype(np.int8);conf=u.confidence_margin(raw,exact);unc=-conf
        ed_auc,ed_ap=safe_error_detection(err,unc);ar=u.aurc(err,conf,ri);overall_err=float(err.mean())
        lowk=max(1,int(math.ceil(.20*len(yy))));low_sel=u.deterministic_topk(-conf,ri,lowk);low_err=float(err[low_sel].mean());enrich=float(low_err/overall_err) if overall_err>0 else float('nan')
        foldrow={'seed':seed,'outer_fold':fold,'D1_threshold_full_precision':exact,'D1_threshold_hex':float(exact).hex(),'error_rate_full':overall_err,'error_detection_auroc':ed_auc,'error_detection_auprc':ed_ap,'bottom20_uncertain_error_rate':low_err,'bottom20_uncertain_error_enrichment':enrich,**ar}
        total_pos=int((yy==1).sum());total_neg=int((yy==0).sum())
        selected80=None
        for cov in u.RETENTION_GRID:
          k=max(1,min(len(yy),int(math.ceil(cov*len(yy)))));sel=u.deterministic_topk(conf,ri,k);rrow=subset_row(seed,fold,cov,yy,pred,conf,ri,sel,total_pos,total_neg);sel_rows.append(rrow)
          if abs(cov-u.PRIMARY_RETENTION)<1e-12: selected80=sel;foldrow['error_rate_80']=rrow['error_rate'];foldrow['delta_error_rate_80_minus_full']=rrow['error_rate']-overall_err;foldrow['target_mcc_80']=rrow['target_mcc'];foldrow['positive_retention_80']=rrow['positive_retention'];foldrow['negative_retention_80']=rrow['negative_retention'];foldrow['errors_abstained_fraction_80']=rrow['errors_abstained_fraction']
        if selected80 is None: raise u.UncertaintyError('Primary 80% retention missing')
        fold_rows.append(foldrow)
        csets={}
        for alpha in u.CONFORMAL_ALPHAS:
          q0,q1=u.mondrian_thresholds(y[tr],inner,alpha);inc0,inc1=u.conformal_membership(raw,q0,q1);sz=inc0.astype(np.int8)+inc1.astype(np.int8);covered=np.where(yy==0,inc0,inc1);singleton=sz==1;single_pred=inc1.astype(np.int8)
          row={'seed':seed,'outer_fold':fold,'alpha':alpha,'nominal_coverage':1-alpha,'q0_negative_score':q0,'q1_positive_score':q1,'empirical_coverage':float(np.mean(covered)),'negative_coverage':float(np.mean(covered[yy==0])),'positive_coverage':float(np.mean(covered[yy==1])),'mean_set_size':float(np.mean(sz)),'singleton_rate':float(np.mean(singleton)),'singleton_accuracy':float(np.mean(single_pred[singleton]==yy[singleton])) if singleton.any() else float('nan'),'ambiguous_rate':float(np.mean(sz==2)),'empty_rate':float(np.mean(sz==0))}
          conf_rows.append(row);csets[alpha]=(inc0,inc1,sz,covered)
        inc0,inc1,sz,covered=csets[u.PRIMARY_ALPHA]
        inc0_95,inc1_95,sz95,cov95=csets[0.05]
        for j,idx in enumerate(ri):
          pred_rows.append({'seed':seed,'outer_fold':fold,'row_index':int(idx),'row_id':row_ids[int(idx)],'label':int(yy[j]),'raw_probability':float(raw[j]),'D1_threshold_full_precision':exact,'D1_threshold_hex':float(exact).hex(),'D1_pred_label':int(pred[j]),'error':int(err[j]),'confidence_logit_margin':float(conf[j]),'uncertainty_score':float(unc[j]),'selected_at_80pct':int(selected80[j]),'conformal90_include_0':int(inc0[j]),'conformal90_include_1':int(inc1[j]),'conformal90_set_size':int(sz[j]),'conformal90_covered':int(covered[j]),'conformal95_include_0':int(inc0_95[j]),'conformal95_include_1':int(inc1_95[j]),'conformal95_set_size':int(sz95[j]),'conformal95_covered':int(cov95[j])})
        print(f"PASS seed={seed} fold={fold} | ErrAUROC={ed_auc:.4f} AURC={ar['aurc']:.4f} | ΔErr@80={foldrow['delta_error_rate_80_minus_full']:+.4f}")
    fold_df=pd.DataFrame(fold_rows).sort_values(['seed','outer_fold']).reset_index(drop=True);sel_df=pd.DataFrame(sel_rows).sort_values(['seed','outer_fold','retention_target'],ascending=[True,True,False]).reset_index(drop=True);conf_df=pd.DataFrame(conf_rows).sort_values(['seed','outer_fold','alpha']).reset_index(drop=True);pred=pd.DataFrame(pred_rows).sort_values(['seed','row_index']).reset_index(drop=True)
    if len(pred)!=u.EXPECTED_ROWS*5 or pred.duplicated(['seed','row_index']).any(): raise u.UncertaintyError('Uncertainty prediction cardinality failure')
    # Exact parent D1 decision check using full-precision thresholds.
    da=parents['d1_audit'];official=float(da['fold_level_descriptive']['D1_target_mcc']['mean']);calc=float(np.mean([u.decision_metrics(g.label.to_numpy(np.int8),g.D1_pred_label.to_numpy(np.int8))['target_mcc'] for _,g in pred.groupby(['seed','outer_fold'],sort=True)]))
    if not np.isclose(calc,official,atol=2e-15,rtol=0): raise u.UncertaintyError(f'Official D1 target-MCC not reproduced: {calc} vs {official}')
    seeds=[]
    for seed,g in pred.groupby('seed',sort=True):
      e=g.error.to_numpy(np.int8);unc=g.uncertainty_score.to_numpy(float);auc,ap=safe_error_detection(e,unc);s=g.selected_at_80pct.astype(bool).to_numpy();full=float(e.mean());e80=float(e[s].mean())
      c90=g.conformal90_covered.to_numpy(np.int8);sz90=g.conformal90_set_size.to_numpy(float);yy=g.label.to_numpy(np.int8)
      seeds.append({'seed':int(seed),'error_rate_full':full,'error_detection_auroc':auc,'error_detection_auprc':ap,'error_rate_80':e80,'delta_error_rate_80_minus_full':e80-full,'risk_reduction_80':float(1-e80/full) if full>0 else float('nan'),'conformal90_coverage':float(c90.mean()),'conformal90_negative_coverage':float(c90[yy==0].mean()),'conformal90_positive_coverage':float(c90[yy==1].mean()),'conformal90_mean_set_size':float(sz90.mean())})
    seed_df=pd.DataFrame(seeds)
    auc_wins=int(np.sum(fold_df.error_detection_auroc.to_numpy(float)>.5));risk_wins=int(np.sum(fold_df.delta_error_rate_80_minus_full.to_numpy(float)<-1e-12));seed_risk_wins=int(np.sum(seed_df.delta_error_rate_80_minus_full.to_numpy(float)<-1e-12));mean_auc=float(fold_df.error_detection_auroc.mean());mean_delta=float(fold_df.delta_error_rate_80_minus_full.mean());signal=bool(mean_auc>.5 and auc_wins>=15 and mean_delta<0 and risk_wins>=15 and seed_risk_wins>=4)
    primary_conf=conf_df[np.isclose(conf_df.alpha,u.PRIMARY_ALPHA)]
    audit={'stage':u.STAGE,'version':u.VERSION,'status':'PASS','completed_local':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'lock_payload_sha256':lock_hash,'performance_anchor':'T4 + D1','probability_source':'RAW T4','full_precision_D1_decisions_reproduced':35605,'official_D1_target_mcc_reproduced':calc,'selective_uncertainty_gate':{'mean_fold_error_detection_auroc':mean_auc,'error_detection_fold_wins_gt_0_5':auc_wins,'mean_fold_delta_error_rate_80_minus_full':mean_delta,'risk_reduction_fold_wins':risk_wins,'risk_reduction_seed_wins':seed_risk_wins,'pass':signal},'selective_uncertainty_decision':'SELECTIVE_UNCERTAINTY_SIGNAL_SUPPORTED' if signal else 'SELECTIVE_UNCERTAINTY_SIGNAL_NOT_SUPPORTED','conformal_primary_alpha':u.PRIMARY_ALPHA,'conformal_primary_nominal_coverage':1-u.PRIMARY_ALPHA,'conformal_primary_mean_fold_coverage':float(primary_conf.empirical_coverage.mean()),'conformal_primary_mean_positive_coverage':float(primary_conf.positive_coverage.mean()),'conformal_primary_mean_negative_coverage':float(primary_conf.negative_coverage.mean()),'conformal_primary_mean_set_size':float(primary_conf.mean_set_size.mean()),'conformal_claim_guardrail':u.UNCERTAINTY_SPEC['conformal_diagnostic']['claim_guardrail'],'new_model_training_performed':False,'protected_benchmark_accessed':False}
    out=root/u.RESULT_REL;aud=root/u.AUDIT_REL
    u.atomic_csv(out/'TABLE_UNCERTAINTY_FOLD_SUMMARY.csv',fold_df);u.atomic_csv(out/'TABLE_SELECTIVE_COVERAGE_METRICS.csv',sel_df);u.atomic_csv(out/'TABLE_CONFORMAL_DIAGNOSTIC.csv',conf_df);u.atomic_csv(out/'TABLE_UNCERTAINTY_SEED_SUMMARY.csv',seed_df);u.atomic_csv(out/'UNCERTAINTY_OOF_PREDICTIONS.csv',pred);u.atomic_json(aud/'ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_AUDIT.json',audit)
    print('\nATTEMPT5 FINAL ANCHOR SELECTIVE/CONFORMAL UNCERTAINTY: PASS')
    print(f"Selective decision : {audit['selective_uncertainty_decision']}")
    print(f"Mean error-detection AUROC : {mean_auc:.6f} ({auc_wins}/25 folds > 0.5)")
    print(f"Mean Δerror@80 vs full     : {mean_delta:+.6f} ({risk_wins}/25 fold wins; {seed_risk_wins}/5 seed wins)")
    print(f"Mondrian 90% empirical coverage : {audit['conformal_primary_mean_fold_coverage']:.6f}")
    print('Conformal claim            : EMPIRICAL DEVELOPMENT DIAGNOSTIC ONLY')
    print('New TabPFN training        : NONE')
    print('Protected benchmark        : NOT ACCESSED')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=u.ROOT_DEFAULT);a=ap.parse_args();run(a.root.expanduser().resolve())
if __name__=='__main__':main()
