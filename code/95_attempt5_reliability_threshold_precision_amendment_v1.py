#!/usr/bin/env python3
from __future__ import annotations
import argparse,datetime,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
import attempt5_uncertainty_common_v1 as u

def main_run(root:Path)->None:
    # Verify closed reliability + D1 chain manually because amendment does not exist yet.
    checks=[
      (u.RELIABILITY_LOCK_REL,'reliability_lock_file_sha256'),(u.RELIABILITY_AUDIT_REL,'reliability_audit_sha256'),
      (u.RELIABILITY_OOF_REL,'reliability_oof_sha256'),(u.RELIABILITY_PARAMS_REL,'reliability_params_sha256'),
      (u.RELIABILITY_FOLD_REL,'reliability_fold_sha256'),(u.RELIABILITY_SEED_REL,'reliability_seed_sha256'),
      (u.RELIABILITY_Q1_REL,'reliability_q1_sha256'),(u.D1_LOCK_REL,'d1_lock_sha256'),(u.D1_AUDIT_REL,'d1_audit_sha256'),
      (u.T4_OOF_REL,'t4_oof_sha256'),(u.D1_PAIR_REL,'d1_pair_sha256')]
    for rel,key in checks:
      got=u.sha256_file(u.require(root/rel,str(rel)))
      if got!=u.EXPECTED[key]: raise u.UncertaintyError(f'Parent hash drift before amendment: {rel}')
    rl=u.read_json(root/u.RELIABILITY_LOCK_REL)
    if u.verify_self_hash(rl,'lock_payload_sha256')!=u.EXPECTED['reliability_lock_payload_sha256']: raise u.UncertaintyError('Reliability lock payload drift')
    ra=u.read_json(root/u.RELIABILITY_AUDIT_REL)
    if ra.get('status')!='PASS' or ra.get('source_calibration_decision')!='DO_NOT_RETAIN_SOURCE_TEMPERATURE' or ra.get('target_calibration_decision')!='DO_NOT_RETAIN_TARGET_PRIOR_TEMPERATURE': raise u.UncertaintyError('Unexpected reliability scientific decision')
    dl=u.read_json(root/u.D1_LOCK_REL)
    if u.verify_self_hash(dl,'execution_lock_sha256')!=u.EXPECTED['d1_lock_payload_sha256']: raise u.UncertaintyError('D1 lock payload drift')
    da=u.read_json(root/u.D1_AUDIT_REL)
    oof,y,ids=u.load_t4_oof(root);pair=pd.read_csv(root/u.D1_PAIR_REL)
    rows=[];parent_ok=0;serialized_decision_mismatches=0;edge=[]
    for seed in u.SEEDS:
      splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
      for fold,(tr,va) in enumerate(splits,start=1):
        exact,inner=u.exact_d1_threshold(root,dl,y,seed,fold,tr)
        pr=pair[(pair.seed.astype(int)==seed)&(pair.outer_fold.astype(int)==fold)]
        if len(pr)!=1: raise u.UncertaintyError('Missing D1 paired row')
        stored=float(pr.iloc[0].D1_threshold)
        g=oof[(oof.seed.astype(int)==seed)&(oof.outer_fold.astype(int)==fold)].sort_values('row_index')
        raw=g.probability.to_numpy(float);yy=g.label.to_numpy(np.int8);ri=g.row_index.to_numpy(np.int64)
        pe=(raw>=exact).astype(np.int8);ps=(raw>=stored).astype(np.int8)
        dm=u.decision_metrics(yy,pe)
        expected=(int(pr.iloc[0].D1_tn),int(pr.iloc[0].D1_fp),int(pr.iloc[0].D1_fn),int(pr.iloc[0].D1_tp))
        got=(dm['tn'],dm['fp'],dm['fn'],dm['tp'])
        if got!=expected: raise u.UncertaintyError(f'Full-precision D1 does not reproduce parent confusion seed={seed} fold={fold}: {got} != {expected}')
        parent_ok+=1
        diff=np.flatnonzero(pe!=ps);serialized_decision_mismatches+=len(diff)
        for j in diff:
          edge.append({'seed':seed,'outer_fold':fold,'row_index':int(ri[j]),'row_id':ids[int(ri[j])],'label':int(yy[j]),'probability':float(raw[j]),'exact_threshold_hex':float(exact).hex(),'serialized_threshold_hex':float(stored).hex(),'exact_pred':int(pe[j]),'serialized_pred':int(ps[j])})
        rows.append({'seed':seed,'outer_fold':fold,'serialized_D1_threshold':stored,'full_precision_D1_threshold':exact,'full_precision_D1_threshold_hex':float(exact).hex(),'threshold_delta_exact_minus_serialized':exact-stored,'serialized_decision_mismatch_count':int(len(diff)),**{f'full_precision_{k}':v for k,v in dm.items()}})
    if parent_ok!=25: raise u.UncertaintyError('Expected 25 parent confusion reproductions')
    mean_mcc=float(np.mean([x['full_precision_target_mcc'] for x in rows]));official=float(da['fold_level_descriptive']['D1_target_mcc']['mean'])
    if not np.isclose(mean_mcc,official,atol=2e-15,rtol=0): raise u.UncertaintyError(f'Official D1 target-MCC mismatch {mean_mcc} != {official}')
    # Current evidence is known to contain exactly one CSV-boundary decision edge case. Fail closed if provenance differs.
    if serialized_decision_mismatches!=1: raise u.UncertaintyError(f'Expected exactly one known serialized-threshold decision edge case, found {serialized_decision_mismatches}')
    out=root/u.AMEND_REL.parent
    u.atomic_csv(root/u.AMEND_TABLE_REL,pd.DataFrame(rows).sort_values(['seed','outer_fold']))
    amendment={'stage':u.AMEND_STAGE,'version':'1.0.1','status':'PASS','completed_local':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'issue':'CSV float serialization of a reconstructed D1 threshold can move an exact score-boundary comparison by one floating-point step.','scope':'provenance/serialization only','scientific_change':False,'retraining_performed':False,'calibration_refitting_performed':False,'reliability_source_decision':ra['source_calibration_decision'],'reliability_target_decision':ra['target_calibration_decision'],'calibration_decisions_unchanged':True,'repair_rule':'For all downstream hard decisions, reconstruct each D1 threshold directly from the hash-bound outer-training inner-OOF state with the frozen D1 target-threshold algorithm. Never use the serialized paired-table threshold as the decision boundary.','parent_confusion_matrices_reproduced':parent_ok,'serialized_threshold_decision_edge_cases':serialized_decision_mismatches,'edge_cases':edge,'official_five_seed_D1_target_mcc':official,'official_five_seed_D1_target_mcc_sd':float(da['fold_level_descriptive']['D1_target_mcc']['sd']),'protected_benchmark_accessed':False}
    u.atomic_json(root/u.AMEND_REL,amendment)
    print('ATTEMPT5 RELIABILITY THRESHOLD-PRECISION AMENDMENT: PASS')
    print(f'Parent D1 confusion matrices : {parent_ok}/25 EXACTLY REPRODUCED')
    print(f'Known serialization edge     : {serialized_decision_mismatches}/35605')
    print('Scientific change            : NONE')
    print('Calibration decisions        : UNCHANGED (double DO_NOT_RETAIN)')
    print(f"Official D1 target MCC       : {official:.12f}")
    print('Protected benchmark          : NOT ACCESSED')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=u.ROOT_DEFAULT);a=ap.parse_args();main_run(a.root.expanduser().resolve())
if __name__=='__main__': main()
