#!/usr/bin/env python3
"""Remaining-seed full RAIC execution, allowed only after seed-101 gate PASS."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import pandas as pd
import attempt5_raic_common_v1 as R

FOLD_TABLE=R.REPORT_REL/'ATTEMPT5_RAIC_ALL25_FOLD_METRICS.csv'
OOF_TABLE=R.RESULT_REL/'RAIC_ALL25_OOF_PREDICTIONS.csv'
EXEC_AUDIT=R.AUDIT_REL/'ATTEMPT5_RAIC_FULL_EXECUTION_v1.0.json'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=R.ROOT_DEFAULT); ap.add_argument('--seeds',default='202,303,404,505'); ap.add_argument('--batch-size',type=int,default=64); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: R.pure_self_test(); print('ATTEMPT5 RAIC FULL RUN SELF-TEST: PASS'); return 0
    root=a.root.expanduser().resolve(); protocol=R.load_protocol(root);
    if int(a.batch_size)!=R.SCIENTIFIC_BATCH_SIZE: raise R.RAICError(f'Scientific RAIC batch size is frozen at {R.SCIENTIFIC_BATCH_SIZE}')
    sg=R.read_json(R.require(root/R.SEED101_GATE_REL,'seed101 gate'))
    if sg.get('gate',{}).get('pass') is not True: raise R.RAICError('Seed-101 scientific gate did not pass; full run forbidden')
    seeds=R.parse_ints(a.seeds)
    if not seeds or not set(seeds).issubset({202,303,404,505}): raise ValueError('Only remaining seeds 202,303,404,505 are allowed here')
    bio,b,env,ckpt=R.load_bio(root)
    for seed in seeds:
        for fold in range(1,6):
            o=R.scientific_fold(root,bio,b,ckpt,protocol,seed,fold,batch_size=a.batch_size,allow_reuse=True)
            m=o['metrics']; print(f"[seed {seed} fold {fold}/5] T4={m['T4_D1']['target_mcc']:.4f} R1={m['R1_BALANCED_NEAREST_D1']['target_mcc']:.4f} R2={m['R2_FUSION_D1']['target_mcc']:.4f}",flush=True)
    # Only materialize combined evidence when all 25 folds exist.
    complete=True
    for seed in R.SEEDS:
        for fold in range(1,6):
            if not R.fold_output_paths(root,seed,fold)['audit'].is_file(): complete=False
    if complete:
        fm=R.collect_fold_metrics(root,R.SEEDS); R.atomic_csv(root/FOLD_TABLE,fm)
        parts=[]
        for seed in R.SEEDS:
            for fold in range(1,6): parts.append(pd.read_csv(R.fold_output_paths(root,seed,fold)['pred']))
        oof=pd.concat(parts,ignore_index=True).sort_values(['seed','row_index']).reset_index(drop=True)
        if len(oof)!=R.EXPECTED_ROWS*len(R.SEEDS) or oof.duplicated(['seed','row_index']).any(): raise R.RAICError('Combined OOF integrity failure')
        R.atomic_csv(root/OOF_TABLE,oof)
        audit={'stage':R.STAGE,'version':R.VERSION,'status':'PASS','completed_local':datetime.now().astimezone().isoformat(timespec='seconds'),'protocol_lock_payload_sha256':protocol['lock_payload_sha256'],'technical_amendment_payload_sha256':protocol.get('technical_amendment_payload_sha256'),'technical_amendment_version':protocol.get('technical_amendment_version'),'scientific_batch_size':int(a.batch_size),'protected_benchmark_accessed':False,'folds_complete':25,'oof_records':int(len(oof)),'artifact_sha256':{str(FOLD_TABLE):R.sha256_file(root/FOLD_TABLE),str(OOF_TABLE):R.sha256_file(root/OOF_TABLE)}}
        audit['summary_payload_sha256']=R.canonical_hash(audit); R.atomic_json(root/EXEC_AUDIT,audit)
        print('ATTEMPT5 RAIC FULL EXECUTION: PASS — all 25 folds complete. Run script 155.')
    else:
        print('Requested subset complete. Re-run remaining seeds; no final scientific decision yet.')
    return 0
if __name__=='__main__': raise SystemExit(main())
