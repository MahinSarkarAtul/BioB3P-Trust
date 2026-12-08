#!/usr/bin/env python3
"""Seed-101 five-fold scientific early gate. Stops branch before four more seeds if negative."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import pandas as pd
import attempt5_raic_common_v1 as R

FOLD_TABLE=R.REPORT_REL/'ATTEMPT5_RAIC_SEED101_FOLD_METRICS.csv'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=R.ROOT_DEFAULT); ap.add_argument('--batch-size',type=int,default=64); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: R.pure_self_test(); print('ATTEMPT5 RAIC SEED101 SELF-TEST: PASS'); return 0
    root=a.root.expanduser().resolve(); protocol=R.load_protocol(root);
    if int(a.batch_size)!=R.SCIENTIFIC_BATCH_SIZE: raise R.RAICError(f'Scientific RAIC batch size is frozen at {R.SCIENTIFIC_BATCH_SIZE}')
    can=R.read_json(R.require(root/R.CANARY_AUDIT_REL,'runtime canary'))
    if can.get('status')!='PASS' or can.get('equivalence_gate_pass') is not True: raise R.RAICError('Runtime canary gate not passed')
    bio,b,env,ckpt=R.load_bio(root)
    for fold in range(1,6):
        o=R.scientific_fold(root,bio,b,ckpt,protocol,101,fold,batch_size=a.batch_size,allow_reuse=True)
        m=o['metrics']; print(f"[seed101 fold {fold}/5] T4={m['T4_D1']['target_mcc']:.4f} RAND={m['C_BALANCED_RANDOM_D1']['target_mcc']:.4f} R1={m['R1_BALANCED_NEAREST_D1']['target_mcc']:.4f} R2={m['R2_FUSION_D1']['target_mcc']:.4f}",flush=True)
    df=R.collect_fold_metrics(root,[101]); R.atomic_csv(root/FOLD_TABLE,df); gate=R.seed101_gate_decision(df)
    out={'stage':R.STAGE,'version':R.VERSION,'status':'PASS','completed_local':datetime.now().astimezone().isoformat(timespec='seconds'),'protocol_lock_payload_sha256':protocol['lock_payload_sha256'],'technical_amendment_payload_sha256':protocol.get('technical_amendment_payload_sha256'),'technical_amendment_version':protocol.get('technical_amendment_version'),'scientific_batch_size':int(a.batch_size),'protected_benchmark_accessed':False,'gate':gate,'fold_table_sha256':R.sha256_file(root/FOLD_TABLE)}
    out['summary_payload_sha256']=R.canonical_hash(out); R.atomic_json(root/R.SEED101_GATE_REL,out)
    print('='*100); print('ATTEMPT5 RAIC SEED-101 GATE:',gate['decision']);
    for k,v in gate.items():
        if k.startswith('mean_delta') or k.startswith('fold_wins'): print(k,':',v)
    if not gate['pass']: print('Scientific negative gate. STOP here; do not spend the remaining four seeds.')
    return 0
if __name__=='__main__': raise SystemExit(main())
