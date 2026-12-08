#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from stage5a_common_v1 import *


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--lock',action='store_true'); args=ap.parse_args()
    ensure_dirs()
    if not args.lock: raise SystemExit('Use --lock to create the immutable frozen-screen lock.')
    env=AUDITS/'STAGE5A_SEQUENCE_ENV_GATE.json'; man=CACHE/'DEV_MANIFEST.csv'
    if not env.exists() or not man.exists(): raise RuntimeError('Run env gate and manifest builder first.')
    caches={}
    for b in BACKBONES:
        p=CACHE/f'cache_{b.lower()}'/'CACHE_META.json'
        if not p.exists(): raise RuntimeError(f'Missing completed cache for {b}: {p}')
        m=read_json(p)
        if m.get('status')!='PASS': raise RuntimeError(f'Cache not PASS: {b}')
        if m.get('manifest_sha256')!=sha256_file(man): raise RuntimeError(f'Manifest binding mismatch: {b}')
        caches[b]=m
    lock={
        'stage':'5A-1','name':'Frozen modern sequence representation screen','created_before_results':True,
        'root':str(ROOT),'dev_manifest':str(man),'dev_manifest_sha256':sha256_file(man),
        'protocol_revision':'1.1-final-two-backbone','rows':7121,'positive':341,'negative':6780,'backbones':list(BACKBONES.keys()),
        'technical_exclusions':TECHNICAL_EXCLUSIONS,
        'backbone_specs':BACKBONES,'cache_meta':caches,'seeds':FROZEN_SEEDS,'outer_folds':OUTER_FOLDS,
        'inner_folds':INNER_FOLDS,'threshold_grid':THRESH_GRID.tolist(),
        'primary_metric':'mcc','tie_break':['auprc','auroc','lower_mcc_sd','backbone_key'],
        'head':{
            **FROZEN_HEAD_CONFIG,
            'pooling':'masked_mean + gated_attention',
            'feature_selection':'training-partition-only Sparsemax channel gate over PLM hidden channels',
            'loss':'BCEWithLogitsLoss with pos_weight=Nneg/Npos from current training partition',
            'threshold':'inner-OOF MCC, grid 0.05..0.95 step 0.005',
            'no_early_stopping':True,
        },
        'protected_test_loaded':False,
        'closed_choices':['EC_300 excluded pre-result by technical gate','no extra backbone','no extra pooling head','no K sweep','no augmentation','no PEFT yet','no protected test'],
    }
    out=LOCKS/'STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json'
    if out.exists(): raise RuntimeError(f'Lock already exists: {out}')
    atomic_json(out,lock); h=sha256_file(out)
    print('='*116); print('STAGE 5A-1 FROZEN REPRESENTATION SCREEN LOCK: PASS'); print('='*116)
    print('Backbones       :',list(BACKBONES))
    print('Seeds           :',FROZEN_SEEDS)
    print('Outer/inner     :',OUTER_FOLDS,'/',INNER_FOLDS)
    print('Feature selector: Sparsemax channel gate, fold-trained only')
    print('Lock            :',out)
    print('Lock SHA256     :',h)
    print('Protected test  : NOT LOADED / SEALED')
    print('NEXT: run the frozen representation screen.')

if __name__=='__main__': main()
