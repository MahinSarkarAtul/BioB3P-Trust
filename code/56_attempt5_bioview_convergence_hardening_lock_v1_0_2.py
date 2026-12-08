#!/usr/bin/env python3
"""BioB3P-Trust Attempt-5 Phase-2 technical hardening lock v1.0.2.

This is not a new scientific experiment lock.  It documents an optimizer-only
maintenance revision after both the original 20k SAGA fit and v1.0.1 cold
max_iter retries failed to satisfy the already-locked tol=1e-5 criterion at
seed 505 / outer fold 2.

The original v1.0.0 scientific lock remains immutable and authoritative.
"""
from __future__ import annotations
import argparse, hashlib, json, os
from datetime import datetime
from pathlib import Path

ORIGINAL_RUNNER_SHA = "b260d6b12571b67b282b5b3678db7d82bd94795d35b82325b7c539e00df9d13d"
V101_RUNNER_SHA = "117e6b944c010f4db8d04964f29e84b7062a91098b74fa11217470cb2a64e41c"
V102_RUNNER_SHA = "c1266f938c8499e7a3f31202fe31fb5bfe7af786684dbe4f630ad73000233462"
V102_PACKER_SHA = "51b775407bf5f1c93be0e56f641c0a9728b727f941aa393b5452d8f5708310b7"
WARM_CHUNKS = [50000, 100000, 200000, 500000]


def sh(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def canon(obj: dict) -> str:
    raw=json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def checked_lock(path: Path) -> dict:
    obj=json.loads(path.read_text(encoding='utf-8'))
    body=dict(obj); stored=body.pop('lock_payload_sha256',None)
    if stored!=canon(body): raise RuntimeError(f'Lock self-hash invalid: {path}')
    return obj


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path.home()/'BioB3P_Trust')
    a=ap.parse_args(); root=a.root.expanduser().resolve()
    srel=Path('locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json')
    h101rel=Path('locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.1.json')
    h102rel=Path('locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json')
    rrel=Path('code/51_attempt5_bioview_expert_repr_v1.py')
    b0rel=Path('code/51_attempt5_bioview_expert_repr_v1_LOCKED_v1_0_0.py')
    b1rel=Path('code/51_attempt5_bioview_expert_repr_v1_HARDENED_v1_0_1.py')
    mrel=Path('code/56_attempt5_bioview_convergence_hardening_lock_v1_0_2.py')
    prel=Path('code/57_pack_attempt5_bioview_evidence_hardened_v1_0_2.sh')
    sp=root/srel; h101p=root/h101rel; h102p=root/h102rel; rp=root/rrel; b0=root/b0rel; b1=root/b1rel; mp=root/mrel; pp=root/prel
    for p,label in [(sp,'scientific lock'),(h101p,'v1.0.1 technical lock'),(rp,'v1.0.2 runner'),(b0,'original runner backup'),(b1,'v1.0.1 runner backup'),(mp,'v1.0.2 lock script'),(pp,'v1.0.2 packer')]:
        if not p.is_file(): raise FileNotFoundError(f'Missing {label}: {p}')
    s=checked_lock(sp); h101=checked_lock(h101p)
    if s.get('status')!='LOCKED_BEFORE_BIOVIEW_RESULTS': raise RuntimeError('Scientific lock status invalid')
    if s.get('runner_sha256')!=ORIGINAL_RUNNER_SHA: raise RuntimeError('Scientific lock does not bind expected original runner')
    if sh(b0)!=ORIGINAL_RUNNER_SHA: raise RuntimeError('Original runner backup mismatch')
    if sh(b1)!=V101_RUNNER_SHA: raise RuntimeError('v1.0.1 runner backup mismatch')
    if sh(rp)!=V102_RUNNER_SHA: raise RuntimeError('Current v1.0.2 runner hash mismatch')
    if sh(pp)!=V102_PACKER_SHA: raise RuntimeError('v1.0.2 packer hash mismatch')
    if h101.get('parent_scientific_lock_sha256')!=sh(sp): raise RuntimeError('v1.0.1 lock is not bound to the scientific lock')
    if h101.get('hardened_runner_sha256')!=V101_RUNNER_SHA: raise RuntimeError('v1.0.1 lock runner genealogy mismatch')
    if h101.get('scientific_design_changed') is not False: raise RuntimeError('v1.0.1 lock does not certify scientific invariance')
    # Non-runner scientific code must still match the pre-result lock.
    for rel in ['code/50_attempt5_lock_bioview_expert_repr_v1.py','code/52_attempt5_bioview_q1_tables_figures_v1.py','code/53_pack_attempt5_bioview_evidence.sh']:
        p=root/rel
        if not p.is_file() or sh(p)!=s.get('code_sha256',{}).get(rel): raise RuntimeError(f'Original scientific code changed unexpectedly: {rel}')
    obj={
        'stage':'ATTEMPT5_BIOVIEW_EXPERT_REPRESENTATION',
        'scientific_version':'1.0.0',
        'runner_revision':'1.0.2-saga-warm-continuation',
        'status':'TECHNICAL_HARDENING_SAGA_WARM_CONTINUATION',
        'created_local':datetime.now().astimezone().isoformat(timespec='seconds'),
        'parent_scientific_lock':str(srel),
        'parent_scientific_lock_sha256':sh(sp),
        'parent_v101_hardening_lock':str(h101rel),
        'parent_v101_hardening_lock_sha256':sh(h101p),
        'scientific_design_changed':False,
        'failure_trigger':{
            'seed':505,'outer_fold':2,'location':'P1 elastic-net meta cross-fit',
            'v1_0_0_result':'ConvergenceWarning at max_iter=20000 -> fail closed',
            'v1_0_1_result':'cold retries at 20000, 50000, 100000 all reached max_iter -> fail closed',
            'accepted_nonconverged_model':False,
        },
        'original_runner_sha256':ORIGINAL_RUNNER_SHA,
        'original_runner_backup':str(b0rel),
        'v101_runner_sha256':V101_RUNNER_SHA,
        'v101_runner_backup':str(b1rel),
        'hardened_runner':str(rrel),
        'hardened_runner_sha256':V102_RUNNER_SHA,
        'hardening_lock_script':str(mrel),
        'hardening_lock_script_sha256':sh(mp),
        'hardened_packer_script':str(prel),
        'hardened_packer_script_sha256':sh(pp),
        'meta_warm_continuation_chunks':WARM_CHUNKS,
        'change_scope':{
            'affected_model':'SAGA elastic-net logistic meta-model only',
            'first_attempt':'exact original max_iter=20000, warm_start=False',
            'retry_trigger':'ConvergenceWarning only',
            'retry_method':'continue from warned coefficients with warm_start=True',
            'additional_iteration_chunks':WARM_CHUNKS,
            'maximum_total_iteration_budget':20000+sum(WARM_CHUNKS),
            'acceptance':'a model is accepted only when sklearn finishes a fit with no ConvergenceWarning at locked tol=1e-5',
            'unchanged':['solver=saga','C=1.0','penalty=elasticnet','l1_ratio=0.5','class_weight=balanced','tol=1e-5','StandardScaler','all data splits','all 36 base probability channels','all seeds','target prior=0.50','threshold objective/tie-break','P0/P1/P2 definitions','promotion rule'],
            'forbidden':['accept a warned model','change solver','relax tolerance','change regularisation','change splits','change threshold rule','change promotion gate','delete or rescore completed folds'],
        },
        'reuse_policy':{
            'completed_folds_1_to_21':'REUSE_ALLOWED',
            'reason':'v1.0.0 wrote PASS only when all fits converged without warning; their scientific model is unchanged',
            'seed505_fold2_base_channel_states':'REUSE_ALLOWED',
            'reason_partial':'all 36 base-view models are unchanged and channel checkpoints were written only after successful fits; failed meta layer has no accepted fold final',
        },
        'protected_benchmark_accessed':False,
    }
    obj['lock_payload_sha256']=canon(obj)
    if h102p.exists():
        old=checked_lock(h102p)
        for k,v in obj.items():
            if k in ('created_local','lock_payload_sha256'): continue
            if old.get(k)!=v: raise RuntimeError(f'Existing v1.0.2 hardening lock differs in {k}; do not overwrite')
        print('ATTEMPT5 BIOVIEW TECHNICAL HARDENING v1.0.2: REUSE VERIFIED')
    else:
        atomic_json(h102p,obj); print('ATTEMPT5 BIOVIEW TECHNICAL HARDENING v1.0.2: CREATED')
    print(f'lock={h102p}')
    print(f'parent_scientific_lock_sha256={sh(sp)}')
    print(f'parent_v101_lock_sha256={sh(h101p)}')
    print(f'v102_runner_sha256={V102_RUNNER_SHA}')
    print('Scientific design changed: NO')
    print('Optimization path       : SAGA warm continuation only after warning')
    print('Protected benchmark     : NOT ACCESSED')
    return 0

if __name__=='__main__': raise SystemExit(main())
