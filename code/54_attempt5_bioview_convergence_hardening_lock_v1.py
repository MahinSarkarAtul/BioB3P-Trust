#!/usr/bin/env python3
"""BioB3P-Trust Attempt-5 Phase-2 technical hardening lock v1.0.1.

This is NOT a new scientific experiment lock. It documents a narrowly scoped
execution correction after sklearn SAGA raised ConvergenceWarning because the
locked max_iter=20000 ceiling was reached at seed 505 / outer fold 2.

The original Phase-2 scientific lock remains immutable and authoritative.
"""
from __future__ import annotations
import argparse, hashlib, json, os
from datetime import datetime
from pathlib import Path

EXPECTED_ORIGINAL_RUNNER_SHA = "b260d6b12571b67b282b5b3678db7d82bd94795d35b82325b7c539e00df9d13d"
EXPECTED_HARDENED_RUNNER_SHA = "117e6b944c010f4db8d04964f29e84b7062a91098b74fa11217470cb2a64e41c"
EXPECTED_HARDENED_PACKER_SHA = "314f616e005cc5ae525095b5dc15f19155e7fecb2ff0436447d66b01a1895369"
RETRY_LADDER = [20000, 50000, 100000]


def sh(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def canon(obj: dict) -> str:
    raw=json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path.home()/'BioB3P_Trust')
    a=ap.parse_args(); root=a.root.expanduser().resolve()
    srel=Path('locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json')
    hrel=Path('locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.1.json')
    rrel=Path('code/51_attempt5_bioview_expert_repr_v1.py')
    brel=Path('code/51_attempt5_bioview_expert_repr_v1_LOCKED_v1_0_0.py')
    mrel=Path('code/54_attempt5_bioview_convergence_hardening_lock_v1.py')
    prel=Path('code/55_pack_attempt5_bioview_evidence_hardened.sh')
    sp=root/srel; hp=root/hrel; rp=root/rrel; bp=root/brel; mp=root/mrel; pp=root/prel
    for p,label in [(sp,'scientific lock'),(rp,'hardened runner'),(bp,'original runner backup'),(mp,'hardening lock script'),(pp,'hardened evidence packer')]:
        if not p.is_file(): raise FileNotFoundError(f'Missing {label}: {p}')
    lock=json.loads(sp.read_text(encoding='utf-8'))
    body=dict(lock); stored=body.pop('lock_payload_sha256',None)
    if stored!=canon(body): raise RuntimeError('Original scientific lock self-hash invalid')
    if lock.get('status')!='LOCKED_BEFORE_BIOVIEW_RESULTS': raise RuntimeError('Original scientific lock status invalid')
    if lock.get('runner_sha256')!=EXPECTED_ORIGINAL_RUNNER_SHA: raise RuntimeError('Unexpected original runner SHA in scientific lock')
    if sh(bp)!=EXPECTED_ORIGINAL_RUNNER_SHA: raise RuntimeError('Original runner backup does not match the locked runner')
    if sh(rp)!=EXPECTED_HARDENED_RUNNER_SHA: raise RuntimeError('Hardened runner bytes do not match the audited hotfix')
    if sh(pp)!=EXPECTED_HARDENED_PACKER_SHA: raise RuntimeError('Hardened packer bytes do not match the audited hotfix')
    # Non-runner original code must remain untouched.
    for rel in ['code/50_attempt5_lock_bioview_expert_repr_v1.py','code/52_attempt5_bioview_q1_tables_figures_v1.py','code/53_pack_attempt5_bioview_evidence.sh']:
        p=root/rel
        if not p.is_file() or sh(p)!=lock.get('code_sha256',{}).get(rel):
            raise RuntimeError(f'Original scientific code changed unexpectedly: {rel}')
    obj={
        'stage':'ATTEMPT5_BIOVIEW_EXPERT_REPRESENTATION',
        'scientific_version':'1.0.0',
        'runner_revision':'1.0.1-convergence-ceiling',
        'status':'TECHNICAL_HARDENING_AFTER_CONVERGENCE_FAILURE',
        'created_local':datetime.now().astimezone().isoformat(timespec='seconds'),
        'parent_scientific_lock':str(srel),
        'parent_scientific_lock_sha256':sh(sp),
        'scientific_design_changed':False,
        'failure_trigger':{
            'observed_after_completed_outer_folds':21,
            'seed':505,
            'outer_fold':2,
            'location':'P1 elastic-net meta cross-fit',
            'exception':'sklearn.exceptions.ConvergenceWarning promoted to RuntimeError',
            'message':'The max_iter was reached which means the coef_ did not converge',
        },
        'original_runner_sha256':EXPECTED_ORIGINAL_RUNNER_SHA,
        'original_runner_backup':str(brel),
        'original_runner_backup_sha256':sh(bp),
        'hardened_runner':str(rrel),
        'hardened_runner_sha256':EXPECTED_HARDENED_RUNNER_SHA,
        'hardening_lock_script':str(mrel),
        'hardening_lock_script_sha256':sh(mp),
        'hardened_packer_script':str(prel),
        'hardened_packer_script_sha256':sh(pp),
        'change_scope':{
            'affected_model':'SAGA elastic-net logistic meta-model only',
            'locked_first_attempt_max_iter':20000,
            'meta_max_iter_retry_ladder':RETRY_LADDER,
            'retry_trigger':'ConvergenceWarning only',
            'retry_initialization':'restart deterministically from scratch with identical random_state',
            'unchanged':['solver=saga','C=1.0','l1_ratio=0.5','class_weight=balanced','tol=1e-5','StandardScaler','all data splits','all base experts','all feature views','all random-seed formulas','target prior=0.50','threshold objective/tie-break','P0/P1/P2 definitions','promotion rule'],
            'forbidden':['change solver','relax tolerance','change regularisation','change splits','change promotion gate','discard completed folds based on performance'],
        },
        'reuse_policy':{
            'completed_v1_0_folds':'REUSE_ALLOWED',
            'reason':'the v1.0 runner failed closed on any ConvergenceWarning, so every written PASS fold had already converged under max_iter=20000; the hardened runner first attempts the identical 20000-iteration configuration',
            'incomplete_seed505_fold2_base_channel_states':'REUSE_ALLOWED',
            'reason_partial':'base-view learner code is unchanged and each channel checkpoint was written only after a successful fit; the incomplete meta layer is recomputed',
        },
        'protected_benchmark_accessed':False,
    }
    # keep top-level field for patched runner's exact check
    obj['meta_max_iter_retry_ladder']=RETRY_LADDER
    obj['lock_payload_sha256']=canon(obj)
    if hp.exists():
        old=json.loads(hp.read_text(encoding='utf-8')); st=old.get('lock_payload_sha256'); b=dict(old); b.pop('lock_payload_sha256',None)
        if st!=canon(b): raise RuntimeError('Existing hardening lock self-hash invalid')
        # Ignore creation timestamp only; everything else must agree.
        for k,v in obj.items():
            if k in ('created_local','lock_payload_sha256'): continue
            if old.get(k)!=v: raise RuntimeError(f'Existing hardening lock differs in {k}; do not overwrite')
        print('ATTEMPT5 BIOVIEW TECHNICAL HARDENING LOCK: REUSE VERIFIED')
    else:
        atomic_json(hp,obj)
        print('ATTEMPT5 BIOVIEW TECHNICAL HARDENING LOCK: CREATED')
    print(f'lock={hp}')
    print(f'parent_scientific_lock_sha256={sh(sp)}')
    print(f'original_runner_sha256={EXPECTED_ORIGINAL_RUNNER_SHA}')
    print(f'hardened_runner_sha256={EXPECTED_HARDENED_RUNNER_SHA}')
    print('Scientific design changed: NO')
    print('Protected benchmark      : NOT ACCESSED')
    return 0

if __name__=='__main__': raise SystemExit(main())
