#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
from stage5a_common_v1 import *

RUNNER_REVISION='1.1-exact-resume-determinism-hardened'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--lock',action='store_true')
    args=ap.parse_args()
    ensure_dirs()
    if not args.lock:
        raise SystemExit('Use --lock to create the runner-hardening lock.')

    scientific=LOCKS/'STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json'
    runner=ROOT/'code'/'44_stage5a_frozen_screen_v1.py'
    if not scientific.exists():
        raise RuntimeError('Missing immutable Stage 5A scientific execution lock.')
    if not runner.exists():
        raise RuntimeError('Missing frozen-screen runner.')

    # This hardening must occur before any accepted Stage 5A-1 scientific result.
    task_dir=RESULTS/'frozen_tasks'
    accepted=list(task_dir.glob('seed*_fold*_*.json')) if task_dir.exists() else []
    if accepted:
        raise RuntimeError(
            f'Found {len(accepted)} accepted frozen-screen task JSON result(s). '
            'Runner hardening must be locked before scientific results.'
        )

    out=LOCKS/'STAGE5A_FROZEN_SCREEN_RUNNER_HARDENING_LOCK_v1.1.json'
    payload={
        'stage':'5A-1',
        'kind':'technical_runner_hardening',
        'created_before_results':True,
        'scientific_protocol_changed':False,
        'scientific_lock':str(scientific),
        'scientific_lock_sha256':sha256_file(scientific),
        'runner':str(runner),
        'runner_revision':RUNNER_REVISION,
        'runner_sha256':sha256_file(runner),
        'hardening':[
            'require CUBLAS_WORKSPACE_CONFIG=:4096:8 before execution',
            'enforce torch deterministic algorithms',
            'checkpoint Python/NumPy/Torch CPU/CUDA RNG states',
            'checkpoint optimizer/model state',
            'checkpoint partial-epoch loss_sum and seen counters',
            'fail closed on incompatible legacy/incomplete checkpoints',
        ],
        'protected_test_loaded':False,
    }
    if out.exists():
        old=read_json(out)
        if old != payload:
            raise RuntimeError(f'Existing hardening lock differs: {out}')
        action='VERIFIED_EXISTING'
    else:
        atomic_json(out,payload); action='CREATED'

    print('='*116)
    print('STAGE 5A-1 RUNNER HARDENING LOCK: PASS')
    print('='*116)
    print('Action               :',action)
    print('Scientific lock SHA  :',payload['scientific_lock_sha256'])
    print('Runner revision      :',RUNNER_REVISION)
    print('Runner SHA256        :',payload['runner_sha256'])
    print('Scientific changes   : NONE')
    print('Protected test       : NOT LOADED / SEALED')
    print('Lock                 :',out)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
