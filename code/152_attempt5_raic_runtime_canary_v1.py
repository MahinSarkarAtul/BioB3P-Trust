#!/usr/bin/env python3
"""GPU runtime/integrity canary for local query-specific TabPFN batched inference.

Technical amendment v1.0.1:
- production RAIC batch size is frozen at 64;
- suppresses only the known TabPFN 8.4 auto_scale_n_estimators FutureWarning;
- checks repeatability of the actual production batched route;
- keeps individual fit+predict as a bounded numerical-reference diagnostic,
  not an unrealistic bit-identity requirement under CUDA autocast.

No predictive performance is evaluated here.
"""
from __future__ import annotations
import argparse, time
from datetime import datetime
from pathlib import Path
import numpy as np
import attempt5_raic_common_v1 as R

PRODUCTION_REPEAT_GUARD = 0.0025
INDIVIDUAL_REFERENCE_GUARD = 0.0050


def cohort(rows, y, n=12):
    rows = np.asarray(rows, int); out = []
    for c in (1, 0):
        cand = rows[np.asarray(y)[rows] == c]
        keys = np.array([int(R.sha256_text(f'raic-canary|{int(i)}')[:16], 16) for i in cand], dtype=object)
        out.extend(map(int, cand[np.argsort(keys, kind='mergesort')[:min(n, len(cand))]]))
    return np.asarray(out, int)


def _sync(torch):
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=R.ROOT_DEFAULT)
    ap.add_argument('--batch-size', type=int, default=R.SCIENTIFIC_BATCH_SIZE)
    ap.add_argument('--individual-checks', type=int, default=8)
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    if a.self_test:
        R.pure_self_test()
        assert R.SCIENTIFIC_BATCH_SIZE == 64
        assert 0 < PRODUCTION_REPEAT_GUARD < INDIVIDUAL_REFERENCE_GUARD < 0.01
        print('ATTEMPT5 RAIC RUNTIME CANARY SELF-TEST: PASS')
        return 0
    if int(a.batch_size) != R.SCIENTIFIC_BATCH_SIZE:
        raise R.RAICError(f'RAIC scientific batch size is frozen at {R.SCIENTIFIC_BATCH_SIZE}; do not tune it')

    root = a.root.expanduser().resolve()
    protocol = R.load_protocol(root)
    if protocol.get('technical_amendment_version') != R.TECHNICAL_AMENDMENT_VERSION:
        raise R.RAICError('Technical amendment v1.0.1 is required before rerunning the runtime canary')
    geo = R.read_json(R.require(root / R.GEOMETRY_AUDIT_REL, 'geometry preflight'))
    if geo.get('status') != 'PASS':
        raise R.RAICError('Geometry preflight did not pass')

    bio, b, env, ckpt = R.load_bio(root)
    tr, va = R.fold_indices(b, 101, 1)
    q = cohort(va, b.y, 12)
    prep = R.prepare_retrieval_views(bio, b, tr, q, R.stable_seed(101, 1, 7701))
    pos, neg, stats = R.retrieve_balanced(prep, b.y[tr], tr, q)
    xl, yl, ql = R.build_contexts(prep.mi_train, b.y[tr], prep.mi_query, pos, neg, q, 101, 1, 99)
    model_seed = R.stable_seed(101, 1, 9901)

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
    except Exception:
        torch = None

    # Production route, pass 1.
    t = time.perf_counter()
    pb1, meta = R.predict_local_batched(
        bio, ckpt, xl, yl, ql, model_seed, batch_size=R.SCIENTIFIC_BATCH_SIZE
    )
    _sync(torch)
    batched_sec_1 = time.perf_counter() - t

    # Production route, pass 2: same inputs, seed, order, and batch size.
    t = time.perf_counter()
    pb2, _ = R.predict_local_batched(
        bio, ckpt, xl, yl, ql, model_seed, batch_size=R.SCIENTIFIC_BATCH_SIZE
    )
    _sync(torch)
    batched_sec_2 = time.perf_counter() - t
    repeat_diff = np.abs(pb1 - pb2)
    repeat_max = float(repeat_diff.max())
    repeat_mean = float(repeat_diff.mean())
    repeat_ok = bool(repeat_max <= PRODUCTION_REPEAT_GUARD)

    # Individual path is diagnostic only. Under autocast, fused-batch and
    # single-dataset CUDA kernels need not be bit-identical. The official
    # TabPFN API defines them as equivalent supported inference routes.
    k = min(int(a.individual_checks), len(q))
    t = time.perf_counter()
    pi = R.predict_local_individual(bio, ckpt, xl[:k], yl[:k], ql[:k], model_seed)
    _sync(torch)
    individual_sec = time.perf_counter() - t
    indiv_diff = np.abs(pb1[:k] - pi)
    indiv_max = float(indiv_diff.max())
    indiv_mean = float(indiv_diff.mean())
    indiv_ok = bool(indiv_max <= INDIVIDUAL_REFERENCE_GUARD)

    peak = None
    if torch is not None and torch.cuda.is_available():
        peak = float(torch.cuda.max_memory_allocated() / 1024**3)

    gate = bool(repeat_ok and indiv_ok)
    out = {
        'stage': R.STAGE,
        'version': R.VERSION,
        'technical_version': R.TECHNICAL_AMENDMENT_VERSION,
        'status': 'PASS' if gate else 'FAIL',
        'completed_local': datetime.now().astimezone().isoformat(timespec='seconds'),
        'protocol_lock_payload_sha256': protocol['lock_payload_sha256'],
        'technical_amendment_payload_sha256': protocol['technical_amendment_payload_sha256'],
        'protected_benchmark_accessed': False,
        'query_n': int(len(q)),
        'production_batch_size': int(R.SCIENTIFIC_BATCH_SIZE),
        'batched_seconds_pass1': float(batched_sec_1),
        'batched_seconds_pass2': float(batched_sec_2),
        'production_repeat_max_abs_difference': repeat_max,
        'production_repeat_mean_abs_difference': repeat_mean,
        'production_repeat_guardrail': PRODUCTION_REPEAT_GUARD,
        'production_repeat_gate_pass': repeat_ok,
        'individual_reference_n': int(k),
        'individual_seconds': float(individual_sec),
        'individual_reference_max_abs_difference': indiv_max,
        'individual_reference_mean_abs_difference': indiv_mean,
        'individual_reference_guardrail': INDIVIDUAL_REFERENCE_GUARD,
        'individual_reference_gate_pass': indiv_ok,
        'equivalence_gate_pass': gate,
        'equivalence_interpretation': (
            'Gate means stable fixed production batched route plus bounded agreement with the '
            'independent fit+predict reference under CUDA autocast; it does not require bit identity.'
        ),
        'peak_cuda_allocated_gib': peak,
        'fit_metadata': meta,
        'known_tabpfn_futurewarning_suppressed_only': True,
        'all_other_warnings_remain_visible': True,
        'scientific_performance_evaluated': False,
    }
    out['summary_payload_sha256'] = R.canonical_hash(out)
    R.atomic_json(root / R.CANARY_AUDIT_REL, out)

    if not gate:
        raise R.RAICError(
            'Runtime canary failed after technical amendment: '
            f'production-repeat max={repeat_max:.8g} (guard {PRODUCTION_REPEAT_GUARD}), '
            f'individual-reference max={indiv_max:.8g} (guard {INDIVIDUAL_REFERENCE_GUARD})'
        )

    print('=' * 100)
    print('ATTEMPT5 RAIC RUNTIME CANARY: PASS')
    print(f'production batched {len(q)} queries: {batched_sec_1:.3f}s')
    print(f'production repeatability max |Δ|: {repeat_max:.3g}')
    print(f'individual-reference max |Δ| ({k} queries): {indiv_max:.3g}')
    print('peak CUDA GiB:', peak)
    print('NO SCIENTIFIC MODEL SELECTION PERFORMED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
