#!/usr/bin/env python3
"""Independent reconstruction of the conditional paired group bootstrap, no fitting.
Not the original transient analysis script. Output is a new directory, never overwrites
historical bootstrap tables. Sample all 5,331 components with replacement per draw.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from verify_saved_results import verify, tmcc, G5, metrics
KEYS = ['mcc', 'target_mcc', 'auroc', 'auprc', 'target_auprc', 'sensitivity', 'specificity', 'balanced_accuracy', 'brier']

def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

def stats(y, p, d, w):
    tp = w @ ((y == 1) & (d == 1)).astype(float)
    tn = w @ ((y == 0) & (d == 0)).astype(float)
    fp = w @ ((y == 0) & (d == 1)).astype(float)
    fn = w @ ((y == 1) & (d == 0)).astype(float)
    se = divide(tp, tp + fn)
    sp = divide(tn, tn + fp)
    mcc = divide(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    order = np.argsort(-p, kind='mergesort')
    ps = p[order]
    ends = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    Y = y[order]
    W = w[:, order]
    t = np.cumsum(W * Y, axis=1)[:, ends]
    f = np.cumsum(W * (1 - Y), axis=1)[:, ends]
    T = divide(t, t[:, -1:])
    F = divide(f, f[:, -1:])
    dT = np.diff(T, axis=1, prepend=0)
    dF = np.diff(F, axis=1, prepend=0)
    previous = np.c_[np.zeros(len(T)), T[:, :-1]]
    auc = np.sum(dF * (T + previous) * 0.5, axis=1)
    ap = np.sum(dT * divide(t, t + f), axis=1)
    tap = np.sum(dT * divide(T, T + F), axis=1)
    brier = divide(w @ (p - y) ** 2, w.sum(axis=1))
    return np.column_stack((mcc, tmcc(se, sp), auc, ap, tap, se, sp, (se + sp) / 2, brier))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--draws', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261208)
    a = ap.parse_args()
    assert a.draws > 0
    y, g, arrays = verify()
    _, idx = np.unique(g, return_inverse=True)
    k = int(idx.max()) + 1
    rng = np.random.default_rng(a.seed)
    blocks = {b: [] for b in arrays}
    for start in range(0, a.draws, 64):
        weights = rng.multinomial(k, np.full(k, 1 / k), size=min(64, a.draws - start))[:, idx].astype(float)
        valid = (weights @ y > 0) & (weights @ (1 - y) > 0)
        weights = weights[valid]
        for b, (p, d) in arrays.items():
            blocks[b].append(stats(y, p, d, weights))
    boot = {b: np.concatenate(v) for b, v in blocks.items()}
    point = {b: metrics(y, p, d) for b, (p, d) in arrays.items()}
    out = []
    delta = []
    for b, v in boot.items():
        lo, hi = np.quantile(v, [0.025, 0.975], axis=0)
        for j, key in enumerate(KEYS):
            out.append(dict(branch=b, metric=key, point=point[b][key], lower=lo[j], upper=hi[j]))
        if b != 'fusion_tabpfn':
            lo, hi = np.quantile(boot['fusion_tabpfn'] - v, [0.025, 0.975], axis=0)
            for j, key in enumerate(KEYS):
                delta.append(dict(comparator=b, metric=key, delta=point['fusion_tabpfn'][key] - point[b][key], lower=lo[j], upper=hi[j]))
    a.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(out).to_csv(a.out / 'group_bootstrap_CI.csv', index=False)
    pd.DataFrame(delta).to_csv(a.out / 'paired_differences.csv', index=False)
    print('INDEPENDENT_BOOTSTRAP_COMPLETE', a.draws, 'draws; valid', len(next(iter(boot.values()))), 'seed', a.seed)
if __name__ == '__main__':
    main()
