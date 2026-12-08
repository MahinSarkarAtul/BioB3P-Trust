#!/usr/bin/env python3
"""CPU-only independent verification of released predictions. Never loads or fits a model."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, confusion_matrix, brier_score_loss, f1_score
ROOT = Path(__file__).resolve().parents[1]
G4 = ROOT / 'results/BioB3P_Gate04_grouped_v1'
G2 = ROOT / 'results/BioB3P_Gate02_mpkwhd3b'
G5 = ROOT / 'evidence/gate05'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check(v, msg):
    if not v:
        raise RuntimeError(msg)

def close(a, b, msg, tol=1e-10):
    check(np.allclose(a, b, rtol=0, atol=tol, equal_nan=True), msg)

def load(p):
    return pd.read_csv(p, float_precision='round_trip')

def tmcc(se, sp):
    t = (se + 1 - sp) / 2
    n = 1 - t
    den = np.sqrt(t * n)
    return np.divide((se + sp - 1) / 2, den, out=np.zeros_like(den, dtype=float), where=den > 0)

def target_threshold(y, p):
    order = np.argsort(-p, kind='mergesort')
    s = p[order]
    a = y[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    se = np.r_[0, np.cumsum(a)[ends] / a.sum()]
    sp = np.r_[1, 1 - np.cumsum(1 - a)[ends] / (len(a) - a.sum())]
    th = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    # Retain the original arithmetic order for exact threshold ties.
    tp = 0.5 * se
    fn = 0.5 * (1 - se)
    tn = 0.5 * sp
    fp = 0.5 * (1 - sp)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    v = np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den), where=den > 0)
    i = max(range(len(th)), key=lambda j: (float(v[j]), -abs(float(th[j]) - 0.5), -float(th[j])))
    return (th[i], v[i])

def metrics(y, p, d):
    tn, fp, fn, tp = confusion_matrix(y, d, labels=[0, 1]).ravel()
    se = tp / (tp + fn)
    sp = tn / (tn + fp)
    return dict(n=len(y), positive=int(y.sum()), tn=tn, fp=fp, fn=fn, tp=tp, mcc=matthews_corrcoef(y, d), target_mcc=float(tmcc(se, sp)), auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), target_auprc=average_precision_score(y, p, sample_weight=np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))), sensitivity=se, specificity=sp, balanced_accuracy=(se + sp) / 2, f1=f1_score(y, d), brier=brier_score_loss(y, p))

def verify():
    r = json.loads((G4 / 'report.json').read_text())
    l = json.loads((G4 / 'lock.json').read_text())
    check(sha(G4 / 'lock.json') == r['lock_sha256'], 'Gate04 lock')
    for n, h in r['output_sha256'].items():
        check(sha(G4 / n) == h, n)
    for n, h in l['splits'].items():
        check(sha(G2 / n) == h, n)
    a = json.loads((G5 / 'report.json').read_text())
    for n, h in a['output_sha256'].items():
        check(sha(G5 / n) == h, n)
    group = load(G2 / 'groups.csv').sort_values('row_index')
    folds = load(G2 / 'outer_folds.csv').sort_values('row_index')
    ins = load(G2 / 'inner_folds.csv')
    n = len(group)
    y = group.label.to_numpy(int)
    g = group.group.to_numpy(int)
    f = folds.outer_fold.to_numpy(int)
    check(n == 7121 and y.sum() == 341 and (len(set(g)) == 5331) and np.array_equal(group.row_index, np.arange(n)), 'Group manifest')
    check(np.array_equal(folds.row_index, np.arange(n)), 'Fold rows')
    for k in range(1, 6):
        check(not set(g[f == k]) & set(g[f != k]), 'Outer overlap')
        s = ins[ins.outer_fold == k].sort_values('row_index')
        check(np.array_equal(s.row_index, np.flatnonzero(f != k)), 'Inner partition coverage')
        for j in range(1, 4):
            check(not set(g[s.loc[s.inner_fold == j, 'row_index']]) & set(g[s.loc[s.inner_fold != j, 'row_index']]), 'Inner overlap')
    out = load(G4 / 'outer_oof.csv')
    inner = load(G4 / 'inner_oof.csv')
    summary = load(G4 / 'summary.csv').set_index('branch')
    fm = load(G4 / 'fold_metrics.csv').set_index(['branch', 'outer_fold'])
    branches = l['branches']
    check(len(out) == 35605 and len(inner) == 142420, 'Prediction counts')
    arrays = {}
    for b in branches:
        x = out[out.branch == b].sort_values('row_index')
        p = x.probability.to_numpy()
        d = x.decision.to_numpy(int)
        check(np.array_equal(x.row_index, np.arange(n)) and np.array_equal(x.label, y) and np.array_equal(x.group, g) and np.array_equal(x.outer_fold, f), 'OOF row alignment')
        check(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), 'Probability range')
        for k in range(1, 6):
            s = inner[(inner.branch == b) & (inner.outer_fold == k)].sort_values('row_index')
            expected = ins[ins.outer_fold == k].sort_values('row_index')
            check(np.array_equal(s.row_index, expected.row_index) and np.array_equal(s.inner_fold, expected.inner_fold) and np.array_equal(s.label, y[s.row_index]), 'Inner row alignment')
            t, v = target_threshold(s.label.to_numpy(), s.probability.to_numpy())
            close(t, fm.loc[(b, k), 'threshold'], 'Threshold drift')
            close(v, fm.loc[(b, k), 'inner_target_mcc'], 'Inner target MCC drift')
            m = f == k
            check(np.array_equal(d[m], p[m] >= t), 'Decision drift')
            close(x.threshold.to_numpy()[m], t, 'Threshold column drift')
            for key, val in metrics(y[m], p[m], d[m]).items():
                close(val, fm.loc[(b, k), key], f'{b} fold {k}: {key}')
        for key, val in metrics(y, p, d).items():
            close(val, summary.loc[b, 'pooled_' + key], f'{b} pooled: {key}')
        arrays[b] = (p, d)
    prot = load(ROOT / 'evidence/numeric_projections/protected_frozen_scores.csv')
    yp = prot.label.to_numpy()
    pp = prot.ensemble_probability.to_numpy()
    dp = prot.predicted_positive.to_numpy()
    check(len(yp) == 170 and yp.sum() == 85, 'Protected cohort')
    close(prot[[f'prob_seed_{s}' for s in (101, 202, 303, 404, 505)]].mean(axis=1), pp, 'Protected averaging')
    check(np.array_equal(dp, pp >= 0.050780270248651505), 'Protected threshold')
    pm = metrics(yp, pp, dp)
    check((pm['tp'], pm['tn'], pm['fp'], pm['fn']) == (73, 78, 7, 12), 'Protected confusion')
    official = json.loads((ROOT / 'results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_METRICS.json').read_text())['point_metrics']
    for k in ('mcc', 'auroc', 'auprc', 'sensitivity', 'specificity', 'balanced_accuracy', 'brier', 'f1'):
        close(pm[k], official[k], 'Protected ' + k)
    sim = load(G5 / 'protected_similarity_neighbors.csv').sort_values('protected_row_index')
    check(np.array_equal(sim.label, yp) and np.array_equal(sim.predicted_positive, dp), 'Protected similarity rows')
    close(sim.probability, pp, 'Protected similarity scores')
    check((sim.any_max_identity_identity >= 0.8).sum() == 54 and (sim.any_max_score_identity >= 0.8).sum() == 51, 'Similarity counts')
    print('SAVED_RESULTS_PASS: 25 thresholds, 25 fold metrics, five pooled branches, 170 protected numeric predictions, Gate04/Gate05 output hashes and group partitions verified.')
    return (y, g, arrays)
if __name__ == '__main__':
    verify()
