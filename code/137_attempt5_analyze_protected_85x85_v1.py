#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    matthews_corrcoef, roc_auc_score, average_precision_score,
    balanced_accuracy_score, precision_score, recall_score,
    f1_score, brier_score_loss, log_loss, confusion_matrix
)

import attempt5_final_protected_common_v1 as c

BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20260830

def metric_row(y, p, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    spec = tn / (tn + fp)
    sens = tp / (tp + fn)
    ece, _ = c.stable_ece(y, p, bins=10)
    return {
        "mcc": float(matthews_corrcoef(y, pred)),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.column_stack([1-p,p]), labels=[0,1])),
        "ece_10bin": float(ece),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.load_final_lock(root)
    pa = c.read_json(c.require(root / c.PROTECTED_PRED_AUDIT_REL))
    pred_path = c.require(root / c.PROTECTED_PRED_REL)
    if pa.get("status") != "PASS":
        raise c.FinalError("Protected prediction audit is not PASS")
    if pa.get("final_lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.FinalError("Protected prediction not bound to final lock")
    if pa.get("prediction_csv_sha256") != c.sha256_file(pred_path):
        raise c.FinalError("Protected prediction CSV hash drift")

    df = pd.read_csv(pred_path)
    if len(df) != 170:
        raise c.FinalError("Protected prediction row count drift")

    y = df.label.astype(int).to_numpy()
    p = df.ensemble_probability.astype(float).to_numpy()
    pred = df.predicted_positive.astype(int).to_numpy()

    point = metric_row(y, p, pred)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rows = []
    for b in range(BOOTSTRAP):
        ix = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        yy, pp, dd = y[ix], p[ix], pred[ix]
        r = metric_row(yy, pp, dd)
        r["bootstrap_index"] = b
        rows.append(r)
    boot = pd.DataFrame(rows)
    c.atomic_csv(root / c.PROTECTED_BOOTSTRAP_REL, boot)

    cis = {}
    for k in [
        "mcc","auroc","auprc","balanced_accuracy","sensitivity",
        "specificity","precision","f1","brier","log_loss","ece_10bin"
    ]:
        vals = boot[k].to_numpy(float)
        cis[k] = {
            "low_95": float(np.quantile(vals, 0.025)),
            "high_95": float(np.quantile(vals, 0.975)),
        }

    metrics = {
        "stage": "attempt5_protected_85x85_once_v1",
        "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "final_lock_payload_sha256": lock["lock_payload_sha256"],
        "prediction_csv_sha256": c.sha256_file(pred_path),
        "n": 170,
        "positive": 85,
        "negative": 85,
        "frozen_threshold": c.EXPECTED_THRESHOLD,
        "frozen_threshold_hex": c.EXPECTED_THRESHOLD_HEX,
        "point_metrics": point,
        "bootstrap": {
            "n_replicates": BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "resampling": "paired class-stratified peptide-level bootstrap",
            "ci_percentile": [2.5,97.5],
            "confidence_intervals": cis,
        },
        "published_direct_comparator_context": {
            "B3BPFN_reported_mcc": 0.8127,
            "B3BPFN_reported_auroc": 0.9460,
            "B3BPFN_reported_sensitivity": 0.9294,
            "B3BPFN_reported_specificity": 0.8824,
        },
        "decision_rules": {
            "no_protected_tuning": True,
            "no_post_result_model_change": True,
            "performance_search_remains_closed": True,
        },
        "scientific_decision": "PROTECTED_85X85_ONE_TIME_EVALUATION_COMPLETE",
    }
    c.atomic_json(root / c.PROTECTED_METRICS_REL, metrics)

    print("ATTEMPT5 PROTECTED 85+85 FINAL ANALYSIS: PASS")
    print(f"MCC                        : {point['mcc']:.6f}")
    print(f"AUROC                      : {point['auroc']:.6f}")
    print(f"AUPRC                      : {point['auprc']:.6f}")
    print(f"Balanced accuracy          : {point['balanced_accuracy']:.6f}")
    print(f"Sensitivity                : {point['sensitivity']:.6f}")
    print(f"Specificity                : {point['specificity']:.6f}")
    print(f"Precision                  : {point['precision']:.6f}")
    print(f"F1                         : {point['f1']:.6f}")
    print(f"Brier                      : {point['brier']:.6f}")
    print(f"ECE-10                     : {point['ece_10bin']:.6f}")
    print(f"Confusion TN/FP/FN/TP      : {point['tn']}/{point['fp']}/{point['fn']}/{point['tp']}")
    print("Bootstrap                  : 10000 class-stratified replicates")
    print("Protected tuning           : NONE")
    print("Post-result model change   : FORBIDDEN")
    print("Scientific decision        : PROTECTED_85X85_ONE_TIME_EVALUATION_COMPLETE")

if __name__ == "__main__":
    main()
