#!/usr/bin/env python3
"""
BioB3P-Trust — post-hoc protected-threshold oracle diagnostic v1.0

PURPOSE
-------
This script is deliberately POST-HOC and DIAGNOSTIC ONLY.

It uses the already-opened protected 85+85 labels and the already-frozen
ensemble probabilities to determine the threshold that maximizes MCC on
that same protected set.

Therefore:
- it is NOT a legitimate protected-test operating threshold;
- it MUST NOT replace the official frozen threshold/result;
- it MUST NOT be used for model selection, calibration, or a headline result;
- it answers only: "How much of the protected MCC gap is attributable to
  the operating threshold, given the frozen ranking?"

It writes only to:
  reports/attempt5_posthoc_protected_threshold_oracle_v1/

It does not alter locks, predictions, deployment preprocessors, model code,
or the official protected metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    matthews_corrcoef,
    confusion_matrix,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

PRED_REL = Path(
    "results/attempt5_protected_85x85_once_v1/"
    "PROTECTED_85X85_FROZEN_PREDICTIONS.csv"
)
METRICS_REL = Path(
    "results/attempt5_protected_85x85_once_v1/"
    "PROTECTED_85X85_METRICS.json"
)
LOCK_REL = Path(
    "locks/attempt5_final_preprotected_freeze_v1/"
    "ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json"
)

OUT_DIR_REL = Path("reports/attempt5_posthoc_protected_threshold_oracle_v1")
OUT_SUMMARY_REL = OUT_DIR_REL / "POSTHOC_THRESHOLD_ORACLE_SUMMARY.json"
OUT_CURVE_REL = OUT_DIR_REL / "POSTHOC_THRESHOLD_ORACLE_CURVE.csv"

FROZEN_THRESHOLD = 0.050780270248651505
FROZEN_THRESHOLD_HEX = "0x1.9ffdf20000000p-5"
EXPECTED_N = 170
EXPECTED_POS = 85
EXPECTED_NEG = 85
EXPECTED_OFFICIAL_MCC = 0.777817


class DiagnosticError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metrics_at(y, p, threshold):
    pred = (p >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "threshold_hex": float(threshold).hex(),
        "mcc": float(matthews_corrcoef(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "predicted_positive": int(pred.sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    pred_path = root / PRED_REL
    metrics_path = root / METRICS_REL
    lock_path = root / LOCK_REL

    for p in [pred_path, metrics_path, lock_path]:
        if not p.is_file():
            raise DiagnosticError(f"Missing required frozen artifact: {p}")

    df = pd.read_csv(pred_path)
    official = json.loads(metrics_path.read_text())
    lock = json.loads(lock_path.read_text())

    if len(df) != EXPECTED_N:
        raise DiagnosticError(f"Expected {EXPECTED_N} protected rows, found {len(df)}")

    y = df["label"].astype(int).to_numpy()
    p = df["ensemble_probability"].astype(float).to_numpy()

    if int((y == 1).sum()) != EXPECTED_POS or int((y == 0).sum()) != EXPECTED_NEG:
        raise DiagnosticError("Protected class counts drifted")

    if float(FROZEN_THRESHOLD).hex() != FROZEN_THRESHOLD_HEX:
        raise DiagnosticError("Frozen threshold hexadecimal contract drifted")

    official_mcc_file = float(official["point_metrics"]["mcc"])
    if abs(official_mcc_file - EXPECTED_OFFICIAL_MCC) > 5e-7:
        raise DiagnosticError(
            f"Official MCC drift: file={official_mcc_file:.12f}, "
            f"expected≈{EXPECTED_OFFICIAL_MCC:.6f}"
        )

    frozen = metrics_at(y, p, FROZEN_THRESHOLD)

    # Candidate thresholds: exact probability breakpoints plus midpoints.
    # Prediction rule is p >= threshold.
    vals = np.sort(np.unique(p))

    candidates = [np.nextafter(vals[0], -np.inf)]
    if len(vals) > 1:
        mids = vals[:-1] + (vals[1:] - vals[:-1]) / 2.0
        candidates.extend(mids.tolist())
    candidates.append(np.nextafter(vals[-1], np.inf))
    candidates.append(FROZEN_THRESHOLD)

    candidates = np.array(sorted(set(float(x) for x in candidates)), dtype=float)

    rows = [metrics_at(y, p, t) for t in candidates]
    curve = pd.DataFrame(rows)

    # Deterministic oracle choice:
    # 1) highest MCC
    # 2) if tied numerically, threshold closest to the frozen threshold
    # 3) then lower threshold for deterministic resolution.
    max_mcc = float(curve["mcc"].max())
    tol = 1e-15
    best_pool = curve[np.abs(curve["mcc"] - max_mcc) <= tol].copy()
    best_pool["distance_from_frozen"] = np.abs(
        best_pool["threshold"] - FROZEN_THRESHOLD
    )
    best_pool = best_pool.sort_values(
        ["distance_from_frozen", "threshold"],
        ascending=[True, True]
    )
    best = best_pool.iloc[0].to_dict()

    frozen_pred = (p >= FROZEN_THRESHOLD).astype(np.int8)
    oracle_pred = (p >= float(best["threshold"])).astype(np.int8)
    changed = int(np.sum(frozen_pred != oracle_pred))

    # Ranking metrics are threshold-independent.
    auroc = float(roc_auc_score(y, p))
    auprc = float(average_precision_score(y, p))

    summary = {
        "stage": "attempt5_posthoc_protected_threshold_oracle_v1",
        "status": "PASS",
        "scientific_status": "POSTHOC_DIAGNOSTIC_ONLY_NOT_VALID_PROTECTED_TUNING",
        "warning": (
            "The oracle threshold was selected using the protected 85+85 labels. "
            "It is not a legitimate protected operating threshold and must not replace "
            "the official frozen result."
        ),
        "input_artifacts": {
            str(PRED_REL): sha256_file(pred_path),
            str(METRICS_REL): sha256_file(metrics_path),
            str(LOCK_REL): sha256_file(lock_path),
            "final_lock_payload_sha256": lock.get("lock_payload_sha256"),
        },
        "protected_set": {
            "n": int(len(y)),
            "positive": int((y == 1).sum()),
            "negative": int((y == 0).sum()),
        },
        "ranking_metrics_unchanged": {
            "auroc": auroc,
            "auprc": auprc,
        },
        "official_frozen_result": frozen,
        "posthoc_oracle_result": {
            k: (int(v) if k in {
                "predicted_positive", "tn", "fp", "fn", "tp"
            } else float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in best.items()
            if k != "distance_from_frozen"
        },
        "diagnostic_deltas": {
            "mcc_oracle_minus_frozen": float(best["mcc"] - frozen["mcc"]),
            "sensitivity_oracle_minus_frozen": float(
                best["sensitivity"] - frozen["sensitivity"]
            ),
            "specificity_oracle_minus_frozen": float(
                best["specificity"] - frozen["specificity"]
            ),
            "predictions_changed": changed,
            "threshold_shift": float(best["threshold"] - FROZEN_THRESHOLD),
        },
        "interpretation_rules": [
            "Official protected MCC remains the frozen-threshold MCC.",
            "Oracle MCC may be reported only as a post-hoc threshold-sensitivity diagnostic.",
            "Do not compare oracle MCC to published protected-test MCC as if both were prospectively frozen.",
            "Do not update deployment threshold from this diagnostic.",
            "Do not retrain, recalibrate, or reselect the model based on this result.",
        ],
    }

    out_dir = root / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    curve.to_csv(
        root / OUT_CURVE_REL,
        index=False,
        float_format="%.17g"
    )
    (root / OUT_SUMMARY_REL).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    print("=" * 84)
    print("POST-HOC PROTECTED THRESHOLD ORACLE DIAGNOSTIC: PASS")
    print("=" * 84)
    print("STATUS                     : DIAGNOSTIC ONLY — NOT A VALID PROTECTED RESULT")
    print()
    print("OFFICIAL FROZEN RESULT")
    print(f"Threshold                  : {FROZEN_THRESHOLD:.17g}")
    print(f"MCC                        : {frozen['mcc']:.6f}")
    print(f"Sensitivity                : {frozen['sensitivity']:.6f}")
    print(f"Specificity                : {frozen['specificity']:.6f}")
    print(f"TN/FP/FN/TP                : {frozen['tn']}/{frozen['fp']}/{frozen['fn']}/{frozen['tp']}")
    print()
    print("POST-HOC ORACLE RESULT")
    print(f"Oracle threshold           : {float(best['threshold']):.17g}")
    print(f"Oracle MCC                 : {float(best['mcc']):.6f}")
    print(f"Oracle balanced accuracy   : {float(best['balanced_accuracy']):.6f}")
    print(f"Oracle sensitivity         : {float(best['sensitivity']):.6f}")
    print(f"Oracle specificity         : {float(best['specificity']):.6f}")
    print(f"Oracle precision           : {float(best['precision']):.6f}")
    print(f"Oracle F1                  : {float(best['f1']):.6f}")
    print(f"TN/FP/FN/TP                : {int(best['tn'])}/{int(best['fp'])}/{int(best['fn'])}/{int(best['tp'])}")
    print()
    print("DIAGNOSTIC CHANGE")
    print(f"Δ MCC                      : {float(best['mcc'] - frozen['mcc']):+.6f}")
    print(f"Predictions changed        : {changed}/170")
    print(f"AUROC (unchanged)          : {auroc:.6f}")
    print(f"AUPRC (unchanged)          : {auprc:.6f}")
    print()
    print("OFFICIAL RESULT REMAINS    : MCC = {:.6f}".format(frozen["mcc"]))
    print("DEPLOYMENT THRESHOLD       : UNCHANGED")
    print("MODEL                      : UNCHANGED")
    print("=" * 84)


if __name__ == "__main__":
    main()
