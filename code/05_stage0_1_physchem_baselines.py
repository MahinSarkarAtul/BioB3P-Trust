#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 0/1 baseline screen

Purpose
-------
Run leakage-safe internal cross-validation on B-PRIMARY *training pool only*.

This script DOES NOT read B3BPFN test_pos.fasta or test_neg.fasta.
It performs:
  1. length-only logistic regression
  2. compact biology logistic regression
  3. full compact physicochemical logistic regression
  4. full compact physicochemical XGBoost
  5. one shuffled-label sanity control

All scaling and threshold selection occur inside the outer-training fold.
No feature selection is performed.
The protected B-PRIMARY test remains untouched.

Outputs
-------
results/phase1/baseline_cv_metrics.csv
results/phase1/baseline_oof_predictions.csv
results/phase1/baseline_summary.json
results/phase1/physchem_feature_manifest.csv
results/phase1/b_primary_train_features.csv

Requirements
------------
biopython
numpy
pandas
scikit-learn
xgboost
"""

from pathlib import Path
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    import xgboost
except ImportError:
    print(
        "ERROR: xgboost is not installed.\n"
        "Install it in the active environment with:\n"
        "  python -m pip install xgboost\n",
        file=sys.stderr,
    )
    raise


PROJECT = Path.home() / "BioB3P_Trust"
B3S = PROJECT / "external_repos" / "B3BPFN" / "data" / "final_model_split"
OUT = PROJECT / "results" / "phase1"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_POS = B3S / "train_pos.fasta"
TRAIN_NEG = B3S / "train_neg_pool.fasta"

# These are deliberately never parsed by this script.
PROTECTED_TEST_POS = B3S / "test_pos.fasta"
PROTECTED_TEST_NEG = B3S / "test_neg.fasta"

SEEDS = [101, 202, 303]
N_OUTER = 5
N_INNER = 3

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = set("AVILMFWY")
POLAR = set("STNQCY")
AROMATIC = set("FWY")
POSITIVE_RES = set("KRH")
NEGATIVE_RES = set("DE")

THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)


def canonical(seq):
    return "".join(str(seq).split()).upper()


def seq_sha(seq):
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def read_train_fasta(path, label):
    rows = []
    for idx, rec in enumerate(SeqIO.parse(str(path), "fasta")):
        s = canonical(rec.seq)
        if not s:
            raise ValueError(f"Empty sequence in {path}, row {idx}")
        if not set(s).issubset(VALID_AA):
            bad = sorted(set(s) - VALID_AA)
            raise ValueError(
                f"Non-standard residues {bad} in {path}, row {idx}, sequence={s}"
            )
        rows.append(
            {
                "source_file": str(path.relative_to(PROJECT)),
                "source_index": idx,
                "id": rec.id,
                "sequence": s,
                "sha256": seq_sha(s),
                "label": int(label),
            }
        )
    return rows


def frac(seq, residues):
    return sum(aa in residues for aa in seq) / len(seq)


def compute_features(seq):
    pa = ProteinAnalysis(seq)
    length = len(seq)
    charge = float(pa.charge_at_pH(7.4))
    mw = float(pa.molecular_weight())
    pI = float(pa.isoelectric_point())
    gravy = float(pa.gravy())

    return {
        "length": float(length),
        "molecular_weight": mw,
        "net_charge_pH7_4": charge,
        "charge_density_pH7_4": charge / length,
        "isoelectric_point": pI,
        "gravy": gravy,
        "aromatic_fraction": frac(seq, AROMATIC),
        "hydrophobic_fraction": frac(seq, HYDROPHOBIC),
        "polar_fraction": frac(seq, POLAR),
        "positive_residue_fraction": frac(seq, POSITIVE_RES),
        "negative_residue_fraction": frac(seq, NEGATIVE_RES),
        "proline_fraction": seq.count("P") / length,
        "glycine_fraction": seq.count("G") / length,
    }


FEATURE_GROUPS = {
    "length_only": [
        "length",
    ],
    "biology_4": [
        "length",
        "net_charge_pH7_4",
        "gravy",
        "aromatic_fraction",
    ],
    "physchem_full": [
        "length",
        "molecular_weight",
        "net_charge_pH7_4",
        "charge_density_pH7_4",
        "isoelectric_point",
        "gravy",
        "aromatic_fraction",
        "hydrophobic_fraction",
        "polar_fraction",
        "positive_residue_fraction",
        "negative_residue_fraction",
        "proline_fraction",
        "glycine_fraction",
    ],
}


def make_logistic(seed):
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=seed,
                ),
            ),
        ]
    )


def make_xgb(seed, y_train):
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = n_neg / n_pos

    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        min_child_weight=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=max(1, min(16, (PROJECT.stat().st_dev if False else 16))),
        tree_method="hist",
        verbosity=0,
    )


def metric_dict(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1],
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")

    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def choose_threshold(y_true, prob):
    best = None

    for t in THRESHOLD_GRID:
        pred = (prob >= t).astype(int)
        mcc = matthews_corrcoef(y_true, pred)

        candidate = (float(mcc), -abs(float(t) - 0.5), float(t))
        if best is None or candidate > best[0]:
            best = (candidate, float(t))

    return best[1]


def fit_predict_model(model_name, X_train, y_train, X_val, seed):
    if model_name == "logistic":
        model = make_logistic(seed)
    elif model_name == "xgboost":
        model = make_xgb(seed, y_train)
    else:
        raise ValueError(model_name)

    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1], model


def inner_oof_threshold(model_name, X, y, seed):
    inner = StratifiedKFold(
        n_splits=N_INNER,
        shuffle=True,
        random_state=seed + 10000,
    )

    prob = np.full(len(y), np.nan, dtype=float)

    for inner_fold, (tr, va) in enumerate(inner.split(X, y)):
        p, _ = fit_predict_model(
            model_name,
            X[tr],
            y[tr],
            X[va],
            seed + 1000 + inner_fold,
        )
        prob[va] = p

    if np.isnan(prob).any():
        raise RuntimeError("Inner OOF probabilities contain NaN.")

    return choose_threshold(y, prob)


def run_outer_cv(df, feature_names, model_name, experiment_name, labels=None):
    X = df[feature_names].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int) if labels is None else np.asarray(labels, dtype=int)

    all_metrics = []
    all_predictions = []

    for seed in SEEDS:
        outer = StratifiedKFold(
            n_splits=N_OUTER,
            shuffle=True,
            random_state=seed,
        )

        for fold, (tr, va) in enumerate(outer.split(X, y), start=1):
            X_tr, X_va = X[tr], X[va]
            y_tr, y_va = y[tr], y[va]

            threshold = inner_oof_threshold(
                model_name,
                X_tr,
                y_tr,
                seed + fold * 100,
            )

            prob, _ = fit_predict_model(
                model_name,
                X_tr,
                y_tr,
                X_va,
                seed + fold,
            )

            md = metric_dict(y_va, prob, threshold)
            md.update(
                {
                    "experiment": experiment_name,
                    "model_family": model_name,
                    "seed": seed,
                    "fold": fold,
                    "n_train": len(tr),
                    "n_val": len(va),
                    "n_train_positive": int(np.sum(y_tr == 1)),
                    "n_train_negative": int(np.sum(y_tr == 0)),
                    "n_val_positive": int(np.sum(y_va == 1)),
                    "n_val_negative": int(np.sum(y_va == 0)),
                    "feature_count": len(feature_names),
                    "features": ";".join(feature_names),
                }
            )
            all_metrics.append(md)

            for local_idx, global_idx in enumerate(va):
                all_predictions.append(
                    {
                        "experiment": experiment_name,
                        "model_family": model_name,
                        "seed": seed,
                        "fold": fold,
                        "row_index": int(global_idx),
                        "sha256": df.iloc[global_idx]["sha256"],
                        "sequence": df.iloc[global_idx]["sequence"],
                        "true_label": int(y_va[local_idx]),
                        "probability": float(prob[local_idx]),
                        "threshold": float(threshold),
                        "predicted_label": int(prob[local_idx] >= threshold),
                    }
                )

    return all_metrics, all_predictions


def summarize(metrics):
    df = pd.DataFrame(metrics)
    summary = {}

    metric_cols = [
        "mcc",
        "auprc",
        "auroc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "threshold",
    ]

    for experiment, sub in df.groupby("experiment", sort=False):
        item = {
            "runs": int(len(sub)),
            "metric_mean": {},
            "metric_sd": {},
        }
        for col in metric_cols:
            item["metric_mean"][col] = float(sub[col].mean())
            item["metric_sd"][col] = float(sub[col].std(ddof=1))
        summary[experiment] = item

    return summary


def main():
    print("=" * 100)
    print("BioB3P-Trust — Stage 0/1 Leakage-Safe PhysChem Baselines")
    print("=" * 100)
    print("PRIMARY DEVELOPMENT DATA: B3BPFN TRAINING POOL ONLY")
    print("PROTECTED TEST FILES ARE NOT READ BY THIS SCRIPT.")
    print(f"protected test pos: {PROTECTED_TEST_POS}")
    print(f"protected test neg: {PROTECTED_TEST_NEG}")
    print()

    rows = read_train_fasta(TRAIN_POS, 1) + read_train_fasta(TRAIN_NEG, 0)
    df = pd.DataFrame(rows)

    if df["sha256"].duplicated().any():
        raise RuntimeError("Unexpected exact duplicates inside B-PRIMARY training pool.")
    if set(df["label"].unique()) != {0, 1}:
        raise RuntimeError("Unexpected label set.")

    features = pd.DataFrame(
        [compute_features(s) for s in df["sequence"]]
    )
    df = pd.concat([df.reset_index(drop=True), features], axis=1)

    print("Training rows :", len(df))
    print("Positive      :", int((df.label == 1).sum()))
    print("Negative      :", int((df.label == 0).sum()))
    print("XGBoost       :", xgboost.__version__)
    print("Seeds         :", SEEDS)
    print("Outer CV      :", N_OUTER)
    print("Inner CV      :", N_INNER)
    print()

    feature_csv = OUT / "b_primary_train_features.csv"
    df.to_csv(feature_csv, index=False)

    manifest_rows = []
    for group, names in FEATURE_GROUPS.items():
        for order, name in enumerate(names, start=1):
            manifest_rows.append(
                {
                    "feature_group": group,
                    "feature_order": order,
                    "feature_name": name,
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        OUT / "physchem_feature_manifest.csv",
        index=False,
    )

    experiments = [
        ("length_logistic", "logistic", FEATURE_GROUPS["length_only"]),
        ("biology4_logistic", "logistic", FEATURE_GROUPS["biology_4"]),
        ("physchem_logistic", "logistic", FEATURE_GROUPS["physchem_full"]),
        ("physchem_xgboost", "xgboost", FEATURE_GROUPS["physchem_full"]),
    ]

    all_metrics = []
    all_predictions = []

    for experiment, model_name, feature_names in experiments:
        print(f"RUNNING: {experiment}")
        m, p = run_outer_cv(
            df,
            feature_names,
            model_name,
            experiment,
        )
        all_metrics.extend(m)
        all_predictions.extend(p)

        sdf = pd.DataFrame(m)
        print(
            f"  MCC={sdf.mcc.mean():.4f} ± {sdf.mcc.std(ddof=1):.4f} | "
            f"AUPRC={sdf.auprc.mean():.4f} ± {sdf.auprc.std(ddof=1):.4f} | "
            f"AUROC={sdf.auroc.mean():.4f} ± {sdf.auroc.std(ddof=1):.4f}"
        )

    # One shuffled-label sanity control.
    # Use a fixed RNG and the full compact physchem logistic model.
    rng = np.random.default_rng(90901)
    shuffled = df["label"].to_numpy(dtype=int).copy()
    rng.shuffle(shuffled)

    print("RUNNING: physchem_logistic_LABEL_PERMUTATION_SANITY")
    m, p = run_outer_cv(
        df,
        FEATURE_GROUPS["physchem_full"],
        "logistic",
        "physchem_logistic_LABEL_PERMUTATION_SANITY",
        labels=shuffled,
    )
    all_metrics.extend(m)
    all_predictions.extend(p)

    sdf = pd.DataFrame(m)
    print(
        f"  MCC={sdf.mcc.mean():.4f} ± {sdf.mcc.std(ddof=1):.4f} | "
        f"AUPRC={sdf.auprc.mean():.4f} ± {sdf.auprc.std(ddof=1):.4f} | "
        f"AUROC={sdf.auroc.mean():.4f} ± {sdf.auroc.std(ddof=1):.4f}"
    )

    metrics_df = pd.DataFrame(all_metrics)
    pred_df = pd.DataFrame(all_predictions)

    metrics_path = OUT / "baseline_cv_metrics.csv"
    pred_path = OUT / "baseline_oof_predictions.csv"
    summary_path = OUT / "baseline_summary.json"

    metrics_df.to_csv(metrics_path, index=False)
    pred_df.to_csv(pred_path, index=False)

    summary = {
        "status": "COMPLETE",
        "protected_test_read": False,
        "development_dataset": {
            "name": "B_PRIMARY_B3BPFN_training_pool",
            "rows": int(len(df)),
            "positive": int((df.label == 1).sum()),
            "negative": int((df.label == 0).sum()),
        },
        "cv": {
            "outer_folds": N_OUTER,
            "inner_folds_for_threshold_selection": N_INNER,
            "seeds": SEEDS,
            "threshold_rule": "maximize MCC on inner out-of-fold training predictions only",
        },
        "feature_groups": FEATURE_GROUPS,
        "experiments": summarize(all_metrics),
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xgboost": xgboost.__version__,
        },
        "notes": [
            "No protected B3BPFN test FASTA was parsed.",
            "No feature selection was performed.",
            "Scaling was fit inside each training fold only.",
            "Thresholds were selected using inner OOF predictions from outer-training data only.",
            "The label-permutation experiment is a sanity control and not a production model.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 100)
    print("STAGE 0/1 COMPLETE")
    print("=" * 100)
    print(metrics_path)
    print(pred_path)
    print(summary_path)
    print(feature_csv)
    print(OUT / "physchem_feature_manifest.csv")
    print()
    print("PROTECTED B-PRIMARY TEST REMAINS UNTOUCHED.")


if __name__ == "__main__":
    main()
