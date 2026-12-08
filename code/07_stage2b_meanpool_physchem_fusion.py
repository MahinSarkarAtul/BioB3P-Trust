#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 2B
Frozen ESM2 mean-pool / PhysChem complementarity screen.

Experiments:
1) ESM2 meanpool -> XGBoost
2) ESM2 meanpool + PhysChem -> balanced logistic regression
3) ESM2 meanpool + PhysChem -> XGBoost

Only B-PRIMARY training-pool artifacts are used.
The protected B3BPFN test FASTAs are never parsed.

Progress output shows current experiment, seed/fold, percent, elapsed and ETA.
"""

from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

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
    print("ERROR: xgboost is required.", file=sys.stderr)
    raise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from progress_utils import Progress

PROJECT = Path.home() / "BioB3P_Trust"
CACHE = PROJECT / "cache" / "esm2_150m"
PHASE1 = PROJECT / "results" / "phase1"
OUT = PROJECT / "results" / "phase2b_fusion"
OUT.mkdir(parents=True, exist_ok=True)

POOLED_PATH = CACHE / "b_primary_train_meanpool.npy"
ESM_MANIFEST_PATH = CACHE / "b_primary_train_manifest.csv"
PHYS_PATH = PHASE1 / "b_primary_train_features.csv"

# Declared for audit reporting only. Never opened.
PROTECTED_TEST_POS = (
    PROJECT / "external_repos" / "B3BPFN" / "data" /
    "final_model_split" / "test_pos.fasta"
)
PROTECTED_TEST_NEG = (
    PROJECT / "external_repos" / "B3BPFN" / "data" /
    "final_model_split" / "test_neg.fasta"
)

SEEDS = [101, 202, 303]
N_OUTER = 5
N_INNER = 3
THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)

PHYS_FEATURES = [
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
]


def sha256_file(path: Path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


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
        scale_pos_weight=n_neg / n_pos,
        random_state=seed,
        n_jobs=min(16, os.cpu_count() or 1),
        tree_method="hist",
        verbosity=0,
    )


def fit_predict(model_name, X_train, y_train, X_val, seed):
    if model_name == "logistic":
        model = make_logistic(seed)
    elif model_name == "xgboost":
        model = make_xgb(seed, y_train)
    else:
        raise ValueError(model_name)

    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1]


def choose_threshold(y_true, prob):
    best_key = None
    best_t = None
    for t in THRESHOLD_GRID:
        pred = (prob >= t).astype(int)
        mcc = float(matthews_corrcoef(y_true, pred))
        key = (mcc, -abs(float(t) - 0.5), float(t))
        if best_key is None or key > best_key:
            best_key = key
            best_t = float(t)
    return best_t


def inner_oof_threshold(model_name, X, y, seed):
    cv = StratifiedKFold(
        n_splits=N_INNER,
        shuffle=True,
        random_state=seed + 10000,
    )
    prob = np.full(len(y), np.nan)

    for inner_fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        prob[va] = fit_predict(
            model_name,
            X[tr],
            y[tr],
            X[va],
            seed + inner_fold,
        )

    if np.isnan(prob).any():
        raise RuntimeError("Inner OOF probability contains NaN.")

    return choose_threshold(y, prob)


def metric_dict(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred)
        ),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else math.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else math.nan,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def validate_inputs():
    needed = [POOLED_PATH, ESM_MANIFEST_PATH, PHYS_PATH]
    for p in needed:
        if not p.exists():
            raise FileNotFoundError(p)

    esm_manifest = pd.read_csv(ESM_MANIFEST_PATH)
    phys = pd.read_csv(PHYS_PATH)
    pooled = np.load(POOLED_PATH)

    if pooled.shape[0] != len(esm_manifest):
        raise RuntimeError("ESM pooled row count != ESM manifest row count.")
    if len(phys) != len(esm_manifest):
        raise RuntimeError("PhysChem row count != ESM manifest row count.")
    if esm_manifest["sha256"].tolist() != phys["sha256"].tolist():
        raise RuntimeError(
            "Sequence hash/order mismatch between ESM and PhysChem artifacts."
        )
    if pooled.shape[1] != 640:
        raise RuntimeError(
            f"Expected ESM2-150M dimension 640, got {pooled.shape[1]}."
        )
    if phys["sha256"].duplicated().any():
        raise RuntimeError("Unexpected duplicate sequence hashes.")

    labels_a = esm_manifest["label"].to_numpy(dtype=int)
    labels_b = phys["label"].to_numpy(dtype=int)
    if not np.array_equal(labels_a, labels_b):
        raise RuntimeError("Label mismatch between cached artifacts.")

    return pooled.astype(np.float32), phys, esm_manifest, labels_a


def run_experiment(name, model_name, X, y, manifest):
    print()
    print("=" * 100)
    print("RUNNING:", name)
    print("model family:", model_name)
    print("features:", X.shape)
    print("=" * 100)

    total_outer_units = len(SEEDS) * N_OUTER
    prog = Progress(total_outer_units, name)
    completed = 0

    metrics = []
    predictions = []

    start_exp = time.time()

    for seed_idx, seed in enumerate(SEEDS, start=1):
        outer = StratifiedKFold(
            n_splits=N_OUTER,
            shuffle=True,
            random_state=seed,
        )

        for fold, (tr, va) in enumerate(outer.split(X, y), start=1):
            unit_start = time.time()

            print(
                f"\n[{name}] seed {seed_idx}/{len(SEEDS)}={seed} "
                f"| outer fold {fold}/{N_OUTER}"
            )
            print(
                f"[{name}] selecting threshold with "
                f"{N_INNER}-fold inner OOF..."
            )

            threshold = inner_oof_threshold(
                model_name,
                X[tr],
                y[tr],
                seed + 100 * fold,
            )

            print(
                f"[{name}] fitting outer model "
                f"| selected threshold={threshold:.3f}"
            )

            prob = fit_predict(
                model_name,
                X[tr],
                y[tr],
                X[va],
                seed + fold,
            )

            md = metric_dict(y[va], prob, threshold)
            md.update(
                {
                    "experiment": name,
                    "model_family": model_name,
                    "seed": seed,
                    "fold": fold,
                    "n_train": int(len(tr)),
                    "n_val": int(len(va)),
                    "feature_dim": int(X.shape[1]),
                }
            )
            metrics.append(md)

            for local_idx, global_idx in enumerate(va):
                predictions.append(
                    {
                        "experiment": name,
                        "model_family": model_name,
                        "seed": seed,
                        "fold": fold,
                        "row_index": int(global_idx),
                        "sha256": manifest.iloc[global_idx]["sha256"],
                        "sequence": manifest.iloc[global_idx]["sequence"],
                        "true_label": int(y[va][local_idx]),
                        "probability": float(prob[local_idx]),
                        "threshold": float(threshold),
                        "predicted_label": int(
                            prob[local_idx] >= threshold
                        ),
                    }
                )

            completed += 1
            unit_elapsed = time.time() - unit_start
            prog.update(
                completed,
                detail=(
                    f"seed={seed} fold={fold}/{N_OUTER} "
                    f"| fold_time={unit_elapsed:.1f}s "
                    f"| MCC={md['mcc']:.3f} "
                    f"| AUPRC={md['auprc']:.3f}"
                ),
            )

    mdf = pd.DataFrame(metrics)
    elapsed = time.time() - start_exp
    print()
    print(
        f"[{name}] COMPLETE in {elapsed:.1f}s | "
        f"MCC={mdf.mcc.mean():.4f} ± {mdf.mcc.std(ddof=1):.4f} | "
        f"AUPRC={mdf.auprc.mean():.4f} ± {mdf.auprc.std(ddof=1):.4f} | "
        f"AUROC={mdf.auroc.mean():.4f} ± {mdf.auroc.std(ddof=1):.4f}"
    )

    return metrics, predictions


def main():
    print("=" * 100)
    print("BioB3P-Trust — Stage 2B Mean-Pool / PhysChem Fusion Screen")
    print("=" * 100)
    print("B-PRIMARY TRAINING POOL ONLY.")
    print("PROTECTED B3BPFN TEST FASTAs ARE NOT READ.")
    print("Protected test pos:", PROTECTED_TEST_POS)
    print("Protected test neg:", PROTECTED_TEST_NEG)
    print()

    pooled, phys, manifest, y = validate_inputs()
    X_phys = phys[PHYS_FEATURES].to_numpy(dtype=np.float32)
    X_fused = np.concatenate([pooled, X_phys], axis=1)

    print("Rows                :", len(y))
    print("Positive            :", int(np.sum(y == 1)))
    print("Negative            :", int(np.sum(y == 0)))
    print("ESM meanpool shape  :", pooled.shape)
    print("PhysChem shape      :", X_phys.shape)
    print("Fused shape         :", X_fused.shape)
    print("XGBoost             :", xgboost.__version__)
    print("Seeds               :", SEEDS)
    print("Outer folds         :", N_OUTER)
    print("Inner folds         :", N_INNER)
    print()
    print("INPUT SHA256")
    print(" pooled :", sha256_file(POOLED_PATH))
    print(" manifest:", sha256_file(ESM_MANIFEST_PATH))
    print(" physchem:", sha256_file(PHYS_PATH))

    experiments = [
        (
            "esm2_meanpool_xgboost",
            "xgboost",
            pooled,
        ),
        (
            "esm2_meanpool_plus_physchem_logistic",
            "logistic",
            X_fused,
        ),
        (
            "esm2_meanpool_plus_physchem_xgboost",
            "xgboost",
            X_fused,
        ),
    ]

    all_metrics = []
    all_predictions = []

    overall = Progress(len(experiments), "STAGE2B OVERALL")

    for exp_idx, (name, model_name, X) in enumerate(experiments, start=1):
        m, p = run_experiment(
            name,
            model_name,
            X,
            y,
            manifest,
        )
        all_metrics.extend(m)
        all_predictions.extend(p)
        overall.update(
            exp_idx,
            detail=f"finished {name}",
        )

    metrics_df = pd.DataFrame(all_metrics)
    pred_df = pd.DataFrame(all_predictions)

    metrics_path = OUT / "stage2b_cv_metrics.csv"
    pred_path = OUT / "stage2b_oof_predictions.csv"
    summary_path = OUT / "stage2b_summary.json"

    metrics_df.to_csv(metrics_path, index=False)
    pred_df.to_csv(pred_path, index=False)

    summary = {
        "status": "COMPLETE",
        "protected_test_read": False,
        "rows": int(len(y)),
        "positive": int(np.sum(y == 1)),
        "negative": int(np.sum(y == 0)),
        "dimensions": {
            "esm_meanpool": int(pooled.shape[1]),
            "physchem": int(X_phys.shape[1]),
            "fused": int(X_fused.shape[1]),
        },
        "cv": {
            "seeds": SEEDS,
            "outer_folds": N_OUTER,
            "inner_folds": N_INNER,
            "threshold_rule":
                "maximize MCC on inner OOF outer-training predictions only",
        },
        "experiments": {},
        "input_hashes": {
            "esm_meanpool_npy": sha256_file(POOLED_PATH),
            "esm_manifest_csv": sha256_file(ESM_MANIFEST_PATH),
            "physchem_csv": sha256_file(PHYS_PATH),
        },
        "notes": [
            "Protected B3BPFN test FASTAs are not parsed.",
            "No new features were introduced.",
            "No feature selection was performed.",
            "XGBoost parameters match the frozen Stage 0/1 XGBoost setup.",
            "This is a complementarity screen before residue-aware sequence heads.",
        ],
    }

    for name, sub in metrics_df.groupby("experiment", sort=False):
        summary["experiments"][name] = {
            "runs": int(len(sub)),
            "mean": {
                c: float(sub[c].mean())
                for c in [
                    "mcc", "auprc", "auroc",
                    "balanced_accuracy", "sensitivity",
                    "specificity", "f1", "threshold",
                ]
            },
            "sd": {
                c: float(sub[c].std(ddof=1))
                for c in [
                    "mcc", "auprc", "auroc",
                    "balanced_accuracy", "sensitivity",
                    "specificity", "f1", "threshold",
                ]
            },
        }

    summary_path.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 100)
    print("STAGE 2B FINAL SUMMARY")
    print("=" * 100)
    for name, sub in metrics_df.groupby("experiment", sort=False):
        print(
            f"{name}\n"
            f"  MCC   = {sub.mcc.mean():.4f} ± {sub.mcc.std(ddof=1):.4f}\n"
            f"  AUPRC = {sub.auprc.mean():.4f} ± {sub.auprc.std(ddof=1):.4f}\n"
            f"  AUROC = {sub.auroc.mean():.4f} ± {sub.auroc.std(ddof=1):.4f}"
        )
    print()
    print("WROTE:")
    print(metrics_path)
    print(pred_path)
    print(summary_path)
    print()
    print("PROTECTED B-PRIMARY TEST REMAINS UNTOUCHED.")


if __name__ == "__main__":
    main()
