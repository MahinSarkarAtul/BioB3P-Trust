#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 2
Frozen ESM2-150M extraction + leakage-safe mean-pooling baseline.

This script:
- reads ONLY B3BPFN train_pos.fasta and train_neg_pool.fasta
- never parses the protected B3BPFN test FASTA files
- extracts residue representations from esm2_t30_150M_UR50D
- caches residue-level embeddings for later attention/BiGRU/BiMamba experiments
- computes mean-pooled embeddings
- evaluates a logistic-regression baseline with the same nested-threshold CV
  used in Stage 0/1

No PLM fine-tuning.
No feature selection.
No protected-test access.
"""

from pathlib import Path
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO

try:
    import esm
except ImportError:
    print(
        "ERROR: fair-esm is not installed.\n"
        "Install in the active environment with:\n"
        "  python -m pip install fair-esm\n",
        file=sys.stderr,
    )
    raise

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


PROJECT = Path.home() / "BioB3P_Trust"
B3S = PROJECT / "external_repos" / "B3BPFN" / "data" / "final_model_split"

TRAIN_POS = B3S / "train_pos.fasta"
TRAIN_NEG = B3S / "train_neg_pool.fasta"

# Protected files are declared only for reporting; they are NEVER opened.
PROTECTED_TEST_POS = B3S / "test_pos.fasta"
PROTECTED_TEST_NEG = B3S / "test_neg.fasta"

CACHE = PROJECT / "cache" / "esm2_150m"
RESULTS = PROJECT / "results" / "phase2_esm2"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "esm2_t30_150M_UR50D"
REP_LAYER = 30
SEEDS = [101, 202, 303]
N_OUTER = 5
N_INNER = 3
THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def canonical(seq):
    return "".join(str(seq).split()).upper()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_train(path, label):
    rows = []
    for idx, rec in enumerate(SeqIO.parse(str(path), "fasta")):
        s = canonical(rec.seq)
        if not s:
            raise RuntimeError(f"Empty sequence: {path} row={idx}")
        if not set(s).issubset(VALID_AA):
            raise RuntimeError(
                f"Non-standard amino acid(s) in {path} row={idx}: "
                f"{sorted(set(s)-VALID_AA)}"
            )
        rows.append(
            {
                "source_file": str(path.relative_to(PROJECT)),
                "source_index": idx,
                "record_id": rec.id,
                "sequence": s,
                "sha256": sha256_text(s),
                "length": len(s),
                "label": int(label),
            }
        )
    return rows


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_info():
    info = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime": torch.version.cuda,
        "device": "cpu",
        "gpu_name": None,
        "bf16_supported": False,
    }
    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def choose_batch_size():
    # Sequences are <= 50 aa. This is conservative for a 150M ESM2 model.
    # Override with BIOB3P_ESM_BATCH_SIZE if desired without editing the script.
    env = os.getenv("BIOB3P_ESM_BATCH_SIZE")
    if env is not None:
        return int(env)
    return 64 if torch.cuda.is_available() else 8


def load_model():
    if MODEL_NAME != "esm2_t30_150M_UR50D":
        raise RuntimeError("Unexpected model name.")
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    model.eval()
    return model, alphabet


def extract_embeddings(rows):
    pooled_path = CACHE / "b_primary_train_meanpool.npy"
    residue_path = CACHE / "b_primary_train_residue_fp16.pt"
    manifest_path = CACHE / "b_primary_train_manifest.csv"
    metadata_path = CACHE / "esm2_150m_cache_metadata.json"

    expected_hashes = [r["sha256"] for r in rows]

    if (
        pooled_path.exists()
        and residue_path.exists()
        and manifest_path.exists()
        and metadata_path.exists()
    ):
        manifest = pd.read_csv(manifest_path)
        if manifest["sha256"].tolist() != expected_hashes:
            raise RuntimeError(
                "Existing ESM2 cache manifest does not match the current "
                "B-PRIMARY training sequence order. Refusing cache reuse."
            )

        metadata = json.loads(metadata_path.read_text())
        if metadata.get("model_name") != MODEL_NAME:
            raise RuntimeError("Existing cache was produced by another model.")

        pooled = np.load(pooled_path)
        if pooled.shape[0] != len(rows):
            raise RuntimeError("Cached pooled row count mismatch.")

        print("REUSING VERIFIED ESM2 CACHE")
        print("  pooled :", pooled_path)
        print("  residue:", residue_path)
        return pooled.astype(np.float32), {
            "pooled_path": str(pooled_path),
            "residue_path": str(residue_path),
            "manifest_path": str(manifest_path),
            "metadata_path": str(metadata_path),
            "cache_reused": True,
        }

    model, alphabet = load_model()
    batch_converter = alphabet.get_batch_converter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    batch_size = choose_batch_size()
    use_bf16 = bool(
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    print("EXTRACTING ESM2 REPRESENTATIONS")
    print("  model       :", MODEL_NAME)
    print("  rep layer   :", REP_LAYER)
    print("  device      :", device)
    print("  batch size  :", batch_size)
    print("  bf16 autocast:", use_bf16)

    residue_embeddings = []
    pooled_rows = []

    start = time.time()

    with torch.inference_mode():
        for start_idx in range(0, len(rows), batch_size):
            batch_rows = rows[start_idx:start_idx + batch_size]
            batch = [
                (str(start_idx + j), r["sequence"])
                for j, r in enumerate(batch_rows)
            ]

            _, _, tokens = batch_converter(batch)
            tokens = tokens.to(device, non_blocking=True)

            if use_bf16:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                ):
                    result = model(
                        tokens,
                        repr_layers=[REP_LAYER],
                        return_contacts=False,
                    )
            else:
                result = model(
                    tokens,
                    repr_layers=[REP_LAYER],
                    return_contacts=False,
                )

            reps = result["representations"][REP_LAYER]

            for j, r in enumerate(batch_rows):
                length = r["length"]

                # token 0 is BOS. Residues occupy [1, length].
                residue = reps[j, 1:length + 1].detach().cpu()

                if residue.shape[0] != length:
                    raise RuntimeError(
                        f"Token/residue length mismatch at row {start_idx+j}"
                    )

                residue_f32 = residue.float()
                meanpool = residue_f32.mean(dim=0)

                pooled_rows.append(meanpool.numpy().astype(np.float32))
                residue_embeddings.append(residue_f32.to(torch.float16))

            completed = min(start_idx + batch_size, len(rows))
            elapsed = time.time() - start
            print(
                f"  {completed:5d}/{len(rows)} completed "
                f"| elapsed={elapsed:.1f}s"
            )

    pooled = np.stack(pooled_rows, axis=0)

    if pooled.shape[0] != len(rows):
        raise RuntimeError("Final pooled row count mismatch.")
    if len(residue_embeddings) != len(rows):
        raise RuntimeError("Final residue cache row count mismatch.")
    if not np.isfinite(pooled).all():
        raise RuntimeError("Non-finite value found in pooled ESM2 embeddings.")

    np.save(pooled_path, pooled)

    torch.save(
        {
            "model_name": MODEL_NAME,
            "representation_layer": REP_LAYER,
            "dtype": "float16",
            "sequence_sha256": expected_hashes,
            "sequence_lengths": [r["length"] for r in rows],
            "residue_embeddings": residue_embeddings,
        },
        residue_path,
    )

    pd.DataFrame(rows).to_csv(manifest_path, index=False)

    metadata = {
        "model_name": MODEL_NAME,
        "representation_layer": REP_LAYER,
        "rows": len(rows),
        "embedding_dimension": int(pooled.shape[1]),
        "meanpool_dtype": str(pooled.dtype),
        "residue_cache_dtype": "float16",
        "batch_size": batch_size,
        "device_info": device_info(),
        "sequence_order_sha256": sha256_text(
            "\n".join(expected_hashes)
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    return pooled, {
        "pooled_path": str(pooled_path),
        "residue_path": str(residue_path),
        "manifest_path": str(manifest_path),
        "metadata_path": str(metadata_path),
        "cache_reused": False,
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


def metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred)
        ),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else math.nan,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else math.nan,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def choose_threshold(y_true, prob):
    best = None
    best_t = None
    for t in THRESHOLD_GRID:
        pred = (prob >= t).astype(int)
        mcc = float(matthews_corrcoef(y_true, pred))
        key = (mcc, -abs(float(t) - 0.5), float(t))
        if best is None or key > best:
            best = key
            best_t = float(t)
    return best_t


def inner_threshold(X, y, seed):
    cv = StratifiedKFold(
        n_splits=N_INNER,
        shuffle=True,
        random_state=seed + 10000,
    )
    prob = np.full(len(y), np.nan, dtype=float)

    for inner_fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        model = make_logistic(seed + inner_fold)
        model.fit(X[tr], y[tr])
        prob[va] = model.predict_proba(X[va])[:, 1]

    if np.isnan(prob).any():
        raise RuntimeError("NaN in inner OOF probabilities.")

    return choose_threshold(y, prob)


def run_cv(X, y, rows):
    metric_rows = []
    prediction_rows = []

    for seed in SEEDS:
        outer = StratifiedKFold(
            n_splits=N_OUTER,
            shuffle=True,
            random_state=seed,
        )

        for fold, (tr, va) in enumerate(outer.split(X, y), start=1):
            threshold = inner_threshold(
                X[tr],
                y[tr],
                seed + 100 * fold,
            )

            model = make_logistic(seed + fold)
            model.fit(X[tr], y[tr])
            prob = model.predict_proba(X[va])[:, 1]

            md = metrics(y[va], prob, threshold)
            md.update(
                {
                    "experiment": "esm2_150m_meanpool_logistic",
                    "seed": seed,
                    "fold": fold,
                    "n_train": int(len(tr)),
                    "n_val": int(len(va)),
                    "embedding_dim": int(X.shape[1]),
                }
            )
            metric_rows.append(md)

            for local_idx, global_idx in enumerate(va):
                prediction_rows.append(
                    {
                        "experiment": "esm2_150m_meanpool_logistic",
                        "seed": seed,
                        "fold": fold,
                        "row_index": int(global_idx),
                        "sha256": rows[global_idx]["sha256"],
                        "sequence": rows[global_idx]["sequence"],
                        "true_label": int(y[va][local_idx]),
                        "probability": float(prob[local_idx]),
                        "threshold": float(threshold),
                        "predicted_label": int(
                            prob[local_idx] >= threshold
                        ),
                    }
                )

    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def main():
    seed_all(101)

    print("=" * 100)
    print("BioB3P-Trust — Stage 2 Frozen ESM2-150M Mean-Pooling Baseline")
    print("=" * 100)
    print("PRIMARY DEVELOPMENT DATA: B3BPFN TRAINING POOL ONLY")
    print("PROTECTED B3BPFN TEST FILES ARE NOT READ.")
    print("Protected test pos:", PROTECTED_TEST_POS)
    print("Protected test neg:", PROTECTED_TEST_NEG)
    print()

    rows = read_train(TRAIN_POS, 1) + read_train(TRAIN_NEG, 0)

    hashes = [r["sha256"] for r in rows]
    if len(hashes) != len(set(hashes)):
        raise RuntimeError(
            "Unexpected exact duplicate inside B-PRIMARY training pool."
        )

    y = np.asarray([r["label"] for r in rows], dtype=int)

    print("Training rows :", len(rows))
    print("Positive      :", int(y.sum()))
    print("Negative      :", int((y == 0).sum()))
    print("Model         :", MODEL_NAME)
    print("Device info   :", json.dumps(device_info()))
    print()

    X, cache_info = extract_embeddings(rows)

    print()
    print("ESM2 pooled shape:", X.shape)
    print("Cache info:", json.dumps(cache_info, indent=2))
    print()

    metric_df, pred_df = run_cv(X, y, rows)

    metric_path = RESULTS / "esm2_meanpool_cv_metrics.csv"
    pred_path = RESULTS / "esm2_meanpool_oof_predictions.csv"
    summary_path = RESULTS / "esm2_meanpool_summary.json"

    metric_df.to_csv(metric_path, index=False)
    pred_df.to_csv(pred_path, index=False)

    summary = {
        "status": "COMPLETE",
        "protected_test_read": False,
        "model_name": MODEL_NAME,
        "representation_layer": REP_LAYER,
        "embedding_dimension": int(X.shape[1]),
        "rows": int(len(rows)),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "cv": {
            "outer_folds": N_OUTER,
            "inner_folds_for_threshold_selection": N_INNER,
            "seeds": SEEDS,
            "threshold_rule":
                "maximize MCC on inner OOF outer-training predictions only",
        },
        "mean": {
            col: float(metric_df[col].mean())
            for col in [
                "mcc",
                "auprc",
                "auroc",
                "balanced_accuracy",
                "sensitivity",
                "specificity",
                "f1",
                "threshold",
            ]
        },
        "sd": {
            col: float(metric_df[col].std(ddof=1))
            for col in [
                "mcc",
                "auprc",
                "auroc",
                "balanced_accuracy",
                "sensitivity",
                "specificity",
                "f1",
                "threshold",
            ]
        },
        "cache": cache_info,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "notes": [
            "Frozen ESM2; no PLM fine-tuning.",
            "Mean pooling excludes BOS/EOS tokens.",
            "Scaling is fitted inside each CV training fold.",
            "Threshold is selected using inner OOF predictions only.",
            "Protected B3BPFN test set is not parsed.",
            "Residue embeddings are cached for later attention/BiGRU/BiMamba experiments.",
        ],
    }

    summary_path.write_text(json.dumps(summary, indent=2))

    print("=" * 100)
    print("STAGE 2 RESULT")
    print("=" * 100)
    print(
        f"MCC   = {metric_df.mcc.mean():.4f} ± "
        f"{metric_df.mcc.std(ddof=1):.4f}"
    )
    print(
        f"AUPRC = {metric_df.auprc.mean():.4f} ± "
        f"{metric_df.auprc.std(ddof=1):.4f}"
    )
    print(
        f"AUROC = {metric_df.auroc.mean():.4f} ± "
        f"{metric_df.auroc.std(ddof=1):.4f}"
    )
    print()
    print("WROTE:")
    print(metric_path)
    print(pred_path)
    print(summary_path)
    print()
    print("PROTECTED B-PRIMARY TEST REMAINS UNTOUCHED.")


if __name__ == "__main__":
    main()
