#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 3
Residue-aware ESM2 attention-pooling and tiny BiGRU screen.

Protected B3BPFN test files are not parsed.
Track A-LIT is not used for tuning.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import json
import math
import random
import sys
import time
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader, Subset

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from progress_utils import Progress

PROJECT = Path.home() / "BioB3P_Trust"
CACHE = PROJECT / "cache" / "esm2_150m"
OUT = PROJECT / "results" / "phase3_residue"
OUT.mkdir(parents=True, exist_ok=True)

RESIDUE_PATH = CACHE / "b_primary_train_residue_fp16.pt"
MANIFEST_PATH = CACHE / "b_primary_train_manifest.csv"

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

BATCH_SIZE = 128
MAX_EPOCHS = 40
PATIENCE = 6

LR_ATTENTION = 1e-3
LR_BIGRU = 7e-4
WEIGHT_DECAY = 1e-4

THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


class ResidueDataset(Dataset):
    def __init__(self, embeddings, labels, manifest):
        self.embeddings = embeddings
        self.labels = np.asarray(labels, dtype=np.int64)
        self.manifest = manifest.reset_index(drop=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.embeddings[idx].float()
        y = float(self.labels[idx])
        return x, y, idx


def collate(batch):
    xs, ys, idxs = zip(*batch)
    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    padded = pad_sequence(xs, batch_first=True, padding_value=0.0)
    mask = (
        torch.arange(padded.shape[1])[None, :]
        < lengths[:, None]
    )
    return (
        padded,
        torch.tensor(ys, dtype=torch.float32),
        lengths,
        mask,
        torch.tensor(idxs, dtype=torch.long),
    )


class MaskedAttentionPool(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, mask):
        score = self.score(x).squeeze(-1)
        score = score.masked_fill(~mask, float("-inf"))
        weight = torch.softmax(score, dim=1)
        pooled = torch.sum(x * weight.unsqueeze(-1), dim=1)
        return pooled, weight


class AttentionOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(640, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.pool = MaskedAttentionPool(128, 64)
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )

    def forward(self, x, lengths, mask):
        h = self.project(x)
        pooled, attn = self.pool(h, mask)
        return self.head(pooled).squeeze(-1), attn


class TinyBiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(640, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pool = MaskedAttentionPool(128, 64)
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )

    def forward(self, x, lengths, mask):
        h = self.project(x)
        packed = pack_padded_sequence(
            h,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.shape[1],
        )
        pooled, attn = self.pool(out, mask)
        return self.head(pooled).squeeze(-1), attn


def build_model(name):
    if name == "attention":
        return AttentionOnly()
    if name == "bigru":
        return TinyBiGRU()
    raise ValueError(name)


def make_loader(dataset, indices, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        Subset(dataset, list(map(int, indices))),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=g if shuffle else None,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        drop_last=False,
    )


def predict(model, loader):
    model.eval()
    probs, ys, idxs = [], [], []
    with torch.inference_mode():
        for x, y, lengths, mask, batch_idxs in loader:
            x = x.to(DEVICE, non_blocking=True)
            lengths = lengths.to(DEVICE)
            mask = mask.to(DEVICE)
            logits, _ = model(x, lengths, mask)
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            ys.extend(y.numpy().astype(int).tolist())
            idxs.extend(batch_idxs.numpy().astype(int).tolist())
    return np.asarray(probs), np.asarray(ys), np.asarray(idxs)


def train_one(
    model_name,
    dataset,
    train_idx,
    val_idx,
    seed,
    max_epochs,
    early_stop,
    progress_prefix,
):
    seed_all(seed)
    model = build_model(model_name).to(DEVICE)

    y_train = dataset.labels[np.asarray(train_idx)]
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    pos_weight = torch.tensor(
        [n_neg / n_pos],
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    lr = LR_ATTENTION if model_name == "attention" else LR_BIGRU
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=WEIGHT_DECAY,
    )

    train_loader = make_loader(dataset, train_idx, True, seed)
    val_loader = (
        make_loader(dataset, val_idx, False, seed)
        if val_idx is not None else None
    )

    best_state = None
    best_epoch = max_epochs
    best_auprc = -float("inf")
    stale = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        running = 0.0
        seen = 0

        for x, y, lengths, mask, _ in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            lengths = lengths.to(DEVICE)
            mask = mask.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x, lengths, mask)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += float(loss.detach().cpu()) * len(y)
            seen += len(y)

        train_loss = running / max(1, seen)

        if val_loader is not None:
            prob, y_val, _ = predict(model, val_loader)
            val_auprc = float(average_precision_score(y_val, prob))

            improved = val_auprc > best_auprc + 1e-6
            if improved:
                best_auprc = val_auprc
                best_epoch = epoch
                best_state = deepcopy(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}
                )
                stale = 0
            else:
                stale += 1

            if epoch == 1 or epoch % 5 == 0 or improved:
                print(
                    f"{progress_prefix} epoch {epoch:02d}/{max_epochs} "
                    f"| train_loss={train_loss:.4f} "
                    f"| val_AUPRC={val_auprc:.4f} "
                    f"| best={best_auprc:.4f}@{best_epoch}",
                    flush=True,
                )

            if early_stop and stale >= PATIENCE:
                print(
                    f"{progress_prefix} early stop at epoch {epoch}; "
                    f"best epoch={best_epoch}, best AUPRC={best_auprc:.4f}",
                    flush=True,
                )
                break
        else:
            if epoch == 1 or epoch % 5 == 0 or epoch == max_epochs:
                print(
                    f"{progress_prefix} epoch {epoch:02d}/{max_epochs} "
                    f"| train_loss={train_loss:.4f}",
                    flush=True,
                )

    if val_loader is not None:
        if best_state is None:
            raise RuntimeError("No best state captured.")
        model.load_state_dict(best_state)
        prob, y_val, idx_val = predict(model, val_loader)
        return model, best_epoch, prob, y_val, idx_val

    return model, max_epochs, None, None, None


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


def metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auprc": float(average_precision_score(y_true, prob)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else math.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else math.nan,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def run_experiment(model_name, dataset, manifest):
    y = dataset.labels
    outer_total = len(SEEDS) * N_OUTER
    prog = Progress(outer_total, f"STAGE3 {model_name.upper()}")
    completed = 0

    metric_rows = []
    pred_rows = []

    print()
    print("=" * 100)
    print("EXPERIMENT:", model_name)
    print("=" * 100)

    for seed_pos, seed in enumerate(SEEDS, start=1):
        outer = StratifiedKFold(
            n_splits=N_OUTER,
            shuffle=True,
            random_state=seed,
        )

        for outer_fold, (outer_tr, outer_va) in enumerate(
            outer.split(np.zeros(len(y)), y),
            start=1,
        ):
            fold_start = time.time()
            print()
            print(
                f"[{model_name}] seed {seed_pos}/{len(SEEDS)}={seed} "
                f"| OUTER {outer_fold}/{N_OUTER}",
                flush=True,
            )

            inner = StratifiedKFold(
                n_splits=N_INNER,
                shuffle=True,
                random_state=seed + 1000 + outer_fold,
            )

            inner_prob = np.full(len(outer_tr), np.nan, dtype=float)
            inner_y = y[outer_tr].copy()
            best_epochs = []

            for inner_fold, (i_tr_rel, i_va_rel) in enumerate(
                inner.split(np.zeros(len(outer_tr)), inner_y),
                start=1,
            ):
                i_tr = outer_tr[i_tr_rel]
                i_va = outer_tr[i_va_rel]

                prefix = (
                    f"[{model_name}] seed={seed} outer={outer_fold}/{N_OUTER} "
                    f"inner={inner_fold}/{N_INNER}"
                )

                _, best_epoch, prob, y_val, idx_val = train_one(
                    model_name=model_name,
                    dataset=dataset,
                    train_idx=i_tr,
                    val_idx=i_va,
                    seed=seed + outer_fold * 100 + inner_fold,
                    max_epochs=MAX_EPOCHS,
                    early_stop=True,
                    progress_prefix=prefix,
                )

                best_epochs.append(int(best_epoch))

                rel_lookup = {int(g): j for j, g in enumerate(outer_tr)}
                for p, yy, gidx in zip(prob, y_val, idx_val):
                    rel = rel_lookup[int(gidx)]
                    inner_prob[rel] = float(p)
                    if int(yy) != int(inner_y[rel]):
                        raise RuntimeError("Inner label/index mismatch.")

            if np.isnan(inner_prob).any():
                raise RuntimeError("Incomplete inner OOF predictions.")

            threshold = choose_threshold(inner_y, inner_prob)
            refit_epochs = int(np.median(best_epochs))
            refit_epochs = max(1, refit_epochs)

            print(
                f"[{model_name}] inner complete | best epochs={best_epochs} "
                f"| refit_epochs={refit_epochs} | threshold={threshold:.3f}",
                flush=True,
            )

            final_model, _, _, _, _ = train_one(
                model_name=model_name,
                dataset=dataset,
                train_idx=outer_tr,
                val_idx=None,
                seed=seed + outer_fold * 10000,
                max_epochs=refit_epochs,
                early_stop=False,
                progress_prefix=(
                    f"[{model_name}] seed={seed} outer={outer_fold}/{N_OUTER} REFIT"
                ),
            )

            outer_loader = make_loader(
                dataset,
                outer_va,
                False,
                seed,
            )
            prob, y_val, idx_val = predict(final_model, outer_loader)
            md = metrics(y_val, prob, threshold)

            md.update(
                {
                    "experiment": model_name,
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "refit_epochs": refit_epochs,
                    "inner_best_epochs": ";".join(map(str, best_epochs)),
                    "n_train": int(len(outer_tr)),
                    "n_val": int(len(outer_va)),
                }
            )
            metric_rows.append(md)

            for p, yy, gidx in zip(prob, y_val, idx_val):
                gidx = int(gidx)
                pred_rows.append(
                    {
                        "experiment": model_name,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "row_index": gidx,
                        "sha256": manifest.iloc[gidx]["sha256"],
                        "sequence": manifest.iloc[gidx]["sequence"],
                        "true_label": int(yy),
                        "probability": float(p),
                        "threshold": float(threshold),
                        "predicted_label": int(p >= threshold),
                    }
                )

            completed += 1
            fold_elapsed = time.time() - fold_start
            prog.update(
                completed,
                detail=(
                    f"seed={seed} outer={outer_fold}/{N_OUTER} "
                    f"| fold_time={fold_elapsed:.1f}s "
                    f"| MCC={md['mcc']:.3f} "
                    f"| AUPRC={md['auprc']:.3f}"
                ),
            )

    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows)


def main():
    print("=" * 100)
    print("BioB3P-Trust — Stage 3 Residue-Aware Attention / BiGRU Screen")
    print("=" * 100)
    print("B-PRIMARY TRAINING POOL ONLY.")
    print("PROTECTED B3BPFN TEST FASTAs ARE NOT READ.")
    print("Protected test pos:", PROTECTED_TEST_POS)
    print("Protected test neg:", PROTECTED_TEST_NEG)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Seeds:", SEEDS)
    print("Outer folds:", N_OUTER)
    print("Inner folds:", N_INNER)
    print("Max epochs:", MAX_EPOCHS)
    print("Patience:", PATIENCE)
    print()

    if not RESIDUE_PATH.exists():
        raise FileNotFoundError(RESIDUE_PATH)
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    cache = torch.load(
        RESIDUE_PATH,
        map_location="cpu",
        weights_only=False,
    )
    manifest = pd.read_csv(MANIFEST_PATH)

    embeddings = cache["residue_embeddings"]
    hashes = list(cache["sequence_sha256"])

    if len(embeddings) != len(manifest):
        raise RuntimeError("Residue cache/manifest row mismatch.")
    if hashes != manifest["sha256"].tolist():
        raise RuntimeError("Residue cache sequence hash/order mismatch.")
    if cache["model_name"] != "esm2_t30_150M_UR50D":
        raise RuntimeError("Unexpected ESM2 model in residue cache.")
    if int(cache["representation_layer"]) != 30:
        raise RuntimeError("Unexpected representation layer.")

    labels = manifest["label"].to_numpy(dtype=int)
    if int(np.sum(labels == 1)) != 341 or int(np.sum(labels == 0)) != 6780:
        raise RuntimeError("Unexpected B-PRIMARY training class counts.")

    for i, emb in enumerate(embeddings):
        if emb.ndim != 2 or emb.shape[1] != 640:
            raise RuntimeError(f"Bad embedding shape at row {i}: {tuple(emb.shape)}")
        if emb.shape[0] != int(manifest.iloc[i]["length"]):
            raise RuntimeError(f"Residue length mismatch at row {i}")

    dataset = ResidueDataset(embeddings, labels, manifest)

    all_metrics = []
    all_preds = []

    overall = Progress(2, "STAGE3 OVERALL")

    for exp_idx, model_name in enumerate(["attention", "bigru"], start=1):
        mdf, pdf = run_experiment(model_name, dataset, manifest)
        all_metrics.append(mdf)
        all_preds.append(pdf)

        print()
        print(
            f"{model_name.upper()} COMPLETE | "
            f"MCC={mdf.mcc.mean():.4f} ± {mdf.mcc.std(ddof=1):.4f} | "
            f"AUPRC={mdf.auprc.mean():.4f} ± {mdf.auprc.std(ddof=1):.4f} | "
            f"AUROC={mdf.auroc.mean():.4f} ± {mdf.auroc.std(ddof=1):.4f}",
            flush=True,
        )
        overall.update(exp_idx, detail=f"finished {model_name}")

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    preds_df = pd.concat(all_preds, ignore_index=True)

    metrics_path = OUT / "stage3_cv_metrics.csv"
    preds_path = OUT / "stage3_oof_predictions.csv"
    summary_path = OUT / "stage3_summary.json"

    metrics_df.to_csv(metrics_path, index=False)
    preds_df.to_csv(preds_path, index=False)

    summary = {
        "status": "COMPLETE",
        "protected_test_read": False,
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seeds": SEEDS,
        "outer_folds": N_OUTER,
        "inner_folds": N_INNER,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "experiments": {},
        "notes": [
            "Frozen ESM2 residue embeddings only.",
            "No PhysChem fusion in Stage 3.",
            "Weighted BCE uses only the active training partition.",
            "Inner OOF probabilities select the MCC threshold.",
            "Median inner best epoch is used for outer-training refit.",
            "Protected B3BPFN test set is not parsed.",
            "Attention weights are not treated as causal explanations.",
        ],
    }

    for name, sub in metrics_df.groupby("experiment", sort=False):
        summary["experiments"][name] = {
            "runs": int(len(sub)),
            "mean": {
                c: float(sub[c].mean())
                for c in [
                    "mcc", "auprc", "auroc", "balanced_accuracy",
                    "sensitivity", "specificity", "f1", "threshold",
                ]
            },
            "sd": {
                c: float(sub[c].std(ddof=1))
                for c in [
                    "mcc", "auprc", "auroc", "balanced_accuracy",
                    "sensitivity", "specificity", "f1", "threshold",
                ]
            },
        }

    summary_path.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 100)
    print("STAGE 3 FINAL SUMMARY")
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
    print(preds_path)
    print(summary_path)
    print()
    print("PROTECTED B-PRIMARY TEST REMAINS UNTOUCHED.")


if __name__ == "__main__":
    main()
