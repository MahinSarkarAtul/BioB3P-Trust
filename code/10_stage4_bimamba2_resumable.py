#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4
Resumable BiMamba2 Gate S.

Run the Mamba2 preflight before this script.

Pause/resume:
- Ctrl+C once -> finish current epoch, save, exit
- rerun same command -> resumes automatically
- unexpected interruption -> resumes from last completed epoch checkpoint
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import hashlib
import json
import math
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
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

try:
    import mamba_ssm
    from mamba_ssm import Mamba2
except Exception as e:
    raise RuntimeError(
        "mamba_ssm/Mamba2 import failed. Run code/09_mamba2_preflight.py first."
    ) from e

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from progress_utils import Progress
import resume_utils
from resume_utils import (
    GracefulPause,
    atomic_torch_save,
    install_signal_handlers,
    optimizer_to,
)

PROJECT = Path.home() / "BioB3P_Trust"
CACHE = PROJECT / "cache" / "esm2_150m"
OUT = PROJECT / "results" / "phase4_bimamba2"
STATE = OUT / "state"
CKPT = STATE / "checkpoints"
INNER_DONE = STATE / "inner_done"
OUTER_DONE = STATE / "outer_done"

for p in [OUT, STATE, CKPT, INNER_DONE, OUTER_DONE]:
    p.mkdir(parents=True, exist_ok=True)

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
LR = 7e-4
WEIGHT_DECAY = 1e-4
THRESHOLD_GRID = np.linspace(0.05, 0.95, 181)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONFIG = {
    "stage": "stage4_bimamba2_v1",
    "seeds": SEEDS,
    "outer_folds": N_OUTER,
    "inner_folds": N_INNER,
    "batch_size": BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "architecture": {
        "input_dim": 640,
        "projection_dim": 64,
        "bidirectional_output_dim": 128,
        "mamba2": {
            "d_model": 64,
            "d_state": 64,
            "d_conv": 4,
            "expand": 2,
            "headdim": 64,
            "chunk_size": 64,
            "use_mem_eff_path": True,
        },
        "dropout": 0.30,
    },
}


def sha256_file(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_epoch(base_seed, epoch):
    # Deterministic epoch-local randomness makes epoch-boundary resume reproducible.
    s = int(base_seed) * 1000 + int(epoch)
    random.seed(s)
    np.random.seed(s % (2**32 - 1))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class ResidueDataset(Dataset):
    def __init__(self, embeddings, labels, manifest):
        self.embeddings = embeddings
        self.labels = np.asarray(labels, dtype=np.int64)
        self.manifest = manifest.reset_index(drop=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.embeddings[idx].float(), float(self.labels[idx]), idx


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


def make_loader(dataset, indices, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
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


def reverse_valid(x, lengths):
    out = x.clone()
    for i, L in enumerate(lengths.tolist()):
        out[i, :L] = torch.flip(x[i, :L], dims=[0])
    return out


class MaskedAttentionPool(nn.Module):
    def __init__(self, dim=128, hidden=64):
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
        return torch.sum(x * weight.unsqueeze(-1), dim=1), weight


class TinyBiMamba2(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(640, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        kwargs = dict(
            d_model=64,
            d_state=64,
            d_conv=4,
            expand=2,
            headdim=64,
            chunk_size=64,
            use_mem_eff_path=True,
        )
        self.forward_mamba = Mamba2(**kwargs)
        self.backward_mamba = Mamba2(**kwargs)
        self.pool = MaskedAttentionPool(128, 64)
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )

    def forward(self, x, lengths, mask):
        h = self.project(x)
        yf = self.forward_mamba(h)

        hr = reverse_valid(h, lengths)
        yr = self.backward_mamba(hr)
        yb = reverse_valid(yr, lengths)

        y = torch.cat([yf, yb], dim=-1)
        pooled, attn = self.pool(y, mask)
        return self.head(pooled).squeeze(-1), attn


def build_model():
    return TinyBiMamba2()


def model_param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict(model, loader):
    model.eval()
    probs, ys, idxs = [], [], []
    with torch.inference_mode():
        for x, y, lengths, mask, batch_idxs in loader:
            x = x.to(DEVICE, non_blocking=True)
            lengths = lengths.to(DEVICE)
            mask = mask.to(DEVICE)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()),
            ):
                logits, _ = model(x, lengths, mask)
            probs.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
            ys.extend(y.numpy().astype(int).tolist())
            idxs.extend(batch_idxs.numpy().astype(int).tolist())
    return np.asarray(probs), np.asarray(ys), np.asarray(idxs)


def checkpoint_path(job_id):
    return CKPT / f"{job_id}.pt"


def done_path(job_id):
    return INNER_DONE / f"{job_id}.npz"


def save_done_npz(path, **kwargs):
    path = Path(path)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **kwargs)
    os.replace(tmp, path)


def train_with_resume(
    dataset,
    train_idx,
    val_idx,
    seed,
    max_epochs,
    early_stop,
    job_id,
    run_fingerprint,
    progress_prefix,
):
    ckpt_path = checkpoint_path(job_id)
    seed_all(seed)
    model = build_model().to(DEVICE)

    y_train = dataset.labels[np.asarray(train_idx)]
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    pos_weight = torch.tensor(
        [n_neg / n_pos], dtype=torch.float32, device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    start_epoch = 1
    best_state = None
    best_epoch = max_epochs
    best_auprc = -float("inf")
    stale = 0

    if ckpt_path.exists():
        data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if data["run_fingerprint"] != run_fingerprint:
            raise RuntimeError(
                f"Checkpoint fingerprint mismatch: {ckpt_path}. "
                "Refusing unsafe resume."
            )
        model.load_state_dict(data["model_state"])
        optimizer.load_state_dict(data["optimizer_state"])
        optimizer_to(optimizer, DEVICE)
        start_epoch = int(data["epoch"]) + 1
        best_state = data["best_state"]
        best_epoch = int(data["best_epoch"])
        best_auprc = float(data["best_auprc"])
        stale = int(data["stale"])
        print(
            f"{progress_prefix} [RESUME] checkpoint epoch={data['epoch']} "
            f"| next={start_epoch} | best={best_auprc:.4f}@{best_epoch}",
            flush=True,
        )

    val_loader = (
        make_loader(dataset, val_idx, False, seed)
        if val_idx is not None else None
    )

    if start_epoch > max_epochs:
        print(
            f"{progress_prefix} [RESUME] training epochs already complete.",
            flush=True,
        )

    for epoch in range(start_epoch, max_epochs + 1):
        seed_epoch(seed, epoch)
        train_loader = make_loader(
            dataset,
            train_idx,
            True,
            seed + epoch * 100003,
        )

        model.train()
        total_loss = 0.0
        seen = 0

        for x, y, lengths, mask, _ in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            lengths = lengths.to(DEVICE)
            mask = mask.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()),
            ):
                logits, _ = model(x, lengths, mask)
                loss = criterion(logits.float(), y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.detach().cpu()) * len(y)
            seen += len(y)

        train_loss = total_loss / max(1, seen)

        current_auprc = None
        improved = False

        if val_loader is not None:
            prob, y_val, _ = predict(model, val_loader)
            current_auprc = float(average_precision_score(y_val, prob))
            improved = current_auprc > best_auprc + 1e-6

            if improved:
                best_auprc = current_auprc
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1

        state = {
            "run_fingerprint": run_fingerprint,
            "job_id": job_id,
            "epoch": epoch,
            "model_state": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
            "optimizer_state": optimizer.state_dict(),
            "best_state": best_state,
            "best_epoch": best_epoch,
            "best_auprc": best_auprc,
            "stale": stale,
            "seed": seed,
            "max_epochs": max_epochs,
            "early_stop": early_stop,
        }
        atomic_torch_save(state, ckpt_path)

        if val_loader is not None:
            if epoch == 1 or epoch % 5 == 0 or improved:
                print(
                    f"{progress_prefix} epoch {epoch:02d}/{max_epochs} "
                    f"| loss={train_loss:.4f} "
                    f"| val_AUPRC={current_auprc:.4f} "
                    f"| best={best_auprc:.4f}@{best_epoch} "
                    f"| checkpoint=saved",
                    flush=True,
                )
        else:
            if epoch == 1 or epoch % 5 == 0 or epoch == max_epochs:
                print(
                    f"{progress_prefix} epoch {epoch:02d}/{max_epochs} "
                    f"| loss={train_loss:.4f} | checkpoint=saved",
                    flush=True,
                )

        if resume_utils.stop_requested():
            raise GracefulPause(
                f"Paused safely after epoch {epoch} of {job_id}."
            )

        if val_loader is not None and early_stop and stale >= PATIENCE:
            print(
                f"{progress_prefix} early stop at epoch {epoch}; "
                f"best={best_auprc:.4f}@{best_epoch}",
                flush=True,
            )
            break

    if val_loader is not None:
        if best_state is None:
            # This can happen only if resuming an old checkpoint with invalid state.
            raise RuntimeError(f"No best state available for {job_id}.")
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
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def outer_done_paths(seed, outer_fold):
    base = OUTER_DONE / f"seed{seed}_outer{outer_fold}"
    return Path(str(base) + ".json"), Path(str(base) + ".npz")


def run_outer_fold(
    dataset,
    manifest,
    y,
    seed,
    outer_fold,
    outer_tr,
    outer_va,
    run_fingerprint,
):
    jpath, npath = outer_done_paths(seed, outer_fold)
    if jpath.exists() and npath.exists():
        print(
            f"[RESUME] seed={seed} outer={outer_fold} already complete; skipping.",
            flush=True,
        )
        return

    inner = StratifiedKFold(
        n_splits=N_INNER,
        shuffle=True,
        random_state=seed + 1000 + outer_fold,
    )
    outer_y = y[outer_tr]
    inner_prob = np.full(len(outer_tr), np.nan)
    best_epochs = []

    rel_lookup = {int(g): j for j, g in enumerate(outer_tr)}

    for inner_fold, (itr_rel, iva_rel) in enumerate(
        inner.split(np.zeros(len(outer_tr)), outer_y),
        start=1,
    ):
        itr = outer_tr[itr_rel]
        iva = outer_tr[iva_rel]
        job_id = f"seed{seed}_outer{outer_fold}_inner{inner_fold}"
        dpath = done_path(job_id)

        if dpath.exists():
            d = np.load(dpath, allow_pickle=False)
            prob = d["prob"]
            y_val = d["y"]
            idx_val = d["idx"]
            best_epoch = int(d["best_epoch"][0])
            print(
                f"[RESUME] {job_id} complete; loading durable inner result.",
                flush=True,
            )
        else:
            prefix = (
                f"[BiMamba2] seed={seed} outer={outer_fold}/{N_OUTER} "
                f"inner={inner_fold}/{N_INNER}"
            )
            _, best_epoch, prob, y_val, idx_val = train_with_resume(
                dataset=dataset,
                train_idx=itr,
                val_idx=iva,
                seed=seed + outer_fold * 100 + inner_fold,
                max_epochs=MAX_EPOCHS,
                early_stop=True,
                job_id=job_id,
                run_fingerprint=run_fingerprint,
                progress_prefix=prefix,
            )
            save_done_npz(
                dpath,
                prob=prob.astype(np.float64),
                y=y_val.astype(np.int64),
                idx=idx_val.astype(np.int64),
                best_epoch=np.asarray([best_epoch], dtype=np.int64),
            )
            checkpoint_path(job_id).unlink(missing_ok=True)

        best_epochs.append(best_epoch)
        for p, yy, gidx in zip(prob, y_val, idx_val):
            rel = rel_lookup[int(gidx)]
            inner_prob[rel] = float(p)
            if int(yy) != int(outer_y[rel]):
                raise RuntimeError("Inner label/index mismatch.")

    if np.isnan(inner_prob).any():
        raise RuntimeError("Incomplete inner OOF predictions.")

    threshold = choose_threshold(outer_y, inner_prob)
    refit_epochs = max(1, int(np.median(best_epochs)))

    print(
        f"[BiMamba2] seed={seed} outer={outer_fold} INNER COMPLETE "
        f"| best_epochs={best_epochs} | refit_epochs={refit_epochs} "
        f"| threshold={threshold:.3f}",
        flush=True,
    )

    refit_id = f"seed{seed}_outer{outer_fold}_refit"
    model, _, _, _, _ = train_with_resume(
        dataset=dataset,
        train_idx=outer_tr,
        val_idx=None,
        seed=seed + outer_fold * 10000,
        max_epochs=refit_epochs,
        early_stop=False,
        job_id=refit_id,
        run_fingerprint=run_fingerprint,
        progress_prefix=f"[BiMamba2] seed={seed} outer={outer_fold}/{N_OUTER} REFIT",
    )

    loader = make_loader(dataset, outer_va, False, seed)
    prob, y_val, idx_val = predict(model, loader)
    md = metrics(y_val, prob, threshold)
    md.update(
        {
            "experiment": "bimamba2",
            "seed": seed,
            "outer_fold": outer_fold,
            "refit_epochs": refit_epochs,
            "inner_best_epochs": ";".join(map(str, best_epochs)),
            "n_train": int(len(outer_tr)),
            "n_val": int(len(outer_va)),
        }
    )

    pred_sha = np.asarray(
        [manifest.iloc[int(i)]["sha256"] for i in idx_val]
    )
    pred_seq = np.asarray(
        [manifest.iloc[int(i)]["sequence"] for i in idx_val]
    )

    save_done_npz(
        npath,
        prob=prob.astype(np.float64),
        y=y_val.astype(np.int64),
        idx=idx_val.astype(np.int64),
        sha256=pred_sha,
        sequence=pred_seq,
        threshold=np.asarray([threshold], dtype=np.float64),
    )

    tmp_json = Path(str(jpath) + ".tmp")
    tmp_json.write_text(json.dumps(md, indent=2))
    os.replace(tmp_json, jpath)

    checkpoint_path(refit_id).unlink(missing_ok=True)

    print(
        f"[BiMamba2] seed={seed} outer={outer_fold} COMPLETE "
        f"| MCC={md['mcc']:.4f} | AUPRC={md['auprc']:.4f} "
        f"| AUROC={md['auroc']:.4f}",
        flush=True,
    )


def aggregate(manifest, run_fingerprint, param_count):
    metric_rows = []
    pred_rows = []

    for seed in SEEDS:
        for outer_fold in range(1, N_OUTER + 1):
            jpath, npath = outer_done_paths(seed, outer_fold)
            if not (jpath.exists() and npath.exists()):
                raise RuntimeError(
                    f"Cannot aggregate: missing outer result "
                    f"seed={seed} fold={outer_fold}"
                )
            md = json.loads(jpath.read_text())
            metric_rows.append(md)

            d = np.load(npath, allow_pickle=False)
            threshold = float(d["threshold"][0])
            for p, yy, idx, sh, seq in zip(
                d["prob"], d["y"], d["idx"], d["sha256"], d["sequence"]
            ):
                pred_rows.append(
                    {
                        "experiment": "bimamba2",
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "row_index": int(idx),
                        "sha256": str(sh),
                        "sequence": str(seq),
                        "true_label": int(yy),
                        "probability": float(p),
                        "threshold": threshold,
                        "predicted_label": int(float(p) >= threshold),
                    }
                )

    mdf = pd.DataFrame(metric_rows)
    pdf = pd.DataFrame(pred_rows)

    metrics_path = OUT / "stage4_bimamba2_cv_metrics.csv"
    preds_path = OUT / "stage4_bimamba2_oof_predictions.csv"
    summary_path = OUT / "stage4_bimamba2_summary.json"

    mdf.to_csv(metrics_path, index=False)
    pdf.to_csv(preds_path, index=False)

    summary = {
        "status": "COMPLETE",
        "protected_test_read": False,
        "run_fingerprint": run_fingerprint,
        "mamba_ssm_version": getattr(mamba_ssm, "__version__", "unknown"),
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "trainable_parameters": int(param_count),
        "config": CONFIG,
        "mean": {
            c: float(mdf[c].mean())
            for c in [
                "mcc", "auprc", "auroc", "balanced_accuracy",
                "sensitivity", "specificity", "f1", "threshold",
            ]
        },
        "sd": {
            c: float(mdf[c].std(ddof=1))
            for c in [
                "mcc", "auprc", "auroc", "balanced_accuracy",
                "sensitivity", "specificity", "f1", "threshold",
            ]
        },
        "resume_contract": {
            "checkpoint_frequency": "every completed epoch",
            "atomic_checkpoint": True,
            "completed_inner_fold_artifacts": True,
            "completed_outer_fold_artifacts": True,
            "automatic_resume": True,
        },
        "notes": [
            "Frozen ESM2 residue embeddings.",
            "Length-aware backward reversal; trailing padding is not reversed into the valid prefix.",
            "Masked attention pooling excludes padding.",
            "Protected B3BPFN test set is not parsed.",
            "Track A-LIT is not used for tuning.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 100)
    print("STAGE 4 FINAL SUMMARY")
    print("=" * 100)
    print(
        f"BiMamba2\n"
        f"  MCC   = {mdf.mcc.mean():.4f} ± {mdf.mcc.std(ddof=1):.4f}\n"
        f"  AUPRC = {mdf.auprc.mean():.4f} ± {mdf.auprc.std(ddof=1):.4f}\n"
        f"  AUROC = {mdf.auroc.mean():.4f} ± {mdf.auroc.std(ddof=1):.4f}"
    )
    print()
    print("WROTE:")
    print(metrics_path)
    print(preds_path)
    print(summary_path)
    print("PROTECTED B-PRIMARY TEST REMAINS UNTOUCHED.")


def main():
    install_signal_handlers()

    print("=" * 100)
    print("BioB3P-Trust — Stage 4 Resumable BiMamba2 Gate S")
    print("=" * 100)
    print("B-PRIMARY TRAINING POOL ONLY.")
    print("PROTECTED B3BPFN TEST FASTAs ARE NOT READ.")
    print("Pause: Ctrl+C once; resume by re-running the same command.")
    print("Protected test pos:", PROTECTED_TEST_POS)
    print("Protected test neg:", PROTECTED_TEST_NEG)
    print("Device:", DEVICE)
    if DEVICE.type != "cuda":
        raise RuntimeError("Stage 4 BiMamba2 requires CUDA in this protocol.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Torch:", torch.__version__)
    print("mamba_ssm:", getattr(mamba_ssm, "__version__", "unknown"))

    if not RESIDUE_PATH.exists() or not MANIFEST_PATH.exists():
        raise FileNotFoundError("Stage 2 residue cache/manifest is missing.")

    cache = torch.load(RESIDUE_PATH, map_location="cpu", weights_only=False)
    manifest = pd.read_csv(MANIFEST_PATH)
    embeddings = cache["residue_embeddings"]
    hashes = list(cache["sequence_sha256"])

    if len(embeddings) != len(manifest):
        raise RuntimeError("Residue cache/manifest row mismatch.")
    if hashes != manifest["sha256"].tolist():
        raise RuntimeError("Residue cache sequence hash/order mismatch.")
    if cache["model_name"] != "esm2_t30_150M_UR50D":
        raise RuntimeError("Unexpected ESM2 cache model.")
    if int(cache["representation_layer"]) != 30:
        raise RuntimeError("Unexpected ESM2 cache layer.")

    labels = manifest["label"].to_numpy(dtype=int)
    if int(np.sum(labels == 1)) != 341 or int(np.sum(labels == 0)) != 6780:
        raise RuntimeError("Unexpected B-PRIMARY training class counts.")

    manifest_hash = sha256_file(MANIFEST_PATH)
    residue_hash = sha256_file(RESIDUE_PATH)
    run_fingerprint = stable_hash(
        {
            "config": CONFIG,
            "manifest_sha256": manifest_hash,
            "residue_cache_sha256": residue_hash,
            "mamba_ssm_version": getattr(mamba_ssm, "__version__", "unknown"),
            "torch_version": torch.__version__,
        }
    )

    fingerprint_path = STATE / "RUN_FINGERPRINT.json"
    fingerprint_record = {
        "run_fingerprint": run_fingerprint,
        "config": CONFIG,
        "manifest_sha256": manifest_hash,
        "residue_cache_sha256": residue_hash,
        "mamba_ssm_version": getattr(mamba_ssm, "__version__", "unknown"),
        "torch_version": torch.__version__,
    }

    if fingerprint_path.exists():
        previous = json.loads(fingerprint_path.read_text())
        if previous["run_fingerprint"] != run_fingerprint:
            raise RuntimeError(
                "Existing Stage 4 state belongs to a different configuration/data/software "
                "fingerprint. Refusing unsafe resume. Move the old state directory aside "
                "before starting a different experiment."
            )
    else:
        fingerprint_path.write_text(json.dumps(fingerprint_record, indent=2))

    dataset = ResidueDataset(embeddings, labels, manifest)

    probe = build_model()
    param_count = model_param_count(probe)
    del probe
    print("Trainable parameters:", param_count)
    print("Run fingerprint:", run_fingerprint)
    print()

    completed = sum(
        1
        for seed in SEEDS
        for fold in range(1, N_OUTER + 1)
        if all(p.exists() for p in outer_done_paths(seed, fold))
    )
    prog = Progress(len(SEEDS) * N_OUTER, "STAGE4 BiMamba2", completed=completed)
    if completed:
        print(f"[RESUME] {completed}/15 outer folds already complete.", flush=True)
        prog.update(completed, detail="existing durable outer results")

    try:
        for seed in SEEDS:
            outer = StratifiedKFold(
                n_splits=N_OUTER,
                shuffle=True,
                random_state=seed,
            )
            for outer_fold, (outer_tr, outer_va) in enumerate(
                outer.split(np.zeros(len(labels)), labels),
                start=1,
            ):
                jpath, npath = outer_done_paths(seed, outer_fold)
                if jpath.exists() and npath.exists():
                    continue

                fold_start = time.time()
                run_outer_fold(
                    dataset=dataset,
                    manifest=manifest,
                    y=labels,
                    seed=seed,
                    outer_fold=outer_fold,
                    outer_tr=outer_tr,
                    outer_va=outer_va,
                    run_fingerprint=run_fingerprint,
                )
                completed += 1
                prog.update(
                    completed,
                    detail=(
                        f"seed={seed} outer={outer_fold}/{N_OUTER} "
                        f"| fold_time={time.time()-fold_start:.1f}s"
                    ),
                )

        aggregate(manifest, run_fingerprint, param_count)

    except GracefulPause as e:
        print()
        print("=" * 100)
        print("STAGE 4 SAFELY PAUSED")
        print("=" * 100)
        print(str(e))
        print("Re-run the SAME command to continue from the durable checkpoint.")
        print("Protected test remains untouched.")
        raise SystemExit(0)


if __name__ == "__main__":
    main()
