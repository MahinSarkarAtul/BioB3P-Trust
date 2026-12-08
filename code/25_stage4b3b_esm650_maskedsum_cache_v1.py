#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3B ESM2-650M Masked-Sum Development Cache v1.0

Build a deterministic, resumable 1,280-dimensional ESM2 cache for the complete
B-PRIMARY DEVELOPMENT manifest (7,121 peptides; 341 positive + 6,780 negative).

This intentionally mirrors the released B3BPFN ESM2 feature extractor:
    model = facebook/esm2_t33_650M_UR50D
    AutoTokenizer / AutoModel
    padding=True, truncation=True, max_length=512
    outputs.last_hidden_state
    attention_mask.unsqueeze(-1)
    masked_hidden = hidden_states * attention_mask
    features = masked_hidden.sum(dim=1)

Important fidelity detail: the released implementation sums every attended token,
including model special tokens that have attention_mask=1. We reproduce it rather
than silently switching to residue-only mean/sum pooling.

No labels are used to create features. No scaling, MI, sampling, model training or
protected-test access occurs here.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_DIM = 1280
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"
EXPECTED_RELEASED_TRAIN_SHA = "7841ad9072783ba75390069099c66cca2d5f4d90e4b85a334e3f6654a2c77809"
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
MAX_LENGTH = 512


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def hms(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    seconds = int(round(seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def dataset_signature(manifest: pd.DataFrame) -> str:
    lines = [f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}" for r in manifest.itertuples(index=False)]
    return sha256_text("\n".join(lines) + "\n")


def chunk_signature(rows: pd.DataFrame) -> str:
    lines = [f"{int(r.row_index)}\t{r.row_id}\t{r.sequence_sha256}" for r in rows.itertuples(index=False)]
    return sha256_text("\n".join(lines) + "\n")


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"row_index", "row_id", "label", "canonical_sequence", "sequence_sha256", "length"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise AssertionError(f"Manifest missing columns: {missing}")
    if len(df) != EXPECTED_ROWS:
        raise AssertionError(f"Manifest rows {len(df)} != {EXPECTED_ROWS}")
    if int((df.label == 1).sum()) != EXPECTED_POS or int((df.label == 0).sum()) != EXPECTED_NEG:
        raise AssertionError("Manifest class counts are not 341/6780")
    if df.row_index.astype(int).tolist() != list(range(EXPECTED_ROWS)):
        raise AssertionError("Manifest row_index is not contiguous 0..7120")
    if df.row_id.duplicated().any() or df.canonical_sequence.duplicated().any():
        raise AssertionError("Manifest row_id/sequence uniqueness failed")
    for r in df.itertuples(index=False):
        seq = str(r.canonical_sequence)
        if sha256_text(seq) != str(r.sequence_sha256):
            raise AssertionError(f"Sequence SHA mismatch at row {r.row_index}")
        if len(seq) != int(r.length):
            raise AssertionError(f"Length mismatch at row {r.row_index}")
    sig = dataset_signature(df)
    if sig != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError(f"Dataset signature mismatch: {sig}")
    return df


def environment_versions() -> dict:
    import torch
    import transformers
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_runtime_reported_by_torch": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
    }


def load_model(device: str, local_files_only: bool):
    import torch
    from transformers import AutoModel, AutoTokenizer

    print(f"Loading tokenizer/model: {MODEL_NAME}", flush=True)
    print("NOTE: first run may download several GB from Hugging Face.", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=local_files_only)
    model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=local_files_only)
    model = model.to(device)
    model.eval()
    # Reproduction branch uses model's default FP32 weights; no autocast/fine-tuning.
    for p in model.parameters():
        p.requires_grad_(False)
    return tokenizer, model


def model_provenance(tokenizer, model) -> dict:
    cfg = model.config
    return {
        "model_name": MODEL_NAME,
        "config_name_or_path": getattr(cfg, "_name_or_path", None),
        "config_commit_hash": getattr(cfg, "_commit_hash", None),
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "tokenizer_commit_hash": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "hidden_size": int(getattr(cfg, "hidden_size", -1)),
        "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", -1)),
        "model_type": getattr(cfg, "model_type", None),
        "pooling": "masked sum over last_hidden_state using tokenizer attention_mask",
        "padding": True,
        "truncation": True,
        "max_length": MAX_LENGTH,
        "precision_policy": "FP32 model inference; no autocast",
        "fine_tuned": False,
    }


def extract_with_adaptive_batch(tokenizer, model, sequences: List[str], device: str, batch_size: int, progress_prefix: str) -> Tuple[np.ndarray, List[int]]:
    import torch

    outputs = []
    used_batches = []
    i = 0
    current_bs = max(1, int(batch_size))
    while i < len(sequences):
        bs = min(current_bs, len(sequences) - i)
        batch = sequences[i : i + bs]
        try:
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
            ).to(device)
            with torch.no_grad():
                out = model(**inputs)
                hidden_states = out.last_hidden_state
                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                masked_hidden = hidden_states * attention_mask
                feat = masked_hidden.sum(dim=1)
            arr = feat.detach().float().cpu().numpy()
            if arr.shape != (bs, EXPECTED_DIM):
                raise AssertionError(f"Unexpected ESM feature shape {arr.shape}, expected {(bs, EXPECTED_DIM)}")
            if not np.isfinite(arr).all():
                raise FloatingPointError("ESM2 feature batch contains NaN/Inf")
            outputs.append(arr)
            used_batches.append(bs)
            i += bs
            print(f"{progress_prefix} batch rows {i}/{len(sequences)} | batch={bs}", flush=True)
            del inputs, out, hidden_states, attention_mask, masked_hidden, feat, arr
        except torch.cuda.OutOfMemoryError:
            if device != "cuda" or bs <= 1:
                raise
            current_bs = max(1, bs // 2)
            print(f"{progress_prefix} CUDA OOM at batch={bs}; retrying with batch={current_bs}", flush=True)
            torch.cuda.empty_cache()
            gc.collect()
    return np.vstack(outputs).astype(np.float32, copy=False), used_batches


def validate_checkpoint(path: Path, rows: pd.DataFrame, expected_model_key: str) -> np.ndarray:
    try:
        with np.load(path, allow_pickle=False) as z:
            X = z["features"]
            row_start = int(z["row_start"].item())
            row_end = int(z["row_end"].item())
            sig = str(z["chunk_signature"].item())
            model_key = str(z["model_key"].item())
        if row_start != int(rows.row_index.iloc[0]) or row_end != int(rows.row_index.iloc[-1]) + 1:
            raise ValueError("row range mismatch")
        if sig != chunk_signature(rows):
            raise ValueError("chunk signature mismatch")
        if model_key != expected_model_key:
            raise ValueError("model provenance key mismatch")
        if X.shape != (len(rows), EXPECTED_DIM) or X.dtype != np.float32:
            raise ValueError(f"shape/dtype mismatch: {X.shape}/{X.dtype}")
        if not np.isfinite(X).all():
            raise ValueError("non-finite values")
        return X
    except Exception as exc:
        raise RuntimeError(f"Invalid checkpoint {path}: {type(exc).__name__}: {exc}") from exc


def write_sha_manifest(paths: List[Path], root: Path, out: Path) -> None:
    lines = []
    for p in paths:
        lines.append(f"{sha256_file(p)}  {p.relative_to(root)}")
    out.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    cache1 = root / "cache" / "stage4b1_richrep_v1_1"
    manifest_path = cache1 / "B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    stage4b1_report_path = root / "audits" / "stage4b1_richrep_v1_1" / "STAGE4B1_INTEGRITY_REPORT.json"
    lock_path = root / "locks" / "stage4b3a_survivors_v1" / "STAGE4B3A_SURVIVOR_EXPERIMENT_LOCK_v1.0.json"
    released_train = root / "external_repos" / "B3BPFN" / "train_peptide_final.py"

    out_cache = root / "cache" / "stage4b3b_esm650_v1"
    out_audit = root / "audits" / "stage4b3b_esm650_v1"
    smoke_audit = root / "audits" / "stage4b3b_esm650_v1_smoke"
    checkpoint_dir = out_cache / "checkpoints"

    for p, label in [(manifest_path, "Stage4B1 manifest"), (stage4b1_report_path, "Stage4B1 report"), (lock_path, "Stage4B3A lock"), (released_train, "released B3BPFN train script")]:
        require(p, label)

    if sha256_file(released_train) != EXPECTED_RELEASED_TRAIN_SHA:
        raise AssertionError("Released B3BPFN train script no longer matches the audited SHA256")
    stage4b1 = json.loads(stage4b1_report_path.read_text())
    if stage4b1.get("status") != "PASS" or stage4b1.get("dataset", {}).get("dataset_signature_sha256") != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError("Stage 4B1 report is not the locked PASS dataset")
    if stage4b1.get("isolation", {}).get("protected_test_loaded_by_this_script"):
        raise AssertionError("Stage 4B1 report indicates protected-test access")
    lock = json.loads(lock_path.read_text())
    if lock.get("status") != "PASS" or lock.get("dataset", {}).get("protected_test_status") != "SEALED_AND_FORBIDDEN":
        raise AssertionError("Stage 4B3A lock missing or protected-test status not sealed")

    manifest = load_manifest(manifest_path)
    env = environment_versions()

    import torch
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")

    print("=" * 104)
    print("STAGE 4B3B ESM2-650M MASKED-SUM CACHE")
    print("=" * 104)
    print(f"Root              : {root}")
    print(f"Rows              : {len(manifest)} ({EXPECTED_POS} positive + {EXPECTED_NEG} negative)")
    print(f"Dataset signature : {dataset_signature(manifest)}")
    print(f"Model             : {MODEL_NAME}")
    print(f"Recipe            : AutoTokenizer/AutoModel, padding, truncation, max_length=512, masked SUM")
    print(f"Device            : {device}")
    print(f"Requested batch   : {args.batch_size}")
    print(f"Chunk size        : {args.chunk_size}")
    print("Protected test    : NOT LOADED / no protected-test path is used by this script")

    if args.preflight_only:
        report = {
            "stage": "4B3B",
            "mode": "preflight",
            "status": "PASS",
            "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "model": MODEL_NAME,
            "environment": env,
            "released_train_script_sha256": sha256_file(released_train),
            "protected_test_loaded": False,
        }
        out_audit.mkdir(parents=True, exist_ok=True)
        atomic_json(out_audit / "STAGE4B3B_PREFLIGHT.json", report)
        print("\nSTAGE 4B3B PREFLIGHT: PASS")
        return 0

    tokenizer, model = load_model(device, args.local_files_only)
    prov = model_provenance(tokenizer, model)
    if prov["hidden_size"] != EXPECTED_DIM:
        raise AssertionError(f"Model hidden_size {prov['hidden_size']} != {EXPECTED_DIM}")
    model_key = sha256_text(json.dumps(prov, sort_keys=True, separators=(",", ":")))

    if args.smoke_test:
        smoke_audit.mkdir(parents=True, exist_ok=True)
        # Deterministic length-spanning development-only fixture.
        ordered = manifest.sort_values(["length", "row_index"]).reset_index(drop=True)
        idx = sorted(set(int(round(q * (len(ordered) - 1))) for q in np.linspace(0, 1, 8)))
        fixture = ordered.iloc[idx].sort_values("row_index")
        seqs = fixture.canonical_sequence.astype(str).tolist()
        t0 = time.time()
        X1, used1 = extract_with_adaptive_batch(tokenizer, model, seqs, device, max(1, args.batch_size), "[smoke-1]")
        X2, used2 = extract_with_adaptive_batch(tokenizer, model, seqs, device, max(1, args.batch_size), "[smoke-2]")
        max_abs = float(np.max(np.abs(X1 - X2)))
        if max_abs > 1e-4:
            raise AssertionError(f"Repeated eval-mode extraction is not stable enough; max_abs_diff={max_abs}")
        report = {
            "stage": "4B3B",
            "mode": "smoke",
            "status": "PASS",
            "fixture_row_indices": fixture.row_index.astype(int).tolist(),
            "fixture_lengths": fixture.length.astype(int).tolist(),
            "shape": list(X1.shape),
            "dtype": str(X1.dtype),
            "finite": bool(np.isfinite(X1).all()),
            "repeat_max_abs_diff": max_abs,
            "used_batch_sizes_first": used1,
            "used_batch_sizes_second": used2,
            "model_provenance": prov,
            "model_provenance_key": model_key,
            "elapsed_seconds": time.time() - t0,
            "protected_test_loaded": False,
        }
        atomic_json(smoke_audit / "STAGE4B3B_SMOKE_REPORT.json", report)
        print("\nSTAGE 4B3B ESM650 SMOKE TEST: PASS")
        print(f"Fixture shape      : {X1.shape}")
        print(f"Repeat max abs diff: {max_abs:.3e}")
        print(f"Report             : {smoke_audit / 'STAGE4B3B_SMOKE_REPORT.json'}")
        return 0

    # Full resumable extraction.
    out_cache.mkdir(parents=True, exist_ok=True)
    out_audit.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_audit / "MODEL_PROVENANCE.json", {**prov, "provenance_key": model_key})

    run_lock_path = out_cache / "ESM650_CACHE_RUN_LOCK.json"
    requested_run_lock = {
        "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
        "manifest_sha256": sha256_file(manifest_path),
        "model_name": MODEL_NAME,
        "model_provenance_key": model_key,
        "pooling": prov["pooling"],
        "max_length": MAX_LENGTH,
        "requested_batch_size": int(args.batch_size),
        "chunk_size": int(args.chunk_size),
        "builder_script_sha256": sha256_file(Path(__file__).resolve()),
    }
    if run_lock_path.is_file():
        existing_run_lock = json.loads(run_lock_path.read_text())
        if existing_run_lock != requested_run_lock:
            raise AssertionError(
                "Existing ESM650 cache run lock differs from this command/code. "
                "Do not mix checkpoints. Archive cache/stage4b3b_esm650_v1 before intentionally starting a new run."
            )
    else:
        atomic_json(run_lock_path, requested_run_lock)

    n_chunks = math.ceil(EXPECTED_ROWS / args.chunk_size)
    start_time = time.time()
    completed_rows = 0
    actual_batch_sizes = []

    try:
        for ci in range(n_chunks):
            s = ci * args.chunk_size
            e = min(EXPECTED_ROWS, (ci + 1) * args.chunk_size)
            rows = manifest.iloc[s:e]
            cp = checkpoint_dir / f"chunk_{ci:04d}_{s:05d}_{e:05d}.npz"
            if cp.is_file():
                _ = validate_checkpoint(cp, rows, model_key)
                completed_rows = e
                elapsed = time.time() - start_time
                rate = completed_rows / elapsed if elapsed > 0 else 0.0
                eta = (EXPECTED_ROWS - completed_rows) / rate if rate > 0 else float("nan")
                print(f"[chunk {ci+1:03d}/{n_chunks:03d}] REUSE rows {s}:{e} | {completed_rows}/{EXPECTED_ROWS} ({100*completed_rows/EXPECTED_ROWS:6.2f}%) | elapsed {hms(elapsed)} | ETA {hms(eta)}", flush=True)
                continue

            seqs = rows.canonical_sequence.astype(str).tolist()
            print(f"[chunk {ci+1:03d}/{n_chunks:03d}] EXTRACT rows {s}:{e} | current batch request={args.batch_size}", flush=True)
            X, used = extract_with_adaptive_batch(tokenizer, model, seqs, device, args.batch_size, f"[chunk {ci+1:03d}/{n_chunks:03d}]")
            actual_batch_sizes.extend(used)
            atomic_npz(
                cp,
                features=X,
                row_start=np.asarray(s, dtype=np.int64),
                row_end=np.asarray(e, dtype=np.int64),
                chunk_signature=np.asarray(chunk_signature(rows)),
                model_key=np.asarray(model_key),
            )
            _ = validate_checkpoint(cp, rows, model_key)
            completed_rows = e
            elapsed = time.time() - start_time
            rate = completed_rows / elapsed if elapsed > 0 else 0.0
            eta = (EXPECTED_ROWS - completed_rows) / rate if rate > 0 else float("nan")
            print(f"[chunk {ci+1:03d}/{n_chunks:03d}] SAVED {cp.name} | {completed_rows}/{EXPECTED_ROWS} ({100*completed_rows/EXPECTED_ROWS:6.2f}%) | elapsed {hms(elapsed)} | ETA {hms(eta)}", flush=True)

        # Atomic assembly.
        final = out_cache / "ESM2_650M_MASKED_SUM_1280_FLOAT32.npy"
        tmp = out_cache / f"ESM2_650M_MASKED_SUM_1280_FLOAT32.npy.tmp.{os.getpid()}"
        if tmp.exists():
            tmp.unlink()
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(EXPECTED_ROWS, EXPECTED_DIM))
        for ci in range(n_chunks):
            s = ci * args.chunk_size
            e = min(EXPECTED_ROWS, (ci + 1) * args.chunk_size)
            rows = manifest.iloc[s:e]
            cp = checkpoint_dir / f"chunk_{ci:04d}_{s:05d}_{e:05d}.npz"
            X = validate_checkpoint(cp, rows, model_key)
            mm[s:e] = X
        mm.flush()
        del mm
        verify = np.load(tmp, mmap_mode="r")
        if verify.shape != (EXPECTED_ROWS, EXPECTED_DIM) or verify.dtype != np.float32:
            raise AssertionError("Final ESM650 cache shape/dtype invalid")
        if not np.isfinite(verify).all():
            raise FloatingPointError("Final ESM650 cache contains NaN/Inf")
        del verify
        os.replace(tmp, final)

        elapsed = time.time() - start_time
        report = {
            "stage": "4B3B",
            "version": "1.0",
            "status": "PASS",
            "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
            "dataset": {
                "track": "B-PRIMARY",
                "role": "development only",
                "rows": EXPECTED_ROWS,
                "positive": EXPECTED_POS,
                "negative": EXPECTED_NEG,
                "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
                "manifest_sha256": sha256_file(manifest_path),
            },
            "features": {
                "path": str(final.relative_to(root)),
                "shape": [EXPECTED_ROWS, EXPECTED_DIM],
                "dtype": "float32",
                "nan_values": 0,
                "inf_values": 0,
                "pooling": prov["pooling"],
            },
            "model_provenance": prov,
            "model_provenance_key": model_key,
            "released_train_script_sha256": sha256_file(released_train),
            "builder_script_sha256": sha256_file(Path(__file__).resolve()),
            "requested_batch_size": args.batch_size,
            "observed_batch_sizes": sorted(set(actual_batch_sizes)) if actual_batch_sizes else ["all_chunks_reused"],
            "chunk_size": args.chunk_size,
            "chunks": n_chunks,
            "resume_contract": "validated atomic chunk checkpoints; rerun identical command to reuse completed chunks",
            "elapsed_seconds": elapsed,
            "elapsed_hms": hms(elapsed),
            "isolation": {
                "labels_used_for_feature_extraction": False,
                "scaling_applied": False,
                "variance_filter_applied": False,
                "mutual_information_applied": False,
                "resampling_applied": False,
                "model_training_applied": False,
                "protected_test_loaded": False,
            },
        }
        report_path = out_audit / "STAGE4B3B_INTEGRITY_REPORT.json"
        atomic_json(report_path, report)
        sha_path = out_audit / "SHA256SUMS.txt"
        write_sha_manifest([final, manifest_path, report_path, out_audit / "MODEL_PROVENANCE.json", run_lock_path, Path(__file__).resolve()], root, sha_path)

        print("\n" + "=" * 104)
        print("STAGE 4B3B ESM2-650M MASKED-SUM CACHE: PASS")
        print("=" * 104)
        print(f"Feature matrix : {final}")
        print(f"Shape/dtype    : ({EXPECTED_ROWS}, {EXPECTED_DIM}) / float32")
        print(f"Integrity      : {report_path}")
        print(f"SHA256         : {sha_path}")
        print(f"Elapsed        : {hms(elapsed)}")
        print("Protected test : False")
        print("NEXT: run 26_stage4b3b_build_raw_fusion_v1.py")
        return 0

    except KeyboardInterrupt:
        print("\nSTAGE 4B3B: PAUSED SAFELY", file=sys.stderr)
        print("Completed chunk checkpoints are durable. Rerun the identical command to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print("\nSTAGE 4B3B ESM2-650M MASKED-SUM CACHE: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise
