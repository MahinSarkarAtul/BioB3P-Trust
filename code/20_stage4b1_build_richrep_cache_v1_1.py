#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B1 Full RichRep Cache Builder v1.1

Purpose
-------
Build the raw, sequence-only 841-dimensional RichRep cache for the complete
B-PRIMARY DEVELOPMENT pool only:
    341 positive + 6,780 negative = 7,121 peptides.

This script intentionally performs NO:
- protected-test loading or feature extraction;
- scaling / standardization;
- variance filtering;
- mutual-information selection;
- undersampling / resampling;
- threshold fitting;
- model training.

Released B3BPFN feature behavior reproduced here
--------------------------------------------------
- iFeatureOmegaCLI families:
  AAC, DPC type 1, CTDC, CTDT, CTDD, PAAC, QSOrder, APAAC,
  GAAC, Moran, Geary
- family outputs are concatenated in that order;
- duplicated COLUMN NAMES are removed, keeping the first occurrence;
- value-based duplicate-column removal is NOT performed.

Durability
----------
- Every family of every chunk is saved atomically.
- Every completed chunk is saved atomically.
- Rerunning the same command automatically validates and reuses checkpoints.
- Ctrl+C / SIGTERM can stop the job; completed family/chunk checkpoints survive.
- A power loss may lose only the currently executing family, not completed work.

Run from project root with the vendored iFeatureOmegaCLI path, e.g.:
    PYTHONPATH="$PWD/vendor/ifeatureomega:$PYTHONPATH" \
    python code/20_stage4b1_build_richrep_cache_v1.py \
      --chunk-size 128 \
      | tee audits/stage4b1_richrep_console.txt

BioB3P-Trust rule: development-stage code must never load the protected
B-PRIMARY 85+85 test. This script contains only the two training-pool paths.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time
import traceback
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# Frozen project contract
# --------------------------------------------------------------------------------------
VERSION = "1.1"
ROOT = Path.home() / "BioB3P_Trust"
REPO = ROOT / "external_repos" / "B3BPFN"

TRAIN_POS = REPO / "data" / "final_model_split" / "train_pos.fasta"
TRAIN_NEG = REPO / "data" / "final_model_split" / "train_neg_pool.fasta"
TRAIN_SCRIPT = REPO / "train_peptide_final.py"

RECIPE_LOCK = ROOT / "locks" / "stage4b0_richrep_v1" / "RICHREP_RECIPE_v1.0.json"
SMOKE_REPORT = ROOT / "audits" / "stage4b0_richrep_smoke_v1" / "RICHREP_SMOKE_REPORT.json"

CACHE_DIR = ROOT / "cache" / "stage4b1_richrep_v1_1"
AUDIT_DIR = ROOT / "audits" / "stage4b1_richrep_v1_1"
CHECKPOINT_DIR = CACHE_DIR / "checkpoints"
FAMILY_CKPT_DIR = CHECKPOINT_DIR / "families"
CHUNK_CKPT_DIR = CHECKPOINT_DIR / "chunks"
FAILURE_DIR = AUDIT_DIR / "failures"

EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_ROWS = EXPECTED_POS + EXPECTED_NEG
EXPECTED_DIM = 841
EXPECTED_IFEATURE_VERSION = "1.0.2"
EXPECTED_FAMILIES = [
    "AAC",
    "DPC type 1",
    "CTDC",
    "CTDT",
    "CTDD",
    "PAAC",
    "QSOrder",
    "APAAC",
    "GAAC",
    "Moran",
    "Geary",
]

# Observed in the already-passed Stage 4B0 smoke test; verified again from the smoke JSON.
EXPECTED_FAMILY_DIMS = {
    "AAC": 20,
    "DPC type 1": 400,
    "CTDC": 39,
    "CTDT": 39,
    "CTDD": 195,
    "PAAC": 23,
    "QSOrder": 46,
    "APAAC": 26,
    "GAAC": 5,
    "Moran": 24,
    "Geary": 24,
}


class GracefulStop(RuntimeError):
    """Raised for SIGTERM so the run state can be written before exit."""


_STOP_SIGNAL = None


def _signal_handler(signum, frame):  # noqa: ARG001
    global _STOP_SIGNAL
    _STOP_SIGNAL = signum
    raise GracefulStop(f"Received signal {signum}; stopping after durable checkpoints already written.")


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------
def now_local() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def format_seconds(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _fsync_directory(path: Path) -> None:
    """Best-effort directory fsync so an atomic rename is durable on Linux filesystems."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Atomic rename still protects against partial-file publication; directory fsync
        # is an additional durability measure that may be unsupported on some filesystems.
        pass


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def atomic_write_json(path: Path, obj: dict) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def atomic_save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    # Ensure the completed temporary archive reaches storage before publication.
    fd = os.open(str(tmp), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def sanitize_family_name(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


# --------------------------------------------------------------------------------------
# FASTA + manifest
# --------------------------------------------------------------------------------------
def read_fasta(path: Path) -> List[Tuple[str, str, str]]:
    """Return (header, raw_sequence, canonical_sequence) in file order."""
    require_file(path, "FASTA")
    records: List[Tuple[str, str, str]] = []
    header = None
    parts: List[str] = []

    with path.open("r", encoding="utf-8") as f:
        for lineno, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    raw_seq = "".join(parts)
                    canonical = "".join(raw_seq.split()).upper()
                    if not canonical:
                        raise ValueError(f"Empty sequence before line {lineno} in {path}")
                    records.append((header, raw_seq, canonical))
                header = line[1:].strip()
                parts = []
            else:
                if header is None:
                    raise ValueError(f"Sequence text before first FASTA header at {path}:{lineno}")
                parts.append(line)

    if header is not None:
        raw_seq = "".join(parts)
        canonical = "".join(raw_seq.split()).upper()
        if not canonical:
            raise ValueError(f"Empty final sequence in {path}")
        records.append((header, raw_seq, canonical))

    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    return records


def build_manifest(pos_records, neg_records) -> Tuple[pd.DataFrame, str]:
    rows = []
    canonical_seen: Dict[str, int] = {}

    def add_records(records, label: int, prefix: str):
        for class_index, (header, raw_seq, canonical) in enumerate(records):
            row_index = len(rows)
            row_id = f"BTR_{prefix}_{class_index:05d}"
            seq_hash = sha256_text(canonical)
            canonical_seen[canonical] = canonical_seen.get(canonical, 0) + 1
            rows.append(
                {
                    "row_index": row_index,
                    "row_id": row_id,
                    "label": label,
                    "class_index": class_index,
                    "source_header": header,
                    "raw_sequence": raw_seq,
                    "canonical_sequence": canonical,
                    "sequence_sha256": seq_hash,
                    "length": len(canonical),
                    "source_split": "B-PRIMARY-development",
                }
            )

    add_records(pos_records, 1, "POS")
    add_records(neg_records, 0, "NEG")
    manifest = pd.DataFrame(rows)

    if len(manifest) != EXPECTED_ROWS:
        raise AssertionError(f"Manifest rows {len(manifest)} != expected {EXPECTED_ROWS}")
    if int((manifest.label == 1).sum()) != EXPECTED_POS:
        raise AssertionError("Positive count mismatch in manifest")
    if int((manifest.label == 0).sum()) != EXPECTED_NEG:
        raise AssertionError("Negative count mismatch in manifest")
    if not manifest.row_index.tolist() == list(range(EXPECTED_ROWS)):
        raise AssertionError("Manifest row order is not contiguous and deterministic")
    if manifest.row_id.duplicated().any():
        raise AssertionError("Generated row_id values are not unique")

    duplicate_sequences = int(manifest.canonical_sequence.duplicated().sum())
    if duplicate_sequences != 0:
        raise AssertionError(
            f"B-PRIMARY development sequence uniqueness check failed: "
            f"found {duplicate_sequences} repeated canonical sequences. "
            "Do not delete them automatically; investigate the source split before continuing."
        )

    signature_lines = [
        f"{r.row_index}\t{r.row_id}\t{r.label}\t{r.sequence_sha256}"
        for r in manifest.itertuples(index=False)
    ]
    dataset_signature = sha256_text("\n".join(signature_lines) + "\n")
    return manifest, dataset_signature


# --------------------------------------------------------------------------------------
# iFeature conversion
# --------------------------------------------------------------------------------------
def encodings_to_df(obj, family: str) -> pd.DataFrame:
    """
    Convert iFeatureOmegaCLI `encodings` to a numeric DataFrame while preserving
    descriptor column names whenever they are supplied by the library.
    """
    enc = getattr(obj, "encodings", None)
    if enc is None:
        raise RuntimeError(f"{family}: iFeatureOmegaCLI produced no encodings")

    if isinstance(enc, pd.DataFrame):
        df = enc.copy()
        if df.shape[1] and str(df.columns[0]).strip().lower() in {
            "name", "sample", "sequence", "id", "#"
        }:
            df = df.iloc[:, 1:]
    else:
        arr = np.asarray(enc, dtype=object)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise RuntimeError(f"{family}: unexpected encodings shape {arr.shape}")

        first_row = [str(x) for x in arr[0]]
        looks_header = (
            len(first_row) >= 2
            and (
                first_row[0].strip().lower() in {"#", "name", "sample", "sequence", "id"}
                or any(family.lower() in x.lower() for x in first_row[1:])
            )
        )
        if looks_header:
            columns = [str(x) for x in arr[0, 1:]]
            data = arr[1:, 1:]
        else:
            # Fallback only; current Stage 4B0 environment produced stable descriptors.
            columns = [f"{family}__{i:04d}" for i in range(arr.shape[1] - 1)]
            data = arr[:, 1:]
        df = pd.DataFrame(data, columns=columns)

    df.columns = [str(c) for c in df.columns]
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.reset_index(drop=True)


def write_chunk_fasta(path: Path, rows: pd.DataFrame) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows.itertuples(index=False):
            f.write(f">{row.row_id}\n{row.canonical_sequence}\n")


# --------------------------------------------------------------------------------------
# Checkpoint validation
# --------------------------------------------------------------------------------------
def feature_names_hash(names: Sequence[str]) -> str:
    return sha256_text("\n".join(names) + "\n")


def family_checkpoint_path(chunk_index: int, family_index: int, family: str) -> Path:
    d = FAMILY_CKPT_DIR / f"chunk_{chunk_index:04d}"
    return d / f"{family_index:02d}_{sanitize_family_name(family)}.npz"


def chunk_checkpoint_path(chunk_index: int) -> Path:
    return CHUNK_CKPT_DIR / f"chunk_{chunk_index:04d}.npz"


def load_family_checkpoint(
    path: Path,
    expected_rows: int,
    expected_family: str,
    expected_dim: int,
    expected_chunk_hash: str,
):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            X = np.asarray(z["X"], dtype=np.float64)
            names = [str(x) for x in z["feature_names"].tolist()]
            family = str(z["family"].item())
            chunk_hash = str(z["chunk_sequence_hash"].item())
        if family != expected_family:
            raise ValueError(f"family {family!r} != {expected_family!r}")
        if chunk_hash != expected_chunk_hash:
            raise ValueError("chunk sequence hash mismatch")
        if X.shape != (expected_rows, expected_dim):
            raise ValueError(f"shape {X.shape} != {(expected_rows, expected_dim)}")
        if len(names) != expected_dim:
            raise ValueError("feature-name count mismatch")
        if np.isinf(X).any():
            raise ValueError("+/-Inf values in checkpoint")
        return X, names
    except Exception as e:
        raise RuntimeError(f"Invalid family checkpoint {path}: {e}") from e


def load_chunk_checkpoint(
    path: Path,
    expected_rows: int,
    expected_chunk_hash: str,
    expected_feature_hash: str | None,
):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            X = np.asarray(z["X"], dtype=np.float64)
            names = [str(x) for x in z["feature_names"].tolist()]
            chunk_hash = str(z["chunk_sequence_hash"].item())
        if chunk_hash != expected_chunk_hash:
            raise ValueError("chunk sequence hash mismatch")
        if X.shape != (expected_rows, EXPECTED_DIM):
            raise ValueError(f"shape {X.shape} != {(expected_rows, EXPECTED_DIM)}")
        if len(names) != EXPECTED_DIM:
            raise ValueError("feature-name count mismatch")
        if np.isinf(X).any():
            raise ValueError("+/-Inf values in checkpoint")
        fhash = feature_names_hash(names)
        if expected_feature_hash is not None and fhash != expected_feature_hash:
            raise ValueError("feature-name/order hash mismatch")
        return X, names, fhash
    except Exception as e:
        raise RuntimeError(f"Invalid chunk checkpoint {path}: {e}") from e


# --------------------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------------------
def load_and_validate_preflight(args):
    require_file(TRAIN_POS, "B-PRIMARY training positive FASTA")
    require_file(TRAIN_NEG, "B-PRIMARY training negative FASTA")
    require_file(TRAIN_SCRIPT, "Released B3BPFN training script")
    require_file(RECIPE_LOCK, "Stage 4B0 recipe lock")
    require_file(SMOKE_REPORT, "Stage 4B0 smoke report")

    recipe = json.loads(RECIPE_LOCK.read_text(encoding="utf-8"))
    smoke = json.loads(SMOKE_REPORT.read_text(encoding="utf-8"))

    families = recipe.get("descriptor_names_to_test")
    if families != EXPECTED_FAMILIES:
        raise AssertionError(f"Recipe family order mismatch: {families}")
    if int(recipe.get("paper_reported_ifeature_dimension_after_duplicate_column_removal", -1)) != EXPECTED_DIM:
        raise AssertionError("Recipe lock no longer reports the expected 841 iFeature dimensions")

    locked_train_hash = recipe.get("source_train_script_sha256")
    actual_train_hash = sha256_file(TRAIN_SCRIPT)
    if locked_train_hash != actual_train_hash:
        raise AssertionError(
            "Released B3BPFN train_peptide_final.py changed after the Stage 4B0 recipe lock.\n"
            f"locked={locked_train_hash}\nactual={actual_train_hash}"
        )

    if smoke.get("protected_test_accessed") is not False:
        raise AssertionError("Stage 4B0 smoke report does not prove training-only access")
    if int(smoke.get("raw_dimension", -1)) != EXPECTED_DIM:
        raise AssertionError("Stage 4B0 raw RichRep dimension was not 841")
    if int(smoke.get("dimension_after_name_dedup", -1)) != EXPECTED_DIM:
        raise AssertionError("Stage 4B0 name-deduplicated RichRep dimension was not 841")

    smoke_dims = {x["family"]: int(x["columns"]) for x in smoke.get("families", [])}
    if smoke_dims != EXPECTED_FAMILY_DIMS:
        raise AssertionError(f"Stage 4B0 family dimensions changed: {smoke_dims}")
    smoke_nans = sum(int(x.get("nan_values", 0)) for x in smoke.get("families", []))
    if smoke_nans != 0:
        raise AssertionError("Stage 4B0 smoke report contained NaNs")

    import iFeatureOmegaCLI  # noqa: F401
    import rdkit

    try:
        ifeature_version = md.version("iFeatureOmegaCLI")
    except md.PackageNotFoundError:
        ifeature_version = "UNKNOWN"
    if ifeature_version != EXPECTED_IFEATURE_VERSION:
        raise AssertionError(
            f"iFeatureOmegaCLI version {ifeature_version} != frozen Stage 4B0 version {EXPECTED_IFEATURE_VERSION}"
        )

    pos_records = read_fasta(TRAIN_POS)
    neg_records = read_fasta(TRAIN_NEG)
    if len(pos_records) != EXPECTED_POS:
        raise AssertionError(f"train_pos.fasta rows {len(pos_records)} != expected {EXPECTED_POS}")
    if len(neg_records) != EXPECTED_NEG:
        raise AssertionError(f"train_neg_pool.fasta rows {len(neg_records)} != expected {EXPECTED_NEG}")

    manifest, dataset_signature = build_manifest(pos_records, neg_records)

    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "iFeatureOmegaCLI": ifeature_version,
        "rdkit": getattr(rdkit, "__version__", "UNKNOWN"),
        "platform": sys.platform,
    }
    try:
        import scipy
        env["scipy"] = scipy.__version__
    except Exception:
        env["scipy"] = "UNAVAILABLE"

    input_hashes = {
        "train_pos_fasta_sha256": sha256_file(TRAIN_POS),
        "train_neg_pool_fasta_sha256": sha256_file(TRAIN_NEG),
        "released_train_script_sha256": actual_train_hash,
        "recipe_lock_sha256": sha256_file(RECIPE_LOCK),
        "smoke_report_sha256": sha256_file(SMOKE_REPORT),
    }

    return recipe, smoke, manifest, dataset_signature, env, input_hashes


def run_signature(dataset_signature: str, input_hashes: dict, chunk_size: int) -> dict:
    source_hash = sha256_file(Path(__file__).resolve())
    payload = {
        "stage": "4B1",
        "version": VERSION,
        "dataset_signature": dataset_signature,
        "chunk_size": chunk_size,
        "expected_rows": EXPECTED_ROWS,
        "expected_dim": EXPECTED_DIM,
        "families": EXPECTED_FAMILIES,
        "family_dims": EXPECTED_FAMILY_DIMS,
        "value_dedup_applied": False,
        "released_duplicate_rule": "drop duplicated column names, keep first",
        "raw_nan_policy": "preserve NaN; reject +/-Inf; downstream transform must be explicit",
        "input_hashes": input_hashes,
        "builder_script_sha256": source_hash,
    }
    payload["signature_sha256"] = sha256_text(json.dumps(payload, sort_keys=True))
    return payload


def establish_or_check_run_signature(signature: dict) -> None:
    path = CACHE_DIR / "RUN_SIGNATURE.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("signature_sha256") != signature.get("signature_sha256"):
            raise RuntimeError(
                "Existing Stage 4B1 checkpoints were created under a different run signature.\n"
                f"Existing: {old.get('signature_sha256')}\n"
                f"Current : {signature.get('signature_sha256')}\n"
                "Do NOT mix them. Rename/archive cache/stage4b1_richrep_v1 and rerun."
            )
    else:
        atomic_write_json(path, signature)


# --------------------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------------------
def write_failure(context: dict, exc: BaseException) -> Path:
    FAILURE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = FAILURE_DIR / f"failure_{stamp}_{os.getpid()}.json"
    obj = {
        "timestamp_local": now_local(),
        "context": context,
        "exception_type": type(exc).__name__,
        "exception": str(exc),
        "traceback": traceback.format_exc(),
    }
    atomic_write_json(path, obj)
    return path


def progress_line(
    *,
    family_index: int,
    family: str,
    chunk_index: int,
    n_chunks: int,
    row_start: int,
    row_end: int,
    completed_rows: int,
    total_rows: int,
    run_start: float,
    state: str,
):
    elapsed = time.time() - run_start
    pct = 100.0 * completed_rows / total_rows
    eta = None
    if completed_rows > 0:
        eta = elapsed / completed_rows * (total_rows - completed_rows)
    print(
        f"Stage 4B1 | {state:<10s} | "
        f"Family {family_index:02d}/{len(EXPECTED_FAMILIES):02d} {family:<12s} | "
        f"Chunk {chunk_index + 1:03d}/{n_chunks:03d} rows {row_start:04d}:{row_end:04d} | "
        f"durable rows {completed_rows:04d}/{total_rows} ({pct:6.2f}%) | "
        f"elapsed {format_seconds(elapsed)} | ETA {format_seconds(eta)}",
        flush=True,
    )


def chunk_sequence_hash(rows: pd.DataFrame) -> str:
    lines = [f"{r.row_id}\t{r.sequence_sha256}" for r in rows.itertuples(index=False)]
    return sha256_text("\n".join(lines) + "\n")


def extract_family_for_chunk(
    protein,
    family: str,
    expected_rows: int,
    expected_dim: int,
) -> Tuple[np.ndarray, List[str]]:
    ok = protein.get_descriptor(family)
    if ok is False:
        raise RuntimeError(f"{family}: get_descriptor returned False")
    df = encodings_to_df(protein, family)
    if len(df) != expected_rows:
        raise RuntimeError(f"{family}: row count {len(df)} != expected {expected_rows}")
    if df.shape[1] != expected_dim:
        raise RuntimeError(f"{family}: dimension {df.shape[1]} != expected {expected_dim}")

    X = df.to_numpy(dtype=np.float64, copy=True)
    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())
    if inf_count:
        raise RuntimeError(
            f"{family}: +/-Inf values detected (Inf={inf_count}); raw Stage 4B1 forbids infinities."
        )
    # Some autocorrelation descriptors (notably Moran/Geary) can be mathematically
    # undefined for particular short/low-variance sequences. Preserve those NaNs in
    # the RAW cache and audit their exact locations. Do not silently impute here.
    return X, [str(c) for c in df.columns]


def process_chunk(
    chunk_index: int,
    rows: pd.DataFrame,
    n_chunks: int,
    durable_rows_before_chunk: int,
    run_start: float,
    canonical_feature_hash: str | None,
):
    import iFeatureOmegaCLI

    ckpt_path = chunk_checkpoint_path(chunk_index)
    chash = chunk_sequence_hash(rows)

    already = load_chunk_checkpoint(
        ckpt_path,
        expected_rows=len(rows),
        expected_chunk_hash=chash,
        expected_feature_hash=canonical_feature_hash,
    )
    if already is not None:
        X, names, fhash = already
        print(
            f"Stage 4B1 | RESUME chunk {chunk_index + 1:03d}/{n_chunks:03d} "
            f"validated ({len(rows)}x{X.shape[1]})",
            flush=True,
        )
        return names, fhash, True

    with tempfile.TemporaryDirectory(prefix=f"biob3p_4b1_c{chunk_index:04d}_") as td:
        fasta = Path(td) / f"chunk_{chunk_index:04d}.fasta"
        write_chunk_fasta(fasta, rows)
        protein = iFeatureOmegaCLI.iProtein(str(fasta))

        family_arrays: List[np.ndarray] = []
        family_names: List[str] = []

        for family_index, family in enumerate(EXPECTED_FAMILIES, 1):
            fpath = family_checkpoint_path(chunk_index, family_index, family)
            expected_dim = EXPECTED_FAMILY_DIMS[family]

            cached = load_family_checkpoint(
                fpath,
                expected_rows=len(rows),
                expected_family=family,
                expected_dim=expected_dim,
                expected_chunk_hash=chash,
            )
            if cached is not None:
                Xf, names = cached
                state = "resume-fam"
            else:
                progress_line(
                    family_index=family_index,
                    family=family,
                    chunk_index=chunk_index,
                    n_chunks=n_chunks,
                    row_start=int(rows.row_index.iloc[0]),
                    row_end=int(rows.row_index.iloc[-1]) + 1,
                    completed_rows=durable_rows_before_chunk,
                    total_rows=EXPECTED_ROWS,
                    run_start=run_start,
                    state="extract",
                )
                Xf, names = extract_family_for_chunk(
                    protein,
                    family,
                    expected_rows=len(rows),
                    expected_dim=expected_dim,
                )
                atomic_save_npz(
                    fpath,
                    X=Xf,
                    feature_names=np.asarray(names, dtype=str),
                    family=np.asarray(family),
                    chunk_sequence_hash=np.asarray(chash),
                )
                state = "saved-fam"

            family_arrays.append(Xf)
            family_names.extend(names)
            print(
                f"  -> {state:<10s} {family:<12s} dim={Xf.shape[1]:4d} "
                f"finite={int(np.isfinite(Xf).sum())}/{Xf.size} nan={int(np.isnan(Xf).sum())} inf={int(np.isinf(Xf).sum())} checkpoint={fpath.name}",
                flush=True,
            )

    raw_X = np.hstack(family_arrays)
    raw_names = list(family_names)
    if raw_X.shape[1] != sum(EXPECTED_FAMILY_DIMS.values()):
        raise AssertionError(f"Raw family concat dimension {raw_X.shape[1]} != 841")

    # Reproduce released B3BPFN behavior exactly: drop duplicated COLUMN NAMES only.
    duplicate_mask = pd.Index(raw_names).duplicated(keep="first")
    duplicate_name_count = int(np.sum(duplicate_mask))
    keep = ~np.asarray(duplicate_mask, dtype=bool)
    X = raw_X[:, keep]
    names = [n for n, k in zip(raw_names, keep) if k]

    if X.shape != (len(rows), EXPECTED_DIM):
        raise RuntimeError(
            f"Chunk {chunk_index}: post-name-dedup shape {X.shape} != ({len(rows)}, {EXPECTED_DIM}); "
            f"duplicate-name count={duplicate_name_count}"
        )
    if np.isinf(X).any():
        raise RuntimeError(f"Chunk {chunk_index}: +/-Inf values after concatenation")

    fhash = feature_names_hash(names)
    if canonical_feature_hash is not None and fhash != canonical_feature_hash:
        raise RuntimeError(
            f"Chunk {chunk_index}: feature-name/order hash changed across chunks\n"
            f"expected={canonical_feature_hash}\nactual={fhash}"
        )

    atomic_save_npz(
        ckpt_path,
        X=X,
        feature_names=np.asarray(names, dtype=str),
        chunk_sequence_hash=np.asarray(chash),
        duplicate_name_columns=np.asarray(duplicate_name_count, dtype=np.int64),
        nan_values=np.asarray(int(np.isnan(X).sum()), dtype=np.int64),
    )
    print(
        f"Stage 4B1 | CHECKPOINT SAVED | chunk {chunk_index + 1:03d}/{n_chunks:03d} | "
        f"shape={X.shape} | duplicate-name columns removed={duplicate_name_count}",
        flush=True,
    )
    return names, fhash, False


# --------------------------------------------------------------------------------------
# Final assembly + audit
# --------------------------------------------------------------------------------------
def write_manifest(manifest: pd.DataFrame) -> Path:
    path = CACHE_DIR / "B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    manifest.to_csv(tmp, index=False)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)
    return path


def assemble_final_cache(manifest: pd.DataFrame, chunk_size: int, canonical_feature_hash: str):
    final_path = CACHE_DIR / "RICHREP_841_RAW_FLOAT64.npy"
    tmp_path = CACHE_DIR / f"RICHREP_841_RAW_FLOAT64.npy.tmp.{os.getpid()}"

    if tmp_path.exists():
        tmp_path.unlink()

    mm = np.lib.format.open_memmap(
        tmp_path,
        mode="w+",
        dtype=np.float64,
        shape=(EXPECTED_ROWS, EXPECTED_DIM),
    )

    n_chunks = math.ceil(EXPECTED_ROWS / chunk_size)
    canonical_names = None
    duplicate_name_counts = []

    for chunk_index in range(n_chunks):
        start = chunk_index * chunk_size
        end = min(EXPECTED_ROWS, start + chunk_size)
        rows = manifest.iloc[start:end]
        chash = chunk_sequence_hash(rows)
        loaded = load_chunk_checkpoint(
            chunk_checkpoint_path(chunk_index),
            expected_rows=len(rows),
            expected_chunk_hash=chash,
            expected_feature_hash=canonical_feature_hash,
        )
        if loaded is None:
            raise RuntimeError(f"Missing completed chunk checkpoint {chunk_index}")
        X, names, fhash = loaded
        if fhash != canonical_feature_hash:
            raise RuntimeError(f"Chunk {chunk_index} feature hash mismatch during final assembly")
        if canonical_names is None:
            canonical_names = names
        elif names != canonical_names:
            raise RuntimeError(f"Chunk {chunk_index} feature-name ordering differs from chunk 0")
        mm[start:end, :] = X

        with np.load(chunk_checkpoint_path(chunk_index), allow_pickle=False) as z:
            duplicate_name_counts.append(int(z["duplicate_name_columns"].item()))

    mm.flush()
    del mm

    # Final hard validation before atomic publish.
    final_mm = np.load(tmp_path, mmap_mode="r", allow_pickle=False)
    if final_mm.shape != (EXPECTED_ROWS, EXPECTED_DIM):
        raise RuntimeError(f"Final temp cache shape {final_mm.shape} is invalid")
    total_values = int(final_mm.size)
    nan_count = int(np.isnan(final_mm).sum())
    inf_count = int(np.isinf(final_mm).sum())
    if inf_count:
        raise RuntimeError(f"Final temp RAW cache has forbidden infinities: Inf={inf_count}")
    del final_mm

    os.replace(tmp_path, final_path)
    _fsync_directory(final_path.parent)
    return final_path, canonical_names, duplicate_name_counts


def write_nan_audit(manifest: pd.DataFrame, chunk_size: int):
    """Audit every preserved NaN in family checkpoints; infinities are fatal."""
    rows_out = []
    family_counts = {fam: 0 for fam in EXPECTED_FAMILIES}
    n_chunks = math.ceil(EXPECTED_ROWS / chunk_size)

    for chunk_index in range(n_chunks):
        start = chunk_index * chunk_size
        end = min(EXPECTED_ROWS, start + chunk_size)
        chunk_manifest = manifest.iloc[start:end].reset_index(drop=True)
        for family_index, family in enumerate(EXPECTED_FAMILIES, 1):
            path = family_checkpoint_path(chunk_index, family_index, family)
            if not path.exists():
                raise RuntimeError(f"Missing family checkpoint during NaN audit: {path}")
            with np.load(path, allow_pickle=False) as z:
                X = np.asarray(z["X"], dtype=np.float64)
                names = [str(x) for x in z["feature_names"].tolist()]
            if np.isinf(X).any():
                raise RuntimeError(f"{family} chunk {chunk_index}: +/-Inf found during final NaN audit")
            rr, cc = np.where(np.isnan(X))
            family_counts[family] += int(len(rr))
            for r, c in zip(rr.tolist(), cc.tolist()):
                m = chunk_manifest.iloc[r]
                rows_out.append({
                    "row_index": int(m["row_index"]),
                    "row_id": str(m["row_id"]),
                    "label": int(m["label"]),
                    "family": family,
                    "feature_name": names[c],
                    "feature_index_within_family": int(c),
                })

    loc_path = AUDIT_DIR / "RAW_NAN_LOCATIONS.csv"
    atomic_write_csv(
        loc_path,
        ["row_index", "row_id", "label", "family", "feature_name", "feature_index_within_family"],
        rows_out,
    )
    fam_path = AUDIT_DIR / "RAW_NAN_COUNTS_BY_FAMILY.csv"
    atomic_write_csv(
        fam_path,
        ["family_order", "family", "nan_values"],
        [
            {"family_order": i, "family": fam, "nan_values": family_counts[fam]}
            for i, fam in enumerate(EXPECTED_FAMILIES, 1)
        ],
    )
    rows_with_nan = len({r["row_index"] for r in rows_out})
    features_with_nan = len({(r["family"], r["feature_name"]) for r in rows_out})
    return {
        "nan_values": len(rows_out),
        "rows_with_any_nan": rows_with_nan,
        "features_with_any_nan": features_with_nan,
        "counts_by_family": family_counts,
        "locations_path": loc_path,
        "family_counts_path": fam_path,
    }


def write_sha256s(paths: Sequence[Path]) -> Path:
    out = AUDIT_DIR / "SHA256SUMS.txt"
    lines = []
    for p in paths:
        if p.exists() and p.is_file():
            lines.append(f"{sha256_file(p)}  {p.relative_to(ROOT)}")
    atomic_write_text(out, "\n".join(lines) + "\n")
    return out


def finalize_outputs(
    recipe,
    smoke,
    manifest,
    dataset_signature,
    env,
    input_hashes,
    signature,
    chunk_size,
    run_start,
    canonical_feature_hash,
):
    manifest_path = write_manifest(manifest)
    final_path, feature_names, duplicate_name_counts = assemble_final_cache(
        manifest, chunk_size, canonical_feature_hash
    )
    nan_audit = write_nan_audit(manifest, chunk_size)

    feature_names_path = CACHE_DIR / "RICHREP_841_FEATURE_NAMES.json"
    atomic_write_json(
        feature_names_path,
        {
            "version": VERSION,
            "dimension": len(feature_names),
            "feature_names_sha256": feature_names_hash(feature_names),
            "feature_names": feature_names,
        },
    )

    family_dim_rows = [
        {"family_order": i, "family": fam, "dimension": EXPECTED_FAMILY_DIMS[fam]}
        for i, fam in enumerate(EXPECTED_FAMILIES, 1)
    ]
    family_dims_path = AUDIT_DIR / "FAMILY_DIMENSIONS.csv"
    atomic_write_csv(family_dims_path, ["family_order", "family", "dimension"], family_dim_rows)

    final_array = np.load(final_path, mmap_mode="r", allow_pickle=False)
    final_min = float(np.nanmin(final_array))
    final_max = float(np.nanmax(final_array))
    final_mean = float(np.nanmean(final_array))
    final_std = float(np.nanstd(final_array))
    del final_array

    elapsed = time.time() - run_start
    duplicate_name_set = sorted(set(duplicate_name_counts))
    report = {
        "stage": "4B1",
        "version": VERSION,
        "status": "PASS",
        "completed_local": now_local(),
        "elapsed_seconds": round(elapsed, 3),
        "elapsed_hms": format_seconds(elapsed),
        "dataset": {
            "track": "B-PRIMARY",
            "role": "development only",
            "positive_rows": EXPECTED_POS,
            "negative_rows": EXPECTED_NEG,
            "total_rows": EXPECTED_ROWS,
            "unique_canonical_sequences": int(manifest.canonical_sequence.nunique()),
            "dataset_signature_sha256": dataset_signature,
        },
        "features": {
            "families": EXPECTED_FAMILIES,
            "family_dimensions": EXPECTED_FAMILY_DIMS,
            "raw_dimension": int(sum(EXPECTED_FAMILY_DIMS.values())),
            "final_dimension": EXPECTED_DIM,
            "feature_names_sha256": canonical_feature_hash,
            "duplicate_name_columns_removed_per_chunk_unique_values": duplicate_name_set,
            "duplicate_rule": "released B3BPFN: duplicated column names removed, keep first",
            "value_based_duplicate_removal_applied": False,
            "dtype": "float64",
            "raw_nan_policy": "preserved and audited; no imputation in Stage 4B1",
            "raw_nan_values": nan_audit["nan_values"],
            "rows_with_any_raw_nan": nan_audit["rows_with_any_nan"],
            "features_with_any_raw_nan": nan_audit["features_with_any_nan"],
            "raw_nan_counts_by_family": nan_audit["counts_by_family"],
            "raw_inf_values": 0,
            "all_values_finite": nan_audit["nan_values"] == 0,
            "global_min_ignoring_nan": final_min,
            "global_max_ignoring_nan": final_max,
            "global_mean_ignoring_nan": final_mean,
            "global_std_ignoring_nan": final_std,
        },
        "isolation": {
            "protected_test_loaded_by_this_script": False,
            "scaling_applied": False,
            "variance_filter_applied": False,
            "mutual_information_selection_applied": False,
            "resampling_applied": False,
            "model_training_applied": False,
        },
        "environment": env,
        "input_hashes": input_hashes,
        "run_signature": signature,
        "source_evidence": {
            "recipe_lock": str(RECIPE_LOCK.relative_to(ROOT)),
            "smoke_report": str(SMOKE_REPORT.relative_to(ROOT)),
            "released_train_script": str(TRAIN_SCRIPT.relative_to(ROOT)),
            "paper_faithful_historical_software_note": recipe.get("status"),
        },
        "artifacts": {
            "feature_matrix": str(final_path.relative_to(ROOT)),
            "manifest": str(manifest_path.relative_to(ROOT)),
            "feature_names": str(feature_names_path.relative_to(ROOT)),
            "family_dimensions": str(family_dims_path.relative_to(ROOT)),
            "raw_nan_locations": str(nan_audit["locations_path"].relative_to(ROOT)),
            "raw_nan_counts_by_family": str(nan_audit["family_counts_path"].relative_to(ROOT)),
            "checkpoint_root": str(CHECKPOINT_DIR.relative_to(ROOT)),
        },
    }

    report_path = AUDIT_DIR / "STAGE4B1_INTEGRITY_REPORT.json"
    atomic_write_json(report_path, report)

    metadata_path = CACHE_DIR / "METADATA.json"
    atomic_write_json(metadata_path, report)

    sha_path = write_sha256s(
        [
            TRAIN_POS,
            TRAIN_NEG,
            TRAIN_SCRIPT,
            RECIPE_LOCK,
            SMOKE_REPORT,
            Path(__file__).resolve(),
            final_path,
            manifest_path,
            feature_names_path,
            family_dims_path,
            nan_audit["locations_path"],
            nan_audit["family_counts_path"],
            report_path,
            metadata_path,
            CACHE_DIR / "RUN_SIGNATURE.json",
        ]
    )

    return report_path, sha_path, final_path, manifest_path, feature_names_path


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Build the resumable 7,121 x 841 B-PRIMARY RAW RichRep cache with NaN auditing.")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Peptides per durable chunk (default: 128). Must remain identical when resuming this run.",
    )
    p.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate locks, package versions, input counts/hashes, and dataset signature; do not extract features.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.chunk_size < 1 or args.chunk_size > EXPECTED_ROWS:
        raise SystemExit(f"--chunk-size must be between 1 and {EXPECTED_ROWS}")

    signal.signal(signal.SIGTERM, _signal_handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _signal_handler)

    run_start = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    FAMILY_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CHUNK_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 110)
    print("BioB3P-Trust — Stage 4B1 Full RichRep Cache Builder v1.1")
    print("=" * 110)
    print("Contract: B-PRIMARY DEVELOPMENT ONLY | 341 positive + 6780 negative | raw RichRep only")
    print("Raw descriptor cache preserves NaN audit values | Inf is forbidden | No scaling/selection/resampling/model/test")
    print()

    context = {"stage": "preflight"}
    try:
        recipe, smoke, manifest, dataset_signature, env, input_hashes = load_and_validate_preflight(args)
        signature = run_signature(dataset_signature, input_hashes, args.chunk_size)
        establish_or_check_run_signature(signature)

        preflight = {
            "stage": "4B1",
            "version": VERSION,
            "status": "PASS",
            "timestamp_local": now_local(),
            "chunk_size": args.chunk_size,
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "expected_dim": EXPECTED_DIM,
            "dataset_signature_sha256": dataset_signature,
            "environment": env,
            "input_hashes": input_hashes,
            "run_signature_sha256": signature["signature_sha256"],
        }
        atomic_write_json(AUDIT_DIR / "STAGE4B1_PREFLIGHT.json", preflight)

        print("PREFLIGHT: PASS")
        print(f"  rows            : {EXPECTED_ROWS} ({EXPECTED_POS} pos + {EXPECTED_NEG} neg)")
        print(f"  unique sequences: {manifest.canonical_sequence.nunique()}")
        print(f"  RichRep dim     : {EXPECTED_DIM}")
        print(f"  iFeatureOmegaCLI: {env['iFeatureOmegaCLI']}")
        print(f"  RDKit           : {env['rdkit']}")
        print(f"  dataset SHA sig : {dataset_signature}")
        print(f"  run signature   : {signature['signature_sha256']}")
        print(f"  chunk size      : {args.chunk_size}")
        print()

        if args.preflight_only:
            print(f"WROTE: {AUDIT_DIR / 'STAGE4B1_PREFLIGHT.json'}")
            print("STAGE 4B1 PREFLIGHT: PASS")
            return 0

        n_chunks = math.ceil(EXPECTED_ROWS / args.chunk_size)
        canonical_feature_hash = None
        canonical_feature_names = None
        durable_rows = 0

        # Count already-completed chunks from the beginning only after full validation.
        for chunk_index in range(n_chunks):
            start = chunk_index * args.chunk_size
            end = min(EXPECTED_ROWS, start + args.chunk_size)
            rows = manifest.iloc[start:end]
            context = {"stage": "extract", "chunk_index": chunk_index, "row_start": start, "row_end": end}

            names, fhash, reused = process_chunk(
                chunk_index=chunk_index,
                rows=rows,
                n_chunks=n_chunks,
                durable_rows_before_chunk=durable_rows,
                run_start=run_start,
                canonical_feature_hash=canonical_feature_hash,
            )

            if canonical_feature_hash is None:
                canonical_feature_hash = fhash
                canonical_feature_names = names
            else:
                if fhash != canonical_feature_hash or names != canonical_feature_names:
                    raise RuntimeError(f"Feature identity changed at chunk {chunk_index}")

            durable_rows = end
            elapsed = time.time() - run_start
            pct = 100.0 * durable_rows / EXPECTED_ROWS
            eta = elapsed / durable_rows * (EXPECTED_ROWS - durable_rows) if durable_rows else None
            print(
                f"PROGRESS | durable rows {durable_rows}/{EXPECTED_ROWS} ({pct:6.2f}%) | "
                f"elapsed {format_seconds(elapsed)} | ETA {format_seconds(eta)} | "
                f"chunk {'REUSED' if reused else 'SAVED'}",
                flush=True,
            )
            print()

        if canonical_feature_hash is None:
            raise RuntimeError("No chunks were processed")

        context = {"stage": "finalize"}
        report_path, sha_path, final_path, manifest_path, feature_names_path = finalize_outputs(
            recipe=recipe,
            smoke=smoke,
            manifest=manifest,
            dataset_signature=dataset_signature,
            env=env,
            input_hashes=input_hashes,
            signature=signature,
            chunk_size=args.chunk_size,
            run_start=run_start,
            canonical_feature_hash=canonical_feature_hash,
        )

        elapsed = time.time() - run_start
        state = {
            "stage": "4B1",
            "version": VERSION,
            "status": "PASS",
            "completed_local": now_local(),
            "elapsed_seconds": round(elapsed, 3),
            "elapsed_hms": format_seconds(elapsed),
            "durable_rows": EXPECTED_ROWS,
            "total_rows": EXPECTED_ROWS,
        }
        atomic_write_json(AUDIT_DIR / "RUN_STATE.json", state)

        print("=" * 110)
        print("STAGE 4B1 RICHREP CACHE: PASS")
        print(f"Feature matrix : {final_path}")
        print(f"Manifest       : {manifest_path}")
        print(f"Feature names  : {feature_names_path}")
        print(f"Integrity report: {report_path}")
        print(f"SHA256SUMS     : {sha_path}")
        print(f"Elapsed        : {format_seconds(elapsed)}")
        print("Protected test loaded by this script: False")
        print("=" * 110)
        return 0

    except (KeyboardInterrupt, GracefulStop) as exc:
        elapsed = time.time() - run_start
        state = {
            "stage": "4B1",
            "version": VERSION,
            "status": "PAUSED",
            "timestamp_local": now_local(),
            "elapsed_seconds": round(elapsed, 3),
            "elapsed_hms": format_seconds(elapsed),
            "message": str(exc),
            "resume_instruction": "Rerun the identical command; validated family/chunk checkpoints will be reused.",
        }
        atomic_write_json(AUDIT_DIR / "RUN_STATE.json", state)
        print("\nSTAGE 4B1: PAUSED SAFELY", file=sys.stderr)
        print("Completed family/chunk checkpoints remain durable.", file=sys.stderr)
        print("Rerun the identical command to resume.", file=sys.stderr)
        return 130

    except BaseException as exc:
        failure_path = write_failure(context, exc)
        elapsed = time.time() - run_start
        state = {
            "stage": "4B1",
            "version": VERSION,
            "status": "FAIL",
            "timestamp_local": now_local(),
            "elapsed_seconds": round(elapsed, 3),
            "elapsed_hms": format_seconds(elapsed),
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "failure_log": str(failure_path),
        }
        atomic_write_json(AUDIT_DIR / "RUN_STATE.json", state)
        print("\nSTAGE 4B1 RICHREP CACHE: FAIL", file=sys.stderr)
        print(f"Reason: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Failure log: {failure_path}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
