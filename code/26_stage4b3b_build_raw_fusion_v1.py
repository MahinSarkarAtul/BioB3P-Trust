#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3B Raw 2,121-D Fusion Builder v1.0

Concatenate, in the exact locked B-PRIMARY development-manifest row order:
    RichRep raw 841-D (Stage 4B1)
    + ESM2-650M masked-sum 1,280-D (Stage 4B3B)
    = raw fused 2,121-D

This is a raw sequence-derived cache only. It deliberately preserves the 72
RichRep NaNs and performs NO imputation, variance filtering, scaling, MI,
resampling, thresholding, or model training. Those operations belong inside
nested training folds in Stage 4B3C.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_ROWS = 7121
EXPECTED_RICH = 841
EXPECTED_ESM = 1280
EXPECTED_FUSED = 2121
EXPECTED_NAN = 72
EXPECTED_DATASET_SIGNATURE = "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def dataset_signature(df: pd.DataFrame) -> str:
    lines = [f"{int(r.row_index)}\t{r.row_id}\t{int(r.label)}\t{r.sequence_sha256}" for r in df.itertuples(index=False)]
    return sha256_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--chunk-size", type=int, default=256)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    rich_dir = root / "cache" / "stage4b1_richrep_v1_1"
    esm_dir = root / "cache" / "stage4b3b_esm650_v1"
    out_dir = root / "cache" / "stage4b3b_fusion2121_v1"
    audit_dir = root / "audits" / "stage4b3b_fusion2121_v1"

    manifest_path = rich_dir / "B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    rich_path = rich_dir / "RICHREP_841_RAW_FLOAT64.npy"
    rich_names_path = rich_dir / "RICHREP_841_FEATURE_NAMES.json"
    rich_report_path = root / "audits" / "stage4b1_richrep_v1_1" / "STAGE4B1_INTEGRITY_REPORT.json"
    esm_path = esm_dir / "ESM2_650M_MASKED_SUM_1280_FLOAT32.npy"
    esm_report_path = root / "audits" / "stage4b3b_esm650_v1" / "STAGE4B3B_INTEGRITY_REPORT.json"
    survivor_lock = root / "locks" / "stage4b3a_survivors_v1" / "STAGE4B3A_SURVIVOR_EXPERIMENT_LOCK_v1.0.json"

    for p, label in [
        (manifest_path, "manifest"), (rich_path, "RichRep cache"), (rich_names_path, "RichRep feature names"),
        (rich_report_path, "Stage4B1 report"), (esm_path, "ESM650 cache"), (esm_report_path, "Stage4B3B ESM report"),
        (survivor_lock, "Stage4B3A survivor lock"),
    ]:
        require(p, label)

    manifest = pd.read_csv(manifest_path)
    if len(manifest) != EXPECTED_ROWS or dataset_signature(manifest) != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError("Manifest/dataset signature mismatch")

    rich_report = json.loads(rich_report_path.read_text())
    esm_report = json.loads(esm_report_path.read_text())
    lock = json.loads(survivor_lock.read_text())
    if rich_report.get("status") != "PASS" or esm_report.get("status") != "PASS" or lock.get("status") != "PASS":
        raise AssertionError("Prerequisite stage is not PASS")
    if esm_report.get("dataset", {}).get("dataset_signature_sha256") != EXPECTED_DATASET_SIGNATURE:
        raise AssertionError("ESM650 cache does not bind to the locked dataset")
    if bool(esm_report.get("isolation", {}).get("protected_test_loaded")):
        raise AssertionError("ESM650 report indicates protected-test access")

    rich = np.load(rich_path, mmap_mode="r")
    esm = np.load(esm_path, mmap_mode="r")
    if rich.shape != (EXPECTED_ROWS, EXPECTED_RICH):
        raise AssertionError(f"RichRep shape invalid: {rich.shape}")
    if esm.shape != (EXPECTED_ROWS, EXPECTED_ESM):
        raise AssertionError(f"ESM650 shape invalid: {esm.shape}")
    if int(np.isinf(rich).sum()) != 0 or int(np.isinf(esm).sum()) != 0:
        raise AssertionError("Input cache contains forbidden infinity")
    rich_nan = int(np.isnan(rich).sum())
    if rich_nan != EXPECTED_NAN:
        raise AssertionError(f"Expected 72 RichRep raw NaNs, found {rich_nan}")
    if int(np.isnan(esm).sum()) != 0:
        raise AssertionError("ESM650 cache contains NaN")

    names_obj = json.loads(rich_names_path.read_text())
    if isinstance(names_obj, dict):
        rich_names = names_obj.get("feature_names", names_obj.get("names"))
    else:
        rich_names = names_obj
    if not isinstance(rich_names, list) or len(rich_names) != EXPECTED_RICH or len(set(map(str, rich_names))) != EXPECTED_RICH:
        raise AssertionError("RichRep feature-name list invalid")
    fused_names = [f"RichRep::{x}" for x in rich_names] + [f"ESM2_650M_MASKED_SUM::dim_{i:04d}" for i in range(EXPECTED_ESM)]
    if len(fused_names) != EXPECTED_FUSED or len(set(fused_names)) != EXPECTED_FUSED:
        raise AssertionError("Fused feature names are not exactly 2,121 unique values")

    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / "FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy"
    tmp = out_dir / f"FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy.tmp.{os.getpid()}"
    if tmp.exists():
        tmp.unlink()
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(EXPECTED_ROWS, EXPECTED_FUSED))

    for s in range(0, EXPECTED_ROWS, args.chunk_size):
        e = min(EXPECTED_ROWS, s + args.chunk_size)
        mm[s:e, :EXPECTED_RICH] = rich[s:e].astype(np.float32, copy=False)
        mm[s:e, EXPECTED_RICH:] = esm[s:e].astype(np.float32, copy=False)
        mm.flush()
        print(f"Fusion rows {s}:{e} | {e}/{EXPECTED_ROWS} ({100*e/EXPECTED_ROWS:6.2f}%)", flush=True)
    del mm

    fused = np.load(tmp, mmap_mode="r")
    if fused.shape != (EXPECTED_ROWS, EXPECTED_FUSED) or fused.dtype != np.float32:
        raise AssertionError("Fused temp cache shape/dtype invalid")
    nan_count = int(np.isnan(fused).sum())
    inf_count = int(np.isinf(fused).sum())
    if nan_count != EXPECTED_NAN or inf_count != 0:
        raise AssertionError(f"Fused raw missingness invalid: NaN={nan_count}, Inf={inf_count}")
    del fused
    os.replace(tmp, final)

    names_path = out_dir / "FUSED_2121_FEATURE_NAMES.json"
    atomic_json(names_path, {
        "feature_names": fused_names,
        "richrep_count": EXPECTED_RICH,
        "esm2_650m_count": EXPECTED_ESM,
        "total": EXPECTED_FUSED,
        "order": "RichRep first, ESM2-650M masked-sum second",
    })

    report = {
        "stage": "4B3B-Fusion2121",
        "version": "1.0",
        "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
        "rows": EXPECTED_ROWS,
        "components": {
            "RichRep": {"path": str(rich_path.relative_to(root)), "dimensions": EXPECTED_RICH, "dtype_source": str(rich.dtype), "raw_nan_values": rich_nan},
            "ESM2_650M_masked_sum": {"path": str(esm_path.relative_to(root)), "dimensions": EXPECTED_ESM, "dtype_source": str(esm.dtype), "raw_nan_values": 0},
        },
        "fused": {
            "path": str(final.relative_to(root)),
            "shape": [EXPECTED_ROWS, EXPECTED_FUSED],
            "dtype": "float32",
            "raw_nan_values": nan_count,
            "raw_inf_values": inf_count,
            "feature_names": str(names_path.relative_to(root)),
        },
        "isolation": {
            "imputation_applied": False,
            "variance_filter_applied": False,
            "scaling_applied": False,
            "mutual_information_applied": False,
            "resampling_applied": False,
            "model_training_applied": False,
            "protected_test_loaded": False,
        },
        "downstream_rule": "Stage 4B3C must apply NaN->0 and every learnable preprocessing/MI decision within the applicable training partition only.",
    }
    report_path = audit_dir / "STAGE4B3B_FUSION2121_INTEGRITY_REPORT.json"
    atomic_json(report_path, report)
    sha_path = audit_dir / "SHA256SUMS.txt"
    sha_path.write_text(
        f"{sha256_file(final)}  {final.relative_to(root)}\n"
        f"{sha256_file(names_path)}  {names_path.relative_to(root)}\n"
        f"{sha256_file(report_path)}  {report_path.relative_to(root)}\n"
        f"{sha256_file(manifest_path)}  {manifest_path.relative_to(root)}\n"
    )

    print("\n" + "=" * 104)
    print("STAGE 4B3B RAW 2,121-D FUSION: PASS")
    print("=" * 104)
    print(f"Fused matrix   : {final}")
    print(f"Shape/dtype    : ({EXPECTED_ROWS}, {EXPECTED_FUSED}) / float32")
    print(f"Raw NaN / Inf : {nan_count} / {inf_count}")
    print(f"Feature names  : {names_path}")
    print(f"Integrity      : {report_path}")
    print("Protected test : False")
    print("NEXT: send the Stage 4B3A/B audit evidence pack for review before creating the TabPFN execution environment/runner.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nSTAGE 4B3B RAW 2,121-D FUSION: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
