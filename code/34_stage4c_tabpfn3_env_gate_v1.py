#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4C TabPFN-3 environment/checkpoint gate v1.0

No performance evaluation occurs here.
This script:
1) verifies the current environment and protected core versions,
2) requires TabPFN 8.4.0,
3) explicitly loads the TabPFN-3 default and binary-specialized classifier checkpoints,
4) records their active inference configuration and SHA256,
5) verifies that the checkpoints support the locked Stage-4C problem size,
6) never loads the protected 85+85 test.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"
EXPECTED_TABPFN = "8.4.0"
EXPECTED_ROWS = 7121
EXPECTED_FEATURES = 2121
K = 700
CHECKPOINTS = {
    "v3_default": {
        "filename": "tabpfn-v3-classifier-v3_default.ckpt",
        "sha256": "d0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988",
    },
    "v3_binary": {
        "filename": "tabpfn-v3-classifier-v3_20260417_binary.ckpt",
        "sha256": "1f9949fd52e20b6ed8ece20b3b37242d2abbbf337d14b461a4244f9318031a88",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "<NOT_INSTALLED>"


def find_checkpoint(filename: str) -> Path | None:
    candidates = []
    env = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if env:
        candidates.append(Path(env) / filename)
    candidates.extend([
        Path.home() / ".cache/tabpfn" / filename,
        Path.home() / ".cache/tabpfn/models" / filename,
    ])
    for p in candidates:
        if p.is_file():
            return p.resolve()
    # bounded recursive search in the usual cache root only
    root = Path.home() / ".cache/tabpfn"
    if root.is_dir():
        hits = list(root.rglob(filename))
        if hits:
            return hits[0].resolve()
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--prepare-checkpoints", action="store_true",
                    help="Trigger official TabPFN model loading/download/license flow for both v3 checkpoints.")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    audit = root / "audits/stage4c_tabpfn3_modern_v1"
    audit.mkdir(parents=True, exist_ok=True)

    print("=" * 112)
    print("STAGE 4C TABPFN-3 ENVIRONMENT / CHECKPOINT GATE")
    print("=" * 112)
    print(f"Root          : {root}")
    print(f"Python        : {sys.version.split()[0]}")
    print(f"Torch         : {torch.__version__}")
    print(f"CUDA runtime  : {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
        print(f"VRAM total    : {torch.cuda.get_device_properties(0).total_memory/(1024**3):.2f} GiB")
    print(f"TabPFN        : {version('tabpfn')}")

    if version("tabpfn") != EXPECTED_TABPFN:
        raise SystemExit(
            f"GATE STOP: tabpfn=={EXPECTED_TABPFN} is required, found {version('tabpfn')}.\n"
            "Use the included safe upgrade helper first:\n"
            "  bash code/00_stage4c_safe_upgrade_tabpfn840.sh --dry-run\n"
            "and only apply after that audit says SAFE."
        )
    if not torch.cuda.is_available():
        raise SystemExit("GATE STOP: CUDA GPU is required for the scientific Stage 4C run.")

    # Protected core snapshot. We record rather than mutate anything here.
    software = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "scikit_learn": version("scikit-learn"),
        "pandas": version("pandas"),
        "transformers": version("transformers"),
        "tabpfn": version("tabpfn"),
        "lightgbm": version("lightgbm"),
    }

    # Verify development assets exist without opening any test file.
    manifest = root / "cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv"
    fused = root / "cache/stage4b3b_fusion2121_v1/FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy"
    names = root / "cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json"
    for p in [manifest, fused, names]:
        if not p.is_file():
            raise SystemExit(f"GATE STOP: required development artifact missing: {p}")
    d = pd.read_csv(manifest)
    if len(d) != EXPECTED_ROWS or set(d.source_split.astype(str)) != {"B-PRIMARY-development"}:
        raise SystemExit("GATE STOP: development manifest contract changed or includes non-development rows.")
    x = np.load(fused, mmap_mode="r")
    if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
        raise SystemExit(f"GATE STOP: Fusion shape is {x.shape}, expected {(EXPECTED_ROWS, EXPECTED_FEATURES)}")

    from tabpfn import TabPFNClassifier

    checkpoint_report = {}
    for key, spec in CHECKPOINTS.items():
        path = find_checkpoint(spec["filename"])
        if path is None and args.prepare_checkpoints:
            print(f"\nPreparing {key}: {spec['filename']}")
            print("If prompted, use the official Prior Labs license/authentication flow.")
            model = TabPFNClassifier(
                model_path=spec["filename"],
                n_estimators=1,
                device="cuda",
                fit_mode="low_memory",
                memory_saving_mode=True,
                random_state=0,
                show_progress_bar=False,
            )
            cfg = model.get_inference_config()  # triggers model/checkpoint initialization/download
            del model
            torch.cuda.empty_cache()
            path = find_checkpoint(spec["filename"])
        if path is None:
            raise SystemExit(
                f"GATE STOP: {spec['filename']} not found. Run:\n"
                "  python code/34_stage4c_tabpfn3_env_gate_v1.py --prepare-checkpoints\n"
                "The official TabPFN flow may ask you to accept its non-commercial model license."
            )
        actual = sha256_file(path)
        if actual != spec["sha256"]:
            raise SystemExit(
                f"GATE STOP: checkpoint hash mismatch for {path}\n"
                f"expected {spec['sha256']}\nactual   {actual}"
            )

        model = TabPFNClassifier(
            model_path=str(path),
            n_estimators=1,
            device="cuda",
            fit_mode="low_memory",
            memory_saving_mode=True,
            random_state=0,
            show_progress_bar=False,
        )
        cfg = model.get_inference_config()
        cfg_dict = {}
        for k in dir(cfg):
            if k.startswith("_"):
                continue
            try:
                v = getattr(cfg, k)
            except Exception:
                continue
            if callable(v):
                continue
            cfg_dict[k] = v
        max_features = int(getattr(cfg, "MAX_NUMBER_OF_FEATURES", -1))
        max_samples = int(getattr(cfg, "MAX_NUMBER_OF_SAMPLES", -1))
        if max_features > 0 and max_features < K:
            raise SystemExit(f"GATE STOP: {key} checkpoint reports MAX_NUMBER_OF_FEATURES={max_features} < K={K}")
        if max_samples > 0 and max_samples < 5697:
            raise SystemExit(f"GATE STOP: {key} checkpoint reports MAX_NUMBER_OF_SAMPLES={max_samples} < 5697")
        checkpoint_report[key] = {
            "filename": spec["filename"],
            "path": str(path),
            "sha256": actual,
            "max_features": max_features,
            "max_samples": max_samples,
            "feature_subsampling_method": str(getattr(cfg, "FEATURE_SUBSAMPLING_METHOD", None)),
            "inference_config_repr": repr(cfg),
            "inference_config_public_fields": {k: str(v) for k, v in sorted(cfg_dict.items())},
        }
        del model
        torch.cuda.empty_cache()
        print(f"CHECKPOINT PASS : {key} | {path}")
        print(f"  SHA256       : {actual}")
        print(f"  max features : {max_features}")
        print(f"  max samples  : {max_samples}")

    report = {
        "stage": "4C",
        "version": "1.0",
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "software": software,
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "total_vram_bytes": int(torch.cuda.get_device_properties(0).total_memory),
            "parent_t4_user_reported_peak_vram_gb": 6.5,
            "parent_peak_note": "User-observed Stage 4B3D T4 peak; kept as contextual hardware metadata, not re-derived here.",
        },
        "development_assets": {
            str(manifest.relative_to(root)): sha256_file(manifest),
            str(fused.relative_to(root)): sha256_file(fused),
            str(names.relative_to(root)): sha256_file(names),
        },
        "checkpoints": checkpoint_report,
        "protected_test_loaded": False,
    }
    out = audit / "STAGE4C_TABPFN3_ENV_GATE.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\nSTAGE 4C TABPFN-3 ENVIRONMENT / CHECKPOINT GATE: PASS")
    print(f"Report        : {out}")
    print("Protected test: NOT LOADED / SEALED")
    print("NEXT: create the immutable Stage 4C execution lock before any performance run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
