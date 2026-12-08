#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import platform
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np

from stage5a_common_v1 import BACKBONES, CACHE, AUDITS, LOCKS, RESULTS, sha256_file, sha256_text

RUNTIME_REVISION = "1.1-exact-live-nolora-protocol-control"
LOCK_VERSION = "1.1"

EXPECTED_DEV_MANIFEST_SHA256 = "85836973bf6e3c069ef992b4a2d2aebf0456ba871c57b6a89e4a80b4b54840f2"
EXPECTED_STAGE5A1_LOCK_SHA256 = "9b2bf8b43d9236a910f141e01458853856c6d215d10c1a101960dd320224ff7b"
EXPECTED_COMMON_SHA256 = "5e296d3a3ad2959db8fe1ae4ea4c04490e68a4b3157edf94f726e1eb71865b59"
EXPECTED_MODEL_WEIGHT_SHA256 = {
    "E2_150": "c3f1da8aea53bddd32c246c86168c23b9fd72341fb9db9a94436f855f5053566",
    "E2_650": "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
}
EXPECTED_N = 7_121
EXPECTED_POSITIVES = 341
EXPECTED_TOTAL_RESIDUES = 182_939

# IMPORTANT: this is NOT a new model search.  It is an exact no-LoRA control for
# the already-observed Stage 5A-2 v1.1 training protocol.  The live pretrained
# ESM2 encoder is loaded exactly as in Stage 5A-2, put in train/eval mode in the
# same places, but every backbone parameter is frozen and LoRA is absent.
SCIENTIFIC_SPEC: Dict[str, object] = {
    "stage": "5A-3",
    "purpose": "exact live no-LoRA control for Stage5A2-v1.1 protocol attribution",
    "backbones": ["E2_150", "E2_650"],
    "seed": 101,
    "outer_folds": 5,
    "inner_folds_for_threshold": 3,
    "representation": "live pretrained ESM2 last_hidden_state; no LoRA; backbone parameters frozen",
    "backbone_mode_during_head_training": "train (matches Stage5A2 v1.1, including any encoder dropout behavior)",
    "backbone_mode_during_prediction": "eval (matches Stage5A2 v1.1)",
    "head": {
        "feature_selection": "Sparsemax hidden-channel gate trained only in the current model-training partition",
        "pooling": "masked_mean + gated_attention",
        "dropout": 0.20,
        "hidden_head": 256,
    },
    "loss": "weighted BCE only",
    "micro_batch": 8,
    "grad_accum": 4,
    "effective_batch_size": 32,
    "eval_batch_size": 16,
    "epochs": 8,
    "early_stopping": {
        "metric": "train-only calibration AUPRC",
        "calibration_fraction": 0.15,
        "patience": 2,
    },
    "optimizer": "AdamW on head parameters only",
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "max_grad_norm": 1.0,
    "scheduler": "10% linear warmup then cosine decay with floor 0.05",
    "threshold_protocol": "3-fold inner OOF MCC on the current outer-training partition; outer validation untouched",
    "comparison_primary": "paired against Stage5A1 frozen outer metrics on identical backbone/seed/fold",
    "comparison_secondary": "partial early-terminated Stage5A2 PEFT minus exact no-LoRA control on matched backbone/seed/fold only",
    "diagnostic_only": True,
    "protected_test_loaded": False,
    "closed_choices": [
        "no LoRA/PEFT",
        "no backbone search",
        "no hyperparameter search",
        "no balanced sampler",
        "no focal/Stable-MCC",
        "no augmentation",
        "no protected test",
    ],
}

EXPECTED_ENV = {
    "python": "3.10.19",
    "torch_runtime": "2.7.0+cu128",
    "torch_cuda": "12.8",
    "packages": {
        "transformers": "5.15.1",
        "tokenizers": "0.22.2",
        "peft": "0.20.0",
        "accelerate": "1.14.0",
        "numpy": "1.26.4",
        "scipy": "1.15.2",
        "scikit-learn": "1.7.2",
        "pandas": "2.3.3",
    },
}

STAGE5A2_EARLY_CLOSE_LOCK = LOCKS / "STAGE5A2_EARLY_TERMINATION_SNAPSHOT_v1.1.json"
PRELOCK_SPEC = LOCKS / "STAGE5A3_EXACT_NOLORA_CONTROL_PRELOCK_v1.1.json"
PREFLIGHT_AUDIT = AUDITS / "STAGE5A3_EXACT_NOLORA_CONTROL_PREFLIGHT_v1.1.json"
PILOT_AUDIT = AUDITS / "STAGE5A3_EXACT_NOLORA_CONTROL_PILOT_v1.1.json"
EXECUTION_LOCK = LOCKS / "STAGE5A3_EXACT_NOLORA_CONTROL_EXECUTION_LOCK_v1.1.json"

DIAG_ROOT = RESULTS / "stage5a3_exact_nolora_control_v1_1"
TASK_DIR = DIAG_ROOT / "tasks"
CKPT_DIR = DIAG_ROOT / "checkpoints"
INNER_DIR = DIAG_ROOT / "inner_oof"
SUMMARY_CSV = DIAG_ROOT / "STAGE5A3_EXACT_NOLORA_SUMMARY_v1.1.csv"
OUTER_METRICS_CSV = DIAG_ROOT / "STAGE5A3_EXACT_NOLORA_OUTER_METRICS_v1.1.csv"
OOF_CSV = DIAG_ROOT / "STAGE5A3_EXACT_NOLORA_OOF_v1.1.csv"
REPORT_JSON = DIAG_ROOT / "STAGE5A3_PROTOCOL_ATTRIBUTION_REPORT_v1.1.json"
REPORT_CSV = DIAG_ROOT / "STAGE5A3_VS_STAGE5A1_PAIRED_DELTAS_v1.1.csv"
PEFT_CONTROL_CSV = DIAG_ROOT / "STAGE5A2_PARTIAL_PEFT_VS_EXACT_NOLORA_v1.1.csv"

STAGE5A1_LOCK = LOCKS / "STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json"
STAGE5A1_SUMMARY = RESULTS / "STAGE5A1_FROZEN_SUMMARY.csv"
STAGE5A1_OUTER = RESULTS / "STAGE5A1_FROZEN_OUTER_METRICS.csv"
STAGE5A1_OOF = RESULTS / "STAGE5A1_FROZEN_OOF_PREDICTIONS.csv"
STAGE5A2_EXECUTION_LOCK = LOCKS / "STAGE5A_PEFT_FACTORIAL_EXECUTION_LOCK_v1.1.json"
STAGE5A2_CONFIRMATION_LOCK = LOCKS / "STAGE5A_PEFT_CONFIRMATION_LOCK_v1.1.json"
STAGE5A2_TASK_DIR = RESULTS / "peft_tasks_v1_1"
STAGE5A2_INNER_DIR = RESULTS / "peft_inner_oof_v1_1"


def ensure_runtime_dirs() -> None:
    for p in [AUDITS, LOCKS, DIAG_ROOT, TASK_DIR, CKPT_DIR, INNER_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def canonical_json_sha256(obj: object) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def scientific_spec_sha256() -> str:
    return canonical_json_sha256(SCIENTIFIC_SPEC)


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_torch_save(path: Path, obj) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows, fieldnames=None) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def assert_cublas_workspace() -> None:
    got = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if got != ":4096:8":
        raise RuntimeError(
            "Strict deterministic Stage 5A-3 requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts; "
            f"got {got!r}."
        )


def strict_seed_everything(seed: int) -> None:
    import torch
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)


def capture_rng_state() -> Dict[str, object]:
    import torch
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": [x.cpu() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: Dict[str, object]) -> None:
    import torch
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = required.difference(state)
    if missing:
        raise RuntimeError(f"RNG checkpoint missing fields: {sorted(missing)}")
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available():
        cuda_states = list(state["torch_cuda"])
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA RNG device-count drift: checkpoint={len(cuda_states)} runtime={torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all(cuda_states)


def package_versions(names: Sequence[str]) -> Dict[str, str]:
    import importlib.metadata as md
    out = {}
    for name in names:
        try: out[name] = md.version(name)
        except Exception: out[name] = "<missing>"
    return out


def runtime_fingerprint(strict: bool = True) -> Dict[str, object]:
    import torch
    versions = package_versions(list(EXPECTED_ENV["packages"].keys()))
    fp: Dict[str, object] = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch_runtime": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "packages": versions,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
    }
    if torch.cuda.is_available():
        fp["gpu_name"] = torch.cuda.get_device_name(0)
        fp["gpu_total_memory_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
        fp["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    if strict:
        errors = []
        if fp["python"] != EXPECTED_ENV["python"]: errors.append(f"python={fp['python']} expected={EXPECTED_ENV['python']}")
        if fp["torch_runtime"] != EXPECTED_ENV["torch_runtime"]: errors.append(f"torch={fp['torch_runtime']} expected={EXPECTED_ENV['torch_runtime']}")
        if fp["torch_cuda"] != EXPECTED_ENV["torch_cuda"]: errors.append(f"torch CUDA={fp['torch_cuda']} expected={EXPECTED_ENV['torch_cuda']}")
        for pkg, expected in EXPECTED_ENV["packages"].items():
            if versions.get(pkg) != expected: errors.append(f"{pkg}={versions.get(pkg)} expected={expected}")
        if not fp["cuda_available"]: errors.append("CUDA is not available")
        if errors:
            raise RuntimeError("Stage 5A-3 frozen environment drift: " + "; ".join(errors))
    return fp


def derive_seed(*parts: int) -> int:
    # Identical arithmetic to Stage 5A-2 v1.1.
    x = 2166136261
    for p in parts:
        x ^= int(p) & 0xFFFFFFFF
        x = (x * 16777619) & 0xFFFFFFFF
    return int(x % 2_147_483_647)


def index_sha256(indices: Sequence[int]) -> str:
    arr = np.asarray(indices, dtype=np.int64)
    return sha256_text(arr.tobytes().hex())


def assert_no_protected_test_paths(paths: Iterable[Path]) -> None:
    forbidden = [
        "test_" + "pos.fasta",
        "test_" + "neg.fasta",
        "/" + "protected_test/",
        "\\" + "protected_test\\",
        "protected_test/" + "test_pos",
        "protected_test/" + "test_neg",
    ]
    hits = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        for token in forbidden:
            if token.lower() in text:
                hits.append((str(path), token))
    if hits:
        raise RuntimeError(f"Protected-test path guard failed: {hits}")


def local_weight_sha256(backbone: str) -> Dict[str, str]:
    from huggingface_hub import hf_hub_download
    if backbone not in BACKBONES:
        raise KeyError(backbone)
    p = Path(hf_hub_download(
        BACKBONES[backbone]["repo"],
        BACKBONES[backbone]["official_weight"],
        local_files_only=True,
    ))
    got = sha256_file(p)
    expected = EXPECTED_MODEL_WEIGHT_SHA256[backbone]
    if got != expected:
        raise RuntimeError(f"{backbone} weight SHA drift: {got} != {expected}")
    return {"path": str(p), "sha256": got}


def validate_stage5a1_evidence() -> Dict[str, object]:
    if not STAGE5A1_LOCK.exists(): raise RuntimeError(f"Missing {STAGE5A1_LOCK}")
    if sha256_file(STAGE5A1_LOCK) != EXPECTED_STAGE5A1_LOCK_SHA256:
        raise RuntimeError("Stage 5A-1 execution lock SHA drift")
    for p in [STAGE5A1_SUMMARY, STAGE5A1_OUTER, STAGE5A1_OOF]:
        if not p.exists(): raise RuntimeError(f"Missing Stage 5A-1 evidence: {p}")
    with STAGE5A1_OUTER.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"backbone", "seed", "fold", "mcc", "auprc", "auroc", "sensitivity", "specificity", "threshold"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError(f"Stage 5A-1 outer metrics schema drift; need {sorted(required)}")
    keys = {(r["backbone"], int(r["seed"]), int(r["fold"])) for r in rows}
    expected = {(b, s, f) for b in SCIENTIFIC_SPEC["backbones"] for s in [101, 202, 303] for f in range(1, 6)}
    if keys != expected:
        raise RuntimeError(f"Stage 5A-1 outer metric key-set drift: got={len(keys)} expected={len(expected)}")
    return {
        "stage5a1_lock_sha256": sha256_file(STAGE5A1_LOCK),
        "stage5a1_summary_sha256": sha256_file(STAGE5A1_SUMMARY),
        "stage5a1_outer_sha256": sha256_file(STAGE5A1_OUTER),
        "stage5a1_oof_sha256": sha256_file(STAGE5A1_OOF),
        "stage5a1_outer_rows": len(rows),
    }
