#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np

from stage5a_common_v1 import (
    AUDITS,
    BACKBONES,
    CACHE,
    LOCKS,
    RESULTS,
    THRESH_GRID,
    package_versions,
    read_json,
    sha256_file,
    sha256_text,
)

RUNTIME_REVISION = "1.1-factorial-depth-exact-resume"
LOCK_VERSION = "1.1"

# IMPORTANT: this is the final pre-result Stage 5A-2 scientific search space.
# Stage 5B positive-recovery methods are deliberately NOT present here.
SCIENTIFIC_SPEC: Dict[str, object] = {
    "stage": "5A-2",
    "design": "full_factorial_backbone_rank_depth",
    "backbones": ["E2_150", "E2_650"],
    "ranks": [1, 4],
    "depths": [4, 16],
    "target_modules": ["Q", "K", "V"],
    "lora_alpha_rule": "2 * rank",
    "lora_dropout": 0.05,
    "head": {
        "feature_selection": "Sparsemax hidden-channel gate trained only in the current model-training partition",
        "pooling": "masked_mean + gated_attention",
        "dropout": 0.20,
        "hidden_head": 256,
    },
    "loss": "weighted BCE only",
    "screen_seed": 101,
    "confirmation_seeds": [202, 303],
    "outer_folds": 5,
    "inner_folds_for_threshold": 3,
    "threshold_protocol": "3-fold inner OOF MCC on the current outer-training partition; outer validation untouched",
    "threshold_grid_start": float(THRESH_GRID[0]),
    "threshold_grid_stop": float(THRESH_GRID[-1]),
    "threshold_grid_step": float(THRESH_GRID[1] - THRESH_GRID[0]),
    "early_stopping": {
        "metric": "train-only calibration AUPRC",
        "calibration_fraction": 0.15,
        "patience": 2,
    },
    "optimizer": "AdamW",
    "epochs": 8,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "max_grad_norm": 1.0,
    "scheduler": "10% linear warmup then cosine decay with floor 0.05",
    "selection_rule": [
        "mean MCC desc",
        "mean AUPRC desc",
        "mean AUROC desc",
        "MCC SD asc",
        "deterministic configuration key",
    ],
    "screen_outer_evaluations": 40,
    "confirmation_outer_evaluations": 10,
    "closed_choices": [
        "no additional backbone",
        "no LoRA rank outside {1,4}",
        "no adaptation depth outside {last4,last16}",
        "Q/K/V projections only",
        "no QLoRA/DoRA/IA3/AdaLoRA",
        "no ESM-C/ProtT5/Ankh in Stage 5A-2",
        "no augmentation",
        "no balanced sampler",
        "no focal/Stable-MCC loss",
        "no protected test",
    ],
}

# Label-blind pilot may choose only an engineering realization of the same
# effective batch size. The chosen values are bound into the execution lock.
ENGINEERING_POLICY: Dict[str, object] = {
    "effective_batch_size": 32,
    "pilot_micro_batch_candidates": [8, 4, 2, 1],
    "checkpoint_every_updates": 25,
    "eval_batch_multiplier": 2,
    "pilot_optimizer_updates": 2,
    "pilot_sequence_count": 96,
    "worst_case_branch": {"backbone": "E2_650", "rank": 4, "depth": 16},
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

EXPECTED_DEV_MANIFEST_SHA256 = "85836973bf6e3c069ef992b4a2d2aebf0456ba871c57b6a89e4a80b4b54840f2"
EXPECTED_MODEL_WEIGHT_SHA256 = {
    "E2_150": "c3f1da8aea53bddd32c246c86168c23b9fd72341fb9db9a94436f855f5053566",
    "E2_650": "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
}

PRELOCK_SPEC = LOCKS / "STAGE5A2_PRELOCK_SCIENTIFIC_SPEC_v1.1.json"
PREFLIGHT_AUDIT = AUDITS / "STAGE5A2_PEFT_PREFLIGHT_v1.1.json"
PILOT_AUDIT = AUDITS / "STAGE5A2_PEFT_TECHNICAL_PILOT_v1.1.json"
EXECUTION_LOCK = LOCKS / "STAGE5A_PEFT_FACTORIAL_EXECUTION_LOCK_v1.1.json"
CONFIRMATION_LOCK = LOCKS / "STAGE5A_PEFT_CONFIRMATION_LOCK_v1.1.json"

PEFT_TASK_DIR = RESULTS / "peft_tasks_v1_1"
PEFT_CKPT_DIR = RESULTS / "peft_checkpoints_v1_1"
PEFT_INNER_DIR = RESULTS / "peft_inner_oof_v1_1"
PEFT_SUMMARY = RESULTS / "STAGE5A2_PEFT_SUMMARY_v1_1.csv"
PEFT_OUTER_METRICS = RESULTS / "STAGE5A2_PEFT_OUTER_METRICS_v1_1.csv"
PEFT_OOF = RESULTS / "STAGE5A2_PEFT_OOF_PREDICTIONS_v1_1.csv"


def canonical_json_sha256(obj: object) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(text)


def scientific_spec_sha256() -> str:
    return canonical_json_sha256(SCIENTIFIC_SPEC)


def engineering_policy_sha256() -> str:
    return canonical_json_sha256(ENGINEERING_POLICY)


def assert_cublas_workspace() -> None:
    got = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if got != ":4096:8":
        raise RuntimeError(
            "Strict deterministic Stage 5A-2 requires CUBLAS_WORKSPACE_CONFIG=:4096:8 "
            f"before Python starts; got {got!r}. Export it and rerun."
        )


def strict_seed_everything(seed: int) -> None:
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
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
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available():
        cuda_states = list(state["torch_cuda"])
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA RNG device-count drift: checkpoint={len(cuda_states)} runtime={torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all(cuda_states)


def runtime_fingerprint(strict: bool = True) -> Dict[str, object]:
    import torch

    versions = package_versions(list(EXPECTED_ENV["packages"].keys()))
    fp: Dict[str, object] = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch_runtime": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version() or 0),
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
        if fp["python"] != EXPECTED_ENV["python"]:
            errors.append(f"python={fp['python']} expected={EXPECTED_ENV['python']}")
        if fp["torch_runtime"] != EXPECTED_ENV["torch_runtime"]:
            errors.append(f"torch={fp['torch_runtime']} expected={EXPECTED_ENV['torch_runtime']}")
        if fp["torch_cuda"] != EXPECTED_ENV["torch_cuda"]:
            errors.append(f"torch CUDA={fp['torch_cuda']} expected={EXPECTED_ENV['torch_cuda']}")
        for pkg, expected in EXPECTED_ENV["packages"].items():
            if versions.get(pkg) != expected:
                errors.append(f"{pkg}={versions.get(pkg)} expected={expected}")
        if not fp["cuda_available"]:
            errors.append("CUDA is not available")
        if errors:
            raise RuntimeError("Stage 5A-2 frozen environment drift: " + "; ".join(errors))
    return fp


def index_sha256(indices: Sequence[int]) -> str:
    arr = np.asarray(indices, dtype=np.int64)
    return sha256_text(arr.tobytes().hex())


def source_hashes(runner_path: Path, runtime_path: Path, common_path: Path) -> Dict[str, str]:
    return {
        "runner_sha256": sha256_file(runner_path),
        "runtime_sha256": sha256_file(runtime_path),
        "common_sha256": sha256_file(common_path),
    }


def assert_no_protected_test_paths(paths: Iterable[Path]) -> None:
    # These are path/filename tokens, not harmless audit phrases such as
    # "protected_test_loaded=False".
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


def local_weight_sha256(backbone: str, local_files_only: bool = True) -> Dict[str, str]:
    from huggingface_hub import hf_hub_download

    if backbone not in BACKBONES:
        raise KeyError(backbone)
    spec = BACKBONES[backbone]
    p = Path(
        hf_hub_download(
            spec["repo"],
            spec["official_weight"],
            local_files_only=local_files_only,
        )
    )
    got = sha256_file(p)
    expected = EXPECTED_MODEL_WEIGHT_SHA256[backbone]
    if got != expected:
        raise RuntimeError(f"{backbone} weight SHA drift: {got} != {expected}")
    return {"path": str(p), "sha256": got}


def derive_seed(*parts: int) -> int:
    # Deterministic, configuration-independent seed construction.  Branches in
    # the same fold therefore share the same stochastic seed rather than getting
    # a rank/depth-specific lucky draw.
    x = 2166136261
    for p in parts:
        x ^= int(p) & 0xFFFFFFFF
        x = (x * 16777619) & 0xFFFFFFFF
    return int(x % 2_147_483_647)


def config_key(backbone: str, rank: int, depth: int) -> str:
    return f"{backbone}|r{int(rank)}|last{int(depth)}"


def branch_dicts() -> list[Dict[str, object]]:
    return [
        {"backbone": b, "rank": int(r), "depth": int(d), "key": config_key(b, r, d)}
        for b in SCIENTIFIC_SPEC["backbones"]
        for r in SCIENTIFIC_SPEC["ranks"]
        for d in SCIENTIFIC_SPEC["depths"]
    ]


def ensure_runtime_dirs() -> None:
    for p in [PEFT_TASK_DIR, PEFT_CKPT_DIR, PEFT_INNER_DIR, AUDITS, LOCKS]:
        p.mkdir(parents=True, exist_ok=True)
