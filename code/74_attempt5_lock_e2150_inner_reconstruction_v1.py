#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

STAGE = "attempt5_e2150_inner_oof_reconstruction_v1"
VERSION = "1.0.0"
SELECTED_EXPERT = "E2_150"
SEEDS = [101, 202, 303]
OUTER_FOLDS = 5
INNER_FOLDS = 3

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780

# Verified from the uploaded ultra-compact readiness evidence.
EXPECTED_STAGE5A_SCI_LOCK_SHA256 = "9b2bf8b43d9236a910f141e01458853856c6d215d10c1a101960dd320224ff7b"
EXPECTED_STAGE5A44_SHA256 = "7af469e79bd194d1cd67d01721b5d547fc053d3ea98d1903ccb9bdbea7af70c4"
EXPECTED_STAGE5A_COMMON_SHA256 = "5e296d3a3ad2959db8fe1ae4ea4c04490e68a4b3157edf94f726e1eb71865b59"
EXPECTED_SEQCOMP_PAYLOAD_SHA256 = "c749fef9a17af0d8b1f01d856c40df61f4e65d9c9dbe055613bb6d4022b71a1d"

READINESS_AUDIT = Path(
    "audits/attempt5_asymmetric_fusion_readiness_v1/"
    "ATTEMPT5_ASYMFUSION_READINESS_AUDIT.json"
)
STAGE5A_LOCK = Path(
    "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json"
)
STAGE5A_HARDENING_LOCK = Path(
    "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_RUNNER_HARDENING_LOCK_v1.1.json"
)
STAGE5A_RUNNER = Path("code/44_stage5a_frozen_screen_v1.py")
STAGE5A_COMMON = Path("code/stage5a_common_v1.py")
STAGE5A_MANIFEST = Path("cache/stage5a_sequence_peft_v1/DEV_MANIFEST.csv")
STAGE5A_CACHE_META = Path("cache/stage5a_sequence_peft_v1/cache_e2_150/CACHE_META.json")
STAGE5A_RESIDUES = Path("cache/stage5a_sequence_peft_v1/cache_e2_150/RESIDUES_FLOAT16.npy")
STAGE5A_OFFSETS = Path("cache/stage5a_sequence_peft_v1/cache_e2_150/OFFSETS_INT64.npy")
SEQCOMP_LOCK = Path(
    "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json"
)
SEQCOMP_AUDIT = Path(
    "audits/attempt5_sequence_complementarity_v1/"
    "ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json"
)

CODE_RELS = [
    Path("code/74_attempt5_lock_e2150_inner_reconstruction_v1.py"),
    Path("code/75_attempt5_reconstruct_e2150_inner_oof_v1.py"),
    Path("code/76_pack_attempt5_e2150_inner_reconstruction_evidence_v1.sh"),
]

LOCK_OUT = Path(
    "locks/attempt5_e2150_inner_oof_reconstruction_v1/"
    "ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_LOCK_v1.0.json"
)
RESULT_ROOT = Path("results/attempt5_e2150_inner_oof_reconstruction_v1")


class LockError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def require(root: Path, rel: Path, label: str) -> Path:
    p = root / rel
    if not p.is_file():
        raise LockError(f"Missing {label}: {p}")
    return p


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise LockError(f"Expected JSON object: {path}")
    return obj


def current_versions() -> dict:
    names = ["numpy", "pandas", "scipy", "scikit-learn", "torch"]
    out = {}
    for name in names:
        try:
            out[name] = md.version(name)
        except Exception:
            out[name] = "UNAVAILABLE"
    return out


def verify_parent_readiness(root: Path) -> dict:
    p = require(root, READINESS_AUDIT, "asymmetric-fusion readiness audit")
    d = read_json(p)
    if d.get("status") != "PASS":
        raise LockError("Readiness audit is not PASS")
    if d.get("readiness_status") != "NEEDS_MINIMAL_E2_150_INNER_OOF_RECONSTRUCTION":
        raise LockError(f"Unexpected readiness status: {d.get('readiness_status')}")
    if d.get("t4_inner_state_ready") is not True:
        raise LockError("T4 inner state is not fully ready")
    if d.get("e2_150_inner_oof_ready") is not False:
        raise LockError("E2_150 reconstruction is not the required readiness branch")
    if d.get("selected_sequence_expert") != SELECTED_EXPERT:
        raise LockError("Selected sequence expert drift")
    if d.get("protected_benchmark_accessed") is not False:
        raise LockError("Readiness provenance guard failed")
    parent = d.get("sequence_complementarity_parent", {})
    if parent.get("lock_payload_sha256") != EXPECTED_SEQCOMP_PAYLOAD_SHA256:
        raise LockError("Sequence-complementarity parent lock payload drift")
    return {
        "path": str(READINESS_AUDIT),
        "sha256": sha256_file(p),
        "readiness_status": d["readiness_status"],
    }


def verify_stage5a(root: Path) -> dict:
    sci = require(root, STAGE5A_LOCK, "Stage5A1 scientific lock")
    if sha256_file(sci) != EXPECTED_STAGE5A_SCI_LOCK_SHA256:
        raise LockError("Stage5A1 scientific lock SHA drift")

    runner = require(root, STAGE5A_RUNNER, "historical Stage5A1 frozen runner")
    common = require(root, STAGE5A_COMMON, "historical Stage5A common")
    if sha256_file(runner) != EXPECTED_STAGE5A44_SHA256:
        raise LockError("Historical Stage5A1 runner is not byte-identical to the audited source")
    if sha256_file(common) != EXPECTED_STAGE5A_COMMON_SHA256:
        raise LockError("Historical Stage5A common is not byte-identical to the audited source")

    hard = require(root, STAGE5A_HARDENING_LOCK, "Stage5A1 runner-hardening lock")
    hd = read_json(hard)
    if hd.get("runner_revision") != "1.1-exact-resume-determinism-hardened":
        raise LockError("Unexpected Stage5A1 hardening revision")
    if hd.get("runner_sha256") != EXPECTED_STAGE5A44_SHA256:
        raise LockError("Hardening lock does not bind the audited Stage5A1 runner")
    if hd.get("scientific_lock_sha256") != EXPECTED_STAGE5A_SCI_LOCK_SHA256:
        raise LockError("Hardening lock does not bind the audited Stage5A1 scientific lock")

    lock = read_json(sci)
    if lock.get("stage") != "5A-1":
        raise LockError("Unexpected Stage5A1 lock stage")
    if lock.get("rows") != EXPECTED_ROWS or lock.get("positive") != EXPECTED_POS or lock.get("negative") != EXPECTED_NEG:
        raise LockError("Stage5A1 dataset counts changed")
    if lock.get("seeds") != SEEDS or lock.get("outer_folds") != OUTER_FOLDS or lock.get("inner_folds") != INNER_FOLDS:
        raise LockError("Stage5A1 split design drift")
    if lock.get("protected_test_loaded") is not False:
        raise LockError("Stage5A1 lock says protected test was loaded")

    # This reconstruction must use the exact frozen head settings.
    expected_head = {
        "epochs": 35,
        "batch_size": 64,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "dropout": 0.20,
        "hidden_head": 256,
        "checkpoint_every_batches": 20,
    }
    head = lock.get("head", {})
    for key, value in expected_head.items():
        if head.get(key) != value:
            raise LockError(f"Stage5A1 head setting drift: {key}: {head.get(key)} != {value}")
    if head.get("threshold") != "inner-OOF MCC, grid 0.05..0.95 step 0.005":
        raise LockError("Stage5A1 threshold protocol drift")

    e150 = lock.get("cache_meta", {}).get("E2_150")
    if not isinstance(e150, dict):
        raise LockError("Stage5A1 lock lacks E2_150 cache metadata")

    manifest = require(root, STAGE5A_MANIFEST, "Stage5A1 manifest")
    cache_meta = require(root, STAGE5A_CACHE_META, "E2_150 cache metadata")
    residues = require(root, STAGE5A_RESIDUES, "E2_150 residue cache")
    offsets = require(root, STAGE5A_OFFSETS, "E2_150 offsets cache")

    if sha256_file(manifest) != lock.get("dev_manifest_sha256"):
        raise LockError("Stage5A1 manifest hash drift")
    if sha256_file(residues) != e150.get("residues_sha256"):
        raise LockError("E2_150 residue-cache hash drift")
    if sha256_file(offsets) != e150.get("offsets_sha256"):
        raise LockError("E2_150 offsets hash drift")

    return {
        "scientific_lock_path": str(STAGE5A_LOCK),
        "scientific_lock_sha256": sha256_file(sci),
        "hardening_lock_path": str(STAGE5A_HARDENING_LOCK),
        "hardening_lock_sha256": sha256_file(hard),
        "runner_path": str(STAGE5A_RUNNER),
        "runner_sha256": sha256_file(runner),
        "common_path": str(STAGE5A_COMMON),
        "common_sha256": sha256_file(common),
        "manifest_sha256": sha256_file(manifest),
        "cache_meta_sha256": sha256_file(cache_meta),
        "residues_sha256": sha256_file(residues),
        "offsets_sha256": sha256_file(offsets),
    }


def verify_seqcomp(root: Path) -> dict:
    lp = require(root, SEQCOMP_LOCK, "sequence complementarity lock")
    ap = require(root, SEQCOMP_AUDIT, "sequence complementarity audit")
    l = read_json(lp)
    a = read_json(ap)
    if l.get("lock_payload_sha256") != EXPECTED_SEQCOMP_PAYLOAD_SHA256:
        raise LockError("Sequence complementarity lock payload drift")
    if a.get("status") != "PASS" or a.get("highest_complementarity_candidate") != SELECTED_EXPERT:
        raise LockError("Sequence complementarity no longer supports E2_150")
    if a.get("protected_benchmark_accessed") is not False:
        raise LockError("Sequence complementarity provenance guard failed")
    return {
        "lock_path": str(SEQCOMP_LOCK),
        "lock_file_sha256": sha256_file(lp),
        "lock_payload_sha256": l["lock_payload_sha256"],
        "audit_path": str(SEQCOMP_AUDIT),
        "audit_sha256": sha256_file(ap),
    }


def frozen_task_hashes(root: Path) -> dict:
    out = {}
    for seed in SEEDS:
        for fold in range(1, OUTER_FOLDS + 1):
            base = root / "results/stage5a_sequence_peft_v1/frozen_tasks" / f"seed{seed}_fold{fold}_E2_150"
            jp = base.with_suffix(".json")
            npz = base.with_suffix(".npz")
            if not jp.is_file() or not npz.is_file():
                raise LockError(f"Missing frozen Stage5A1 E2_150 result seed={seed} fold={fold}")
            d = read_json(jp)
            if d.get("stage") != "5A-1" or d.get("backbone") != "E2_150":
                raise LockError(f"Unexpected frozen task metadata: {jp}")
            if d.get("protected_test_loaded") is not False:
                raise LockError("Frozen task provenance guard failed")
            out[f"seed{seed}_fold{fold}"] = {
                "json_path": str(jp.relative_to(root)),
                "json_sha256": sha256_file(jp),
                "npz_path": str(npz.relative_to(root)),
                "npz_sha256": sha256_file(npz),
                "threshold": float(d["threshold"]),
                "inner_oof_mcc": float(d["inner_oof_mcc"]),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    if not root.is_dir():
        raise SystemExit(f"Project root missing: {root}")

    # No reconstruction result may predate this lock.
    result_root = root / RESULT_ROOT
    if result_root.exists():
        finals = list(result_root.rglob("E2_150_INNER_OOF_FINAL.json"))
        if finals:
            raise LockError(
                "Reconstruction results already exist before lock creation. "
                "Do not retroactively lock completed output."
            )

    code_hashes = {}
    for rel in CODE_RELS:
        p = require(root, rel, f"reconstruction code {rel.name}")
        code_hashes[str(rel)] = sha256_file(p)

    parent = verify_parent_readiness(root)
    stage5a = verify_stage5a(root)
    seqcomp = verify_seqcomp(root)
    frozen = frozen_task_hashes(root)

    payload = {
        "stage": STAGE,
        "version": VERSION,
        "status": "LOCKED_BEFORE_RECONSTRUCTION_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "purpose": (
            "Deterministically reconstruct the missing Stage5A1 E2_150 inner-OOF "
            "development probabilities required for a later leakage-safe T4-anchored "
            "fusion. This is reconstruction compute, not new model selection."
        ),
        "selected_expert": SELECTED_EXPERT,
        "dataset": {
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "seeds": SEEDS,
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
        },
        "reconstruction_contract": {
            "outer_split": "StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)",
            "inner_split": "StratifiedKFold(n_splits=3, shuffle=True, random_state=seed*100+outer_fold)",
            "inner_training_seed": "seed + outer_fold*1000 + inner_fold*17",
            "head": {
                "epochs": 35,
                "batch_size": 64,
                "lr": 3e-4,
                "weight_decay": 1e-4,
                "dropout": 0.20,
                "hidden_head": 256,
                "checkpoint_every_batches": 20,
                "loss": "BCEWithLogitsLoss(pos_weight=Nneg/Npos in current inner-training partition)",
                "pooling": "Sparsemax channel gate + masked mean + gated attention",
            },
            "threshold_verification": (
                "Reconstructed inner-OOF threshold and inner-OOF MCC must exactly "
                "reproduce the immutable Stage5A1 frozen-task metadata for every seed/fold."
            ),
            "output_indexing": (
                "Every reconstructed probability is saved with explicit global row_index, "
                "label, and inner_fold_id; final arrays are ordered exactly by the outer-training indices."
            ),
            "reconstruction_training_performed": True,
            "new_scientific_model_search": False,
            "new_hyperparameter_selection": False,
            "new_threshold_policy": False,
            "protected_benchmark_access": False,
        },
        "parent_readiness": parent,
        "parent_sequence_complementarity": seqcomp,
        "stage5a_provenance": stage5a,
        "frozen_stage5a1_e2_150_tasks": frozen,
        "runtime_versions_at_lock": current_versions(),
        "code_sha256": code_hashes,
        "forbidden": [
            "protected 85+85 access",
            "changing Stage5A1 head settings",
            "using PEFT/Stage5A2/Stage5A3 checkpoints as substitutes",
            "using outer-OOF rows to fit a fusion",
            "changing E2_150 to another expert",
            "post-hoc threshold or loss changes",
        ],
    }
    payload["lock_payload_sha256"] = canonical_hash(payload)

    out = root / LOCK_OUT
    if out.exists():
        old = read_json(out)
        stored = old.get("lock_payload_sha256")
        body = dict(old)
        body.pop("lock_payload_sha256", None)
        if stored != canonical_hash(body):
            raise LockError("Existing reconstruction lock self-integrity failed")
        # Existing lock is authoritative; verify current code and bound Stage5A bytes.
        for rel, wanted in old.get("code_sha256", {}).items():
            p = root / rel
            if not p.is_file() or sha256_file(p) != wanted:
                raise LockError(f"Existing lock code drift: {p}")
        print("ATTEMPT5 E2_150 INNER-OOF RECONSTRUCTION LOCK: REUSE VERIFIED")
        print("Lock:", out)
        print("Payload SHA256:", stored)
        return 0

    atomic_json(out, payload)
    print("ATTEMPT5 E2_150 INNER-OOF RECONSTRUCTION LOCK: CREATED")
    print("Lock:", out)
    print("Payload SHA256:", payload["lock_payload_sha256"])
    print("Selected expert        : E2_150")
    print("Reconstruction fits    : 15 outer folds × 3 inner folds = 45")
    print("New scientific search  : NONE")
    print("Protected benchmark    : NOT ACCESSED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LockError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        raise SystemExit(2)
