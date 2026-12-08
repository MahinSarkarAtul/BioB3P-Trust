#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from attempt5_nonlocalpair_common_v1 import *

CODE_RELS = [
    "code/attempt5_nonlocalpair_common_v1.py",
    "code/83_attempt5_build_nonlocalpair_cache_v1.py",
    "code/84_attempt5_lock_nonlocalpair_gate_v1.py",
    "code/85_attempt5_nonlocalpair_preflight_v1.py",
    "code/86_attempt5_nonlocalpair_screen_v1.py",
    "code/87_attempt5_nonlocalpair_confirm_v1.py",
    "code/88_attempt5_nonlocalpair_q1_v1.py",
    "code/89_pack_attempt5_nonlocalpair_evidence_v1.sh",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    # No scientific output may predate this lock.
    result_root = root / RESULT_REL
    if result_root.exists() and any(result_root.rglob("FOLD_FINAL.json")):
        raise GateError(
            "Refusing to create lock because NonLocalPair scientific fold results already exist. "
            "Do not delete results to bypass this guard."
        )

    parent_code = verify_parent_sources(root)
    base = bio.load_data(root, True)
    stage = load_cache(root, base)
    parent = verify_biofusion_parent(root)
    env = bio.check_env()
    ckpt = bio.find_v26_checkpoint()

    code_hashes = {}
    for rel in CODE_RELS:
        code_hashes[rel] = sha256_file(require_file(root / rel, rel))

    # Bind the exact parent anchor evidence used by every matched fold.
    parent_folds = {}
    splits = make_outer_splits(base.y, ALL_SEEDS)
    for seed in ALL_SEEDS:
        for fold in range(1, N_OUTER + 1):
            tr, va = splits[(seed, fold)]
            anchor = load_anchor_fold(root, seed, fold, va, base.y)
            npz_p, js_p = biofusion_fold_paths(root, seed, fold)
            parent_folds[f"{seed}:{fold}"] = {
                "npz_path": str(npz_p.relative_to(root)),
                "npz_sha256": anchor["parent_npz_sha256"],
                "json_path": str(js_p.relative_to(root)),
                "json_sha256": anchor["parent_json_sha256"],
                "outer_train_index_sha256": index_hash(tr),
                "outer_val_index_sha256": index_hash(va),
            }

    lock = {
        "stage": STAGE,
        "version": VERSION,
        "status": "LOCKED_BEFORE_NONLOCALPAIR_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "attempt_identity": (
            "Internal attempt5_* stage inside the FOURTH overall BioB3P-Trust attempt; "
            "not a fifth overall restart."
        ),
        "dataset": {
            "name": "B-PRIMARY development",
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
            "protected_benchmark_allowed": False,
        },
        "scientific_spec": SCIENTIFIC_SPEC,
        "screen_gate": SCREEN_GATE,
        "final_gate": FINAL_GATE,
        "branches": list(BRANCHES),
        "screen_seeds": SCREEN_SEEDS,
        "confirmation_seeds": CONFIRM_SEEDS,
        "all_seeds": ALL_SEEDS,
        "parent_biofusion": parent,
        "parent_fold_sha256": parent_folds,
        "parent_code_sha256": parent_code,
        "base_input_sha256": stage.base.input_hashes,
        "descriptor_cache_sha256": stage.cache_hashes,
        "fusion_matrix_path": str(stage.base.fusion_path),
        "fusion_matrix_sha256": sha256_file(stage.base.fusion_path),
        "fusion_names_source": stage.base.fusion_names_source,
        "environment": {
            "runtime": env,
            "tabpfn_model_version": "V2_6",
            "checkpoint_path": str(ckpt),
            "checkpoint_sha256": sha256_file(ckpt),
            "tabpfn_settings": {
                "n_estimators": 8,
                "auto_scale_n_estimators": False,
                "softmax_temperature": 0.9,
                "balance_probabilities": False,
                "average_before_softmax": False,
                "fit_mode": "low_memory",
                "memory_saving_mode": "auto",
            },
        },
        "code_sha256": code_hashes,
        "forbidden": [
            "protected benchmark prediction or tuning",
            "changing CKSAAP gaps after results",
            "adding CKSAAP k=0 after results",
            "changing ASDC definition after results",
            "changing MI K=700 after results",
            "changing target prior after results",
            "changing TabPFN settings or checkpoint after results",
            "trying extra descriptor families after a failed final gate",
            "rerolling seeds",
            "selecting a favorable row order",
            "manual promotion override",
        ],
        "protected_benchmark_accessed": False,
        "model_training_performed_by_lock": False,
    }
    lock["lock_payload_sha256"] = canonical_hash(lock)

    out = root / LOCK_REL
    if out.exists():
        old = verify_canonical_lock(out)
        if old.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
            # Timestamps make independent re-creation non-identical. Existing authoritative lock wins
            # only if all immutable scientific fields match.
            keys = [
                "stage", "version", "status", "dataset", "scientific_spec",
                "screen_gate", "final_gate", "branches", "screen_seeds",
                "confirmation_seeds", "all_seeds", "parent_biofusion",
                "parent_fold_sha256", "parent_code_sha256", "base_input_sha256",
                "descriptor_cache_sha256", "fusion_matrix_sha256",
                "environment", "code_sha256", "forbidden",
                "protected_benchmark_accessed",
            ]
            for k in keys:
                if old.get(k) != lock.get(k):
                    raise GateError(f"Existing NonLocalPair lock differs in immutable field: {k}")
        print("ATTEMPT5 NONLOCALPAIR SCIENTIFIC LOCK: REUSE VERIFIED")
        print(f"lock={out}")
        print(f"lock_payload_sha256={old['lock_payload_sha256']}")
        return 0

    atomic_json(out, lock)
    print("ATTEMPT5 NONLOCALPAIR FINAL GATE SCIENTIFIC LOCK: CREATED")
    print(f"lock={out}")
    print(f"lock_payload_sha256={lock['lock_payload_sha256']}")
    print("G0 : matched current-environment T4 refit from BioFusion M0")
    print("G1 : Fusion2121 + CKSAAP(k=1,2,3) -> train-only MI700 -> TabPFN V2.6")
    print("G2 : Fusion2121 + CKSAAP(k=1,2,3) + ASDC400 -> train-only MI700 -> TabPFN V2.6")
    print("HIST: immutable historical T4+D1 second reference")
    print("Screen seeds       : 101,202,303")
    print("Confirmation seeds : 404,505 only for predeclared screen winner")
    print("Protected benchmark: NOT ACCESSED")
    print("Scientific training: NONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
