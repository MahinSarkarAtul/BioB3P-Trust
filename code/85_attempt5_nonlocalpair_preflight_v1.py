#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from attempt5_nonlocalpair_common_v1 import *


def self_test() -> int:
    descriptor_self_test()

    # Threshold rule is inherited byte-for-byte from the promoted BioFusion common.
    y = np.array([0] * 90 + [1] * 10, dtype=np.int8)
    p = np.clip(
        0.15 + 0.65 * y + np.random.default_rng(7).normal(0, 0.14, len(y)),
        0,
        1,
    )
    t, meta = bio.target_threshold(y, p, TARGET_PRIOR)
    allowed = set(map(float, np.unique(p)))
    allowed.add(float(np.nextafter(float(np.max(p)), math.inf)))
    assert float(t) in allowed
    assert meta["boundary_rule"].startswith("exact observed score boundaries")

    # Synthetic gate check.
    fold = pd.DataFrame({
        "G1_CKSAAP123_target_mcc": np.full(15, 0.72),
        "G0_MATCHED_T4_target_mcc": np.full(15, 0.70),
        "G1_CKSAAP123_auroc": np.full(15, 0.94),
        "G0_MATCHED_T4_auroc": np.full(15, 0.939),
        "G1_CKSAAP123_target_auprc": np.full(15, 0.945),
        "G0_MATCHED_T4_target_auprc": np.full(15, 0.944),
        "G1_CKSAAP123_sensitivity": np.full(15, 0.82),
        "G0_MATCHED_T4_sensitivity": np.full(15, 0.81),
    })
    seed = pd.DataFrame({
        "G1_CKSAAP123_target_mcc": np.full(3, 0.72),
        "G0_MATCHED_T4_target_mcc": np.full(3, 0.70),
    })
    g = gate_from_fold_table(fold, seed, "G1_CKSAAP123", "G0_MATCHED_T4", True)
    assert g["pass"] is True

    print("ATTEMPT5 NONLOCALPAIR PREFLIGHT SELF-TEST: PASS")
    print("Descriptor definitions       : PASS")
    print("Exact D1 threshold boundary  : PASS")
    print("Promotion-gate logic         : PASS")
    print("Protected benchmark          : NOT ACCESSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    root = args.root.expanduser().resolve()
    lock = load_stage_lock(root)

    parent_code = verify_parent_sources(root)
    if parent_code != lock["parent_code_sha256"]:
        raise GateError("Parent source-code binding drift")

    base = bio.load_data(root, True)
    stage = load_cache(root, base)
    if stage.cache_hashes != lock["descriptor_cache_sha256"]:
        raise GateError("Descriptor-cache hash binding drift")
    if stage.base.input_hashes != lock["base_input_sha256"]:
        raise GateError("Base input hash binding drift")
    if sha256_file(stage.base.fusion_path) != lock["fusion_matrix_sha256"]:
        raise GateError("Fusion2121 matrix hash drift")

    parent = verify_biofusion_parent(root)
    if parent != lock["parent_biofusion"]:
        raise GateError("BioFusion parent lock/audit binding drift")

    env = bio.check_env()
    if env != lock["environment"]["runtime"]:
        raise GateError("Runtime environment differs from scientific lock")
    ckpt = Path(lock["environment"]["checkpoint_path"]).expanduser().resolve()
    if not ckpt.is_file() or sha256_file(ckpt) != lock["environment"]["checkpoint_sha256"]:
        raise GateError("Locked TabPFN V2.6 checkpoint changed")

    splits = make_outer_splits(base.y, ALL_SEEDS)
    verified = 0
    for seed in ALL_SEEDS:
        for fold in range(1, N_OUTER + 1):
            tr, va = splits[(seed, fold)]
            b = lock["parent_fold_sha256"][f"{seed}:{fold}"]
            npz_p = root / b["npz_path"]
            js_p = root / b["json_path"]
            if sha256_file(require_file(npz_p)) != b["npz_sha256"]:
                raise GateError(f"Parent fold NPZ drift seed={seed} fold={fold}")
            if sha256_file(require_file(js_p)) != b["json_sha256"]:
                raise GateError(f"Parent fold JSON drift seed={seed} fold={fold}")
            if index_hash(tr) != b["outer_train_index_sha256"] or index_hash(va) != b["outer_val_index_sha256"]:
                raise GateError(f"Outer split drift seed={seed} fold={fold}")
            load_anchor_fold(root, seed, fold, va, base.y)
            verified += 1

    existing = len(list((root / RESULT_REL).rglob("FOLD_FINAL.json"))) if (root / RESULT_REL).exists() else 0

    print("=" * 100)
    print("ATTEMPT5 NONLOCALPAIR FINAL PERFORMANCE GATE PREFLIGHT: PASS")
    print("=" * 100)
    print(f"Rows                       : {EXPECTED_ROWS}")
    print(f"Parent G0/HIST folds       : {verified}/25 VERIFIED")
    print(f"CKSAAP cache               : {stage.cksaap.shape} VERIFIED")
    print(f"ASDC cache                 : {stage.asdc.shape} VERIFIED")
    print("G0 capacity                : 700")
    print("G1 capacity                : 700")
    print("G2 capacity                : 700")
    print(f"Existing stage fold results: {existing} (resume-safe if lock-bound)")
    print("Screen                     : seeds 101,202,303")
    print("Confirmation               : seeds 404,505; winner only")
    print("Protected benchmark        : NOT ACCESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
