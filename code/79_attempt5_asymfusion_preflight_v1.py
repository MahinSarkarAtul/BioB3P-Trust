#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata as md
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from attempt5_asymfusion_common_v1 import *


def load_lock(root: Path) -> dict:
    p = require_file(root, LOCK_REL, "fusion scientific lock")
    d = verify_canonical_lock(p)
    if d.get("status") != "LOCKED_BEFORE_FUSION_RESULTS":
        raise FusionError("Unexpected fusion lock status")
    if d.get("protected_benchmark_accessed") is not False:
        raise FusionError("Fusion lock provenance guard failed")
    if d.get("runtime_versions_at_lock") != current_core_versions():
        raise FusionError("Core runtime package versions differ from the scientific lock")
    for rel, wanted in d.get("code_sha256", {}).items():
        p2 = root / rel
        if not p2.is_file() or sha256_file(p2) != wanted:
            raise FusionError(f"Locked fusion code drift: {p2}")
    return d


def preflight(root: Path) -> dict:
    lock = load_lock(root)
    manifest = load_manifest(root)
    y = manifest.label.to_numpy(np.int8)
    splits = make_outer_splits(y)

    # Verify immutable input hashes again.
    for rel, wanted in EXPECTED_INPUT_SHA256.items():
        verify_hash(require_file(root, Path(rel), rel), wanted, rel)

    recon_audit = read_json(require_file(root, RECON_AUDIT_REL, "reconstruction audit"))
    if recon_audit.get("status") != "PASS" or recon_audit.get("decision") != "E2_150_INNER_OOF_RECONSTRUCTION_VERIFIED":
        raise FusionError("E2_150 reconstruction is not verified")
    if recon_audit.get("protected_benchmark_accessed") is not False:
        raise FusionError("Reconstruction provenance guard failed")

    recon_table = pd.read_csv(root / RECON_TABLE_REL)
    t4_df = pd.read_csv(root / T4_OOF_REL)
    e2_df = pd.read_csv(root / E2_OUTER_REL)
    d1_df = pd.read_csv(root / D1_PAIRED_REL)

    t4_df = t4_df[t4_df.seed.astype(int).isin(SEEDS)].copy()
    e2_df = e2_df[(e2_df.backbone.astype(str) == "E2_150") & e2_df.seed.astype(int).isin(SEEDS)].copy()

    if len(t4_df) != EXPECTED_ROWS * 3 or t4_df.duplicated(["seed", "row_index"]).any():
        raise FusionError("T4 outer OOF coverage failure")
    if len(e2_df) != EXPECTED_ROWS * 3 or e2_df.duplicated(["seed", "row_index"]).any():
        raise FusionError("E2_150 outer OOF coverage failure")

    rows = []
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            tr, va = splits[(seed, fold)]

            # T4 inner.
            state = t4_state_path(root, seed, fold)
            expected = lock["t4_state_sha256"][f"seed_{seed:04d}_fold_{fold:02d}"]["sha256"]
            verify_hash(state, expected, "T4 inner state")
            with np.load(state, allow_pickle=False) as z:
                t4_inner = np.asarray(z["inner_oof"], dtype=float)
                inner_done = np.asarray(z["inner_done"], dtype=np.int8)
            if t4_inner.shape != (len(tr),) or inner_done.shape != (3,) or not np.all(inner_done == 1):
                raise FusionError(f"T4 inner state shape/status failure seed={seed} fold={fold}")

            # Reconstructed E2 inner.
            e2_npz, e2_json = recon_final_paths(root, seed, fold)
            bound = lock["e2_reconstruction_final_sha256"][f"seed_{seed:04d}_fold_{fold:02d}"]
            verify_hash(e2_npz, bound["npz_sha256"], "E2 inner reconstructed NPZ")
            verify_hash(e2_json, bound["json_sha256"], "E2 inner reconstructed JSON")
            with np.load(e2_npz, allow_pickle=False) as z:
                rid = np.asarray(z["row_index"], dtype=np.int64)
                yy = np.asarray(z["y"], dtype=np.int8)
                e2_inner = np.asarray(z["probability"], dtype=float)
            if not np.array_equal(rid, tr) or not np.array_equal(yy, y[tr]):
                raise FusionError(f"E2 reconstructed row/label alignment failure seed={seed} fold={fold}")

            # Outer T4.
            tg = t4_df[
                (t4_df.seed.astype(int) == seed)
                & (t4_df.outer_fold.astype(int) == fold)
            ]
            if len(tg) != len(va) or set(tg.row_index.astype(int)) != set(map(int, va)):
                raise FusionError(f"T4 outer fold alignment failure seed={seed} fold={fold}")

            # Outer E2.
            eg = e2_df[
                (e2_df.seed.astype(int) == seed)
                & (e2_df.fold.astype(int) == fold)
            ]
            if len(eg) != len(va) or set(eg.row_index.astype(int)) != set(map(int, va)):
                raise FusionError(f"E2 outer fold alignment failure seed={seed} fold={fold}")

            # D1 threshold must rederive exactly.
            d1, _ = target_choose_threshold(y[tr], t4_inner, TARGET_PRIOR)
            dg = d1_df[
                (d1_df.seed.astype(int) == seed)
                & (d1_df.outer_fold.astype(int) == fold)
            ]
            if len(dg) != 1:
                raise FusionError(f"Missing D1 paired row seed={seed} fold={fold}")
            frozen_d1 = float(dg.iloc[0]["D1_threshold"])
            if not math.isclose(d1, frozen_d1, rel_tol=0.0, abs_tol=1e-12):
                raise FusionError(f"D1 threshold drift seed={seed} fold={fold}: {d1} != {frozen_d1}")

            # E2 threshold from exact reconstruction must equal outer Stage5A fold threshold.
            native = stage5a_native_threshold_from_row(recon_table, seed, fold)
            outer_e2_thresholds = np.unique(eg.threshold.to_numpy(float))
            if len(outer_e2_thresholds) != 1 or not math.isclose(float(outer_e2_thresholds[0]), native, rel_tol=0.0, abs_tol=1e-12):
                raise FusionError(f"E2 native threshold mismatch seed={seed} fold={fold}")

            rows.append({
                "seed": seed,
                "outer_fold": fold,
                "outer_train_rows": len(tr),
                "outer_val_rows": len(va),
                "t4_inner_rows": len(t4_inner),
                "e2_inner_rows": len(e2_inner),
                "D1_threshold": frozen_d1,
                "E2_native_threshold": native,
                "status": "PASS",
            })

    return {"lock": lock, "table": pd.DataFrame(rows)}


def self_test() -> int:
    self_test_core()
    print("ATTEMPT5 ASYMMETRIC FUSION SELF-TEST: PASS")
    print("Target-prior metrics              : PASS")
    print("Fixed F1 transform                : PASS")
    print("Bounded one-sided F2 gamma        : PASS")
    print("One-sided monotonicity            : PASS")
    print("Protected benchmark               : NOT ACCESSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    root = args.root.expanduser().resolve()
    out = preflight(root)
    result_root = root / RESULT_REL
    result_root.mkdir(parents=True, exist_ok=True)
    table_path = result_root / "TABLE_ASYMFUSION_PREFLIGHT.csv"
    atomic_csv(table_path, out["table"])

    audit = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "lock_payload_sha256": out["lock"]["lock_payload_sha256"],
        "folds_verified": 15,
        "t4_inner_states_verified": 15,
        "e2_inner_reconstructions_verified": 15,
        "D1_thresholds_exactly_rederived": 15,
        "E2_native_thresholds_exactly_matched": 15,
        "protected_benchmark_accessed": False,
        "new_model_training_performed": False,
        "fusion_results_created": False,
        "preflight_table_sha256": sha256_file(table_path),
    }
    audit_root = root / AUDIT_REL
    audit_root.mkdir(parents=True, exist_ok=True)
    atomic_json(audit_root / "ATTEMPT5_ASYMFUSION_PREFLIGHT_AUDIT.json", audit)

    print("=" * 112)
    print("ATTEMPT5 T4-ANCHORED ASYMMETRIC FUSION PREFLIGHT: PASS")
    print("=" * 112)
    print("Matched folds              : 15/15")
    print("T4 inner OOF               : 15/15 VERIFIED")
    print("E2_150 reconstructed inner : 15/15 VERIFIED")
    print("D1 thresholds              : 15/15 EXACT")
    print("E2 native thresholds       : 15/15 EXACT")
    print("Fusion results             : NONE")
    print("Protected benchmark        : NOT ACCESSED")
    print("NEXT: python code/80_attempt5_asymfusion_matched_v1.py")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FusionError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        raise SystemExit(2)
