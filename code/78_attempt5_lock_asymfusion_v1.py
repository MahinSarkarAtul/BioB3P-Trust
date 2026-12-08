#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from attempt5_asymfusion_common_v1 import *


CODE_RELS = [
    Path("code/attempt5_asymfusion_common_v1.py"),
    Path("code/78_attempt5_lock_asymfusion_v1.py"),
    Path("code/79_attempt5_asymfusion_preflight_v1.py"),
    Path("code/80_attempt5_asymfusion_matched_v1.py"),
    Path("code/81_attempt5_asymfusion_q1_v1.py"),
    Path("code/82_pack_attempt5_asymfusion_evidence_v1.sh"),
]



def verify_parent_chain(root: Path) -> dict:
    # Fixed small authoritative files from the previous locked stages.
    input_hashes = {}
    for rel, wanted in EXPECTED_INPUT_SHA256.items():
        p = require_file(root, Path(rel), rel)
        input_hashes[rel] = verify_hash(p, wanted, rel)

    seq_lock = verify_canonical_lock(root / SEQCOMP_LOCK_REL, EXPECTED_SEQCOMP_PAYLOAD_SHA256)
    seq_audit = read_json(require_file(root, SEQCOMP_AUDIT_REL, "sequence complementarity audit"))
    if seq_audit.get("status") != "PASS":
        raise FusionError("Sequence complementarity audit is not PASS")
    if seq_audit.get("decision") != "COMPLEMENTARITY_AUDIT_COMPLETE_NO_FUSION_PROMOTION":
        raise FusionError("Unexpected sequence complementarity decision")
    if seq_audit.get("highest_complementarity_candidate") != "E2_150":
        raise FusionError("E2_150 is no longer the predeclared complementarity candidate")
    if seq_audit.get("protected_benchmark_accessed") is not False:
        raise FusionError("Sequence complementarity provenance guard failed")

    recon_lock = verify_canonical_lock(root / RECON_LOCK_REL, EXPECTED_RECON_PAYLOAD_SHA256)
    recon_audit_p = require_file(root, RECON_AUDIT_REL, "E2_150 reconstruction audit")
    recon_audit = read_json(recon_audit_p)
    if recon_audit.get("status") != "PASS":
        raise FusionError("E2_150 reconstruction is not PASS")
    if recon_audit.get("decision") != "E2_150_INNER_OOF_RECONSTRUCTION_VERIFIED":
        raise FusionError("Unexpected E2_150 reconstruction decision")
    if recon_audit.get("outer_folds_reconstructed") != 15 or recon_audit.get("inner_fits_total") != 45:
        raise FusionError("E2_150 reconstruction coverage drift")
    if recon_audit.get("all_thresholds_exactly_reproduced") is not True:
        raise FusionError("E2_150 historical thresholds were not all exactly reproduced")
    if recon_audit.get("all_inner_oof_mcc_exactly_reproduced") is not True:
        raise FusionError("E2_150 historical inner MCC was not all exactly reproduced")
    if recon_audit.get("protected_benchmark_accessed") is not False:
        raise FusionError("E2_150 reconstruction provenance guard failed")

    recon_table_p = require_file(root, RECON_TABLE_REL, "E2_150 reconstruction verification table")
    recon_all_p = require_file(root, RECON_ALL_REL, "E2_150 reconstructed inner OOF aggregate")
    if sha256_file(recon_table_p) != recon_audit.get("table_sha256"):
        raise FusionError("E2_150 reconstruction verification table hash drift")
    if sha256_file(recon_all_p) != recon_audit.get("all_inner_oof_csv_sha256"):
        raise FusionError("E2_150 reconstructed inner-OOF aggregate hash drift")

    d1 = read_json(require_file(root, D1_AUDIT_REL, "D1 target-prior audit"))
    if d1.get("status") != "PASS" or d1.get("decision") != "PROMOTE_D1_TARGET_PRIOR_POLICY":
        raise FusionError("D1 target-prior policy is not cleanly promoted")
    if d1.get("model_training_performed") is not False or d1.get("protected_test_loaded") is not False:
        raise FusionError("D1 provenance guard failed")

    return {
        "input_sha256": input_hashes,
        "sequence_complementarity_lock_payload_sha256": seq_lock["lock_payload_sha256"],
        "sequence_complementarity_audit_sha256": sha256_file(root / SEQCOMP_AUDIT_REL),
        "reconstruction_lock_payload_sha256": recon_lock["lock_payload_sha256"],
        "reconstruction_audit_sha256": sha256_file(recon_audit_p),
        "reconstruction_table_sha256": sha256_file(recon_table_p),
        "reconstruction_all_inner_oof_sha256": sha256_file(recon_all_p),
    }


def verify_t4_states(root: Path) -> dict:
    lock = verify_canonical_lock(root / BIOVIEW_LOCK_REL, EXPECTED_BIOVIEW_PAYLOAD_SHA256)
    expected = lock.get("t4_state_sha256")
    if not isinstance(expected, dict) or len(expected) != 25:
        raise FusionError("BioView lock does not bind 25 T4 states")
    out = {}
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            key = f"seed_{seed:04d}_fold_{fold:02d}"
            p = t4_state_path(root, seed, fold)
            if not p.is_file():
                raise FusionError(f"Missing T4 inner state {p}")
            actual = sha256_file(p)
            if expected.get(key) != actual:
                raise FusionError(f"T4 state hash drift {key}")
            with np.load(p, allow_pickle=False) as z:
                if "inner_oof" not in z.files or "inner_done" not in z.files:
                    raise FusionError(f"T4 state schema mismatch {p}")
                inner = np.asarray(z["inner_oof"], dtype=float)
                done = np.asarray(z["inner_done"], dtype=np.int8)
            if done.shape != (3,) or not np.all(done == 1) or not np.isfinite(inner).all():
                raise FusionError(f"T4 state incomplete {key}")
            out[key] = {"path": str(p.relative_to(root)), "sha256": actual}
    return out


def verify_recon_finals(root: Path) -> dict:
    table = pd.read_csv(root / RECON_TABLE_REL)
    out = {}
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            g = table[(table.seed.astype(int) == seed) & (table.fold.astype(int) == fold)]
            if len(g) != 1:
                raise FusionError(f"Missing reconstruction row seed={seed} fold={fold}")
            npz, js = recon_final_paths(root, seed, fold)
            if not npz.is_file() or not js.is_file():
                raise FusionError(f"Missing reconstructed E2_150 final seed={seed} fold={fold}")
            actual = sha256_file(npz)
            wanted = str(g.iloc[0]["final_npz_sha256"])
            if actual != wanted:
                raise FusionError(f"Reconstructed E2_150 NPZ hash drift seed={seed} fold={fold}")
            meta = read_json(js)
            if meta.get("status") != "PASS" or meta.get("threshold_exact_match") is not True or meta.get("inner_mcc_exact_match") is not True:
                raise FusionError(f"Reconstruction final metadata invalid seed={seed} fold={fold}")
            out[f"seed_{seed:04d}_fold_{fold:02d}"] = {
                "npz_path": str(npz.relative_to(root)),
                "npz_sha256": actual,
                "json_path": str(js.relative_to(root)),
                "json_sha256": sha256_file(js),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    # A scientific lock must predate result production.
    result_root = root / RESULT_REL
    if result_root.exists() and list(result_root.glob("folds/**/FOLD_FINAL.json")):
        raise FusionError("Fusion fold results already exist before lock creation")

    code_hashes = {}
    for rel in CODE_RELS:
        p = require_file(root, rel, f"fusion code {rel.name}")
        code_hashes[str(rel)] = sha256_file(p)

    manifest = load_manifest(root)
    y = manifest.label.to_numpy(np.int8)
    splits = make_outer_splits(y)
    parent = verify_parent_chain(root)
    t4_states = verify_t4_states(root)
    recon_finals = verify_recon_finals(root)

    # Verify T4 / E2 outer schemas before locking.
    t4 = pd.read_csv(root / T4_OOF_REL)
    required_t4 = {"seed", "outer_fold", "row_index", "row_id", "label", "probability", "branch"}
    if required_t4 - set(t4.columns):
        raise FusionError(f"T4 OOF schema drift: {sorted(required_t4 - set(t4.columns))}")
    t4 = t4[t4.seed.astype(int).isin(SEEDS)]
    if len(t4) != EXPECTED_ROWS * len(SEEDS) or t4.duplicated(["seed", "row_index"]).any():
        raise FusionError("T4 OOF matched universe drift")

    e2 = pd.read_csv(root / E2_OUTER_REL)
    required_e2 = {"backbone", "seed", "fold", "row_index", "label", "prob", "threshold"}
    if required_e2 - set(e2.columns):
        raise FusionError(f"E2 outer OOF schema drift: {sorted(required_e2 - set(e2.columns))}")
    e2 = e2[(e2.backbone.astype(str) == "E2_150") & e2.seed.astype(int).isin(SEEDS)]
    if len(e2) != EXPECTED_ROWS * len(SEEDS) or e2.duplicated(["seed", "row_index"]).any():
        raise FusionError("E2_150 outer OOF matched universe drift")

    # No result values are computed here.
    payload = {
        "stage": STAGE,
        "version": VERSION,
        "status": "LOCKED_BEFORE_FUSION_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "purpose": (
            "Three-seed matched outer-fold test of a predeclared T4-anchored "
            "one-sided E2_150 negative-confirmation fusion."
        ),
        "dataset": {
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "seeds": SEEDS,
            "outer_folds": N_OUTER,
            "inner_folds": N_INNER,
            "target_positive_prior": TARGET_PRIOR,
        },
        "branches": {
            "F0_T4_D1": {
                "role": "official frozen reference",
                "probability": "historical T4 outer probability",
                "threshold": "exact already-promoted D1 fold threshold",
            },
            "F1_EQUAL_MARGIN": F1_SPEC,
            "F2_ASYM_NEGCONF": F2_SPEC,
        },
        "fusion_math": {
            "probability_clip_epsilon": EPS,
            "t4_margin": "logit(p_T4)-logit(t_D1)",
            "e2_margin": "logit(p_E2)-logit(t_E2_native)",
            "scaling": "divide each margin by training-side RMS; no centering, so zero remains each expert's own decision boundary",
            "F1_score": "0.5*x_T4 + 0.5*x_E2",
            "F2_negative_confirmation": "max(0,-x_E2)",
            "F2_score": "x_T4 - gamma*max(0,-x_E2)",
            "F2_gamma": "fit on paired inner OOF only; bounded [0,1]; class-balanced binary log loss; ties prefer smaller gamma",
            "fusion_threshold": "exact score-boundary target-prior MCC search on the same outer-training paired inner OOF after fusion fitting",
            "outer_evaluation": "apply frozen fold-specific fusion parameters and threshold once to untouched outer validation rows",
        },
        "promotion_gate": PROMOTION_GATE,
        "bootstrap": BOOTSTRAP_SPEC,
        "scientific_constraints": [
            "F1 is descriptive and cannot be promoted from this stage",
            "F2 is the only promotable candidate",
            "no fusion-weight grid",
            "no alternative gamma bounds",
            "no alternative sequence expert",
            "no post-result loss/transform changes",
            "no protected 85+85 access",
            "no calibration or conformal tuning in this stage",
            "no five-seed extension unless F2 passes this locked 15-fold gate",
        ],
        "parent": parent,
        "t4_state_sha256": t4_states,
        "e2_reconstruction_final_sha256": recon_finals,
        "code_sha256": code_hashes,
        "runtime_versions_at_lock": current_core_versions(),
        "protected_benchmark_accessed": False,
    }
    payload["lock_payload_sha256"] = canonical_hash(payload)

    out = root / LOCK_REL
    if out.exists():
        old = verify_canonical_lock(out)
        # Existing lock is authoritative and cannot be regenerated with a changed timestamp.
        for rel, wanted in old.get("code_sha256", {}).items():
            p = root / rel
            if not p.is_file() or sha256_file(p) != wanted:
                raise FusionError(f"Existing fusion lock code drift: {p}")
        print("ATTEMPT5 T4-ANCHORED ASYMMETRIC FUSION LOCK: REUSE VERIFIED")
        print("Lock:", out)
        print("Payload SHA256:", old["lock_payload_sha256"])
        return 0

    atomic_json(out, payload)
    print("=" * 112)
    print("ATTEMPT5 T4-ANCHORED ASYMMETRIC FUSION SCIENTIFIC LOCK: CREATED")
    print("=" * 112)
    print("F0 : frozen T4 + D1 reference")
    print("F1 : fixed equal-margin baseline (NON-PROMOTABLE)")
    print("F2 : T4-anchored one-sided negative-confirmation candidate")
    print("Gamma bounds       : [0, 1], fitted on inner OOF only")
    print("Target prior       : 0.50")
    print("Outer evaluations  : 3 seeds × 5 folds = 15")
    print("Protected benchmark: NOT ACCESSED")
    print("Lock:", out)
    print("Payload SHA256:", payload["lock_payload_sha256"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FusionError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        raise SystemExit(2)
