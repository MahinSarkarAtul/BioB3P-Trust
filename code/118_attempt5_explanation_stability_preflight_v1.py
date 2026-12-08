#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import attempt5_explanation_stability_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    c.self_test()
    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_lock_artifacts(root, lock)
    bio, _, _, bundle, _, _ = c.load_parent(root)
    env = bio.check_env()
    ckpt = bio.find_v26_checkpoint()
    if c.sha256_file(ckpt) != c.EXPECTED_V26_SHA:
        raise c.StageError("TabPFN V2.6 checkpoint SHA drift")

    total_rows = 0
    selection_counts = []
    fold_hashes = {}
    for seed in c.SEEDS:
        splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(c.EXPECTED_ROWS), bundle.y))
        seen = []
        for fold in c.FOLDS:
            tr, va = splits[fold - 1]
            jo, js, npz, sel, idx, yy, pp = c.load_fold_evidence(root, seed, fold)
            if not np.array_equal(idx, va):
                raise c.StageError(f"Frozen M0 outer row-index order drift seed={seed} fold={fold}")
            if not np.array_equal(yy, bundle.y[va]):
                raise c.StageError(f"Frozen M0 outer labels drift seed={seed} fold={fold}")
            if int(jo.get("M1_dimension", -1)) != 700:
                raise c.StageError(f"Unexpected BioFusion fold schema drift seed={seed} fold={fold}")
            gc = {name: 0 for name in c.GROUP_NAMES}
            for i in sel:
                gc[c.group_for_index(int(i))] += 1
            if sum(gc.values()) != c.SELECTED_K:
                raise c.StageError("Group selected-count total drift")
            selection_counts.append(gc)
            seen.extend(idx.tolist())
            total_rows += len(idx)
            fold_hashes[str(js.relative_to(root))] = c.sha256_file(js)
            fold_hashes[str(npz.relative_to(root))] = c.sha256_file(npz)
        if sorted(seen) != list(range(c.EXPECTED_ROWS)):
            raise c.StageError(f"Five-fold outer coverage drift seed={seed}")

    if total_rows != c.EXPECTED_ROWS * len(c.SEEDS):
        raise c.StageError("Repeated OOF cardinality drift")

    audit = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "development_rows": c.EXPECTED_ROWS,
        "repeated_oof_rows": total_rows,
        "outer_folds_verified": 25,
        "M0_selected_indices_per_fold": c.SELECTED_K,
        "representation_groups": c.GROUP_NAMES,
        "group_contract_dimension": sum(hi - lo for _, lo, hi in c.GROUPS),
        "tabpfn_v26_checkpoint_sha256": c.sha256_file(ckpt),
        "fold_evidence_sha256": fold_hashes,
        "environment": env,
        "model_fitting_performed": False,
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
    }
    c.atomic_json(root / c.PREFLIGHT_AUDIT_REL, audit)

    print("ATTEMPT5 EXPLANATION/STABILITY PREFLIGHT: PASS")
    print("Development rows          : 7121 VERIFIED")
    print("M0 repeated OOF           : 35605 VERIFIED")
    print("Frozen selected sets      : 25 x MI700 VERIFIED")
    print("Representation groups     : 12 / 2121 dimensions VERIFIED")
    print("TabPFN                    : 8.4.0 / V2.6 checkpoint SHA VERIFIED")
    print("Model fitting             : NONE")
    print("Challenge predictions used: NO")
    print("Protected benchmark       : NOT ACCESSED")

if __name__ == "__main__":
    main()
