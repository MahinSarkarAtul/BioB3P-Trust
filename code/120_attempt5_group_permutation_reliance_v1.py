#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, json, os, sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import attempt5_explanation_stability_common_v1 as c


def parse_int_list(s: str, allowed):
    if str(s).lower() == "all":
        return list(allowed)
    vals = [int(x.strip()) for x in str(s).split(",") if x.strip()]
    if not vals or any(x not in allowed for x in vals):
        raise argparse.ArgumentTypeError(f"Expected subset of {allowed} or 'all'")
    return vals


def fold_dir(root: Path, seed: int, fold: int) -> Path:
    return root / c.PERM_DIR / f"seed_{seed:04d}" / f"fold_{fold:02d}"


def state_path(root: Path, seed: int, fold: int) -> Path:
    return fold_dir(root, seed, fold) / "PERMUTATION_STATE.npz"


def final_paths(root: Path, seed: int, fold: int):
    d = fold_dir(root, seed, fold)
    return d / "FOLD_RELIANCE_FINAL.json", d / "FOLD_RELIANCE_FINAL.npz"


def load_or_init_state(path: Path, fingerprint: str, n: int):
    shape = (len(c.GROUP_NAMES), c.PERMUTATION_REPEATS, n)
    if not path.exists():
        return {
            "baseline": np.full(n, np.nan, float),
            "stored": np.full(n, np.nan, float),
            "permuted": np.full(shape, np.nan, np.float64),
            "done": np.zeros((len(c.GROUP_NAMES), c.PERMUTATION_REPEATS), np.uint8),
        }
    with np.load(path, allow_pickle=False) as z:
        fp = str(np.asarray(z["fingerprint"]).item())
        if fp != fingerprint:
            raise c.StageError(f"Checkpoint fingerprint drift: {path}")
        baseline = np.asarray(z["baseline_probability"], float)
        stored = np.asarray(z["stored_m0_probability"], float)
        perm = np.asarray(z["permuted_probability"], np.float64)
        done = np.asarray(z["done"], np.uint8)
    if baseline.shape != (n,) or stored.shape != (n,) or perm.shape != shape or done.shape != shape[:2]:
        raise c.StageError(f"Checkpoint shape drift: {path}")
    return {"baseline": baseline, "stored": stored, "permuted": perm, "done": done}


def save_state(path: Path, fingerprint: str, row_index, label, selected, state):
    c.replace_npz(
        path,
        fingerprint=np.asarray(fingerprint),
        row_index=np.asarray(row_index, np.int64),
        label=np.asarray(label, np.int8),
        selected_indices=np.asarray(selected, np.int64),
        baseline_probability=np.asarray(state["baseline"], np.float64),
        stored_m0_probability=np.asarray(state["stored"], np.float64),
        permuted_probability=np.asarray(state["permuted"], np.float64),
        done=np.asarray(state["done"], np.uint8),
    )


def verify_existing_final(root: Path, seed: int, fold: int, fingerprint: str):
    js, npz = final_paths(root, seed, fold)
    if not js.exists() and not npz.exists():
        return None
    if not js.is_file() or not npz.is_file():
        raise c.StageError(f"Partial final evidence exists seed={seed} fold={fold}")
    jo = c.read_json(js)
    if jo.get("status") != "PASS" or jo.get("fingerprint") != fingerprint:
        raise c.StageError(f"Final evidence fingerprint/status drift seed={seed} fold={fold}")
    if jo.get("final_npz_sha256") != c.sha256_file(npz):
        raise c.StageError(f"Final NPZ hash drift seed={seed} fold={fold}")
    return jo


def run_fold(root: Path, lock: dict, bio, bundle, ckpt: Path, seed: int, fold: int):
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(c.EXPECTED_ROWS), bundle.y))
    tr, va = splits[fold - 1]
    jo_parent, parent_js, parent_npz, stored_sel, idx, yy, stored_p = c.load_fold_evidence(root, seed, fold)
    if not np.array_equal(idx, va) or not np.array_equal(yy, bundle.y[va]):
        raise c.StageError(f"Outer split alignment drift seed={seed} fold={fold}")

    mi_seed = bio.stable_seed(seed, fold, 7701)
    model_seed = bio.stable_seed(seed, fold, 9901)
    mix_seed = bio.stable_seed(seed, fold, 9902)
    view = bio.fusion_view(bundle.X_fusion[tr], bundle.y[tr], bundle.X_fusion[va], bundle.fusion_names, mi_seed, c.SELECTED_K)
    if not np.array_equal(np.asarray(view.selected, int), stored_sel):
        raise c.StageError(f"MI700 selector reproduction mismatch seed={seed} fold={fold}")

    fingerprint_obj = {
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "seed": seed,
        "fold": fold,
        "train_index_sha256": c.index_hash(tr),
        "val_index_sha256": c.index_hash(va),
        "selected_index_sha256": c.index_hash(stored_sel),
        "parent_fold_json_sha256": c.sha256_file(parent_js),
        "parent_fold_npz_sha256": c.sha256_file(parent_npz),
        "checkpoint_sha256": c.sha256_file(ckpt),
        "permutation_repeats": c.PERMUTATION_REPEATS,
        "groups": c.GROUPS,
        "baseline_max_abs_tol": c.BASELINE_MAX_ABS_TOL,
    }
    fingerprint = c.canonical_hash(fingerprint_obj)
    old = verify_existing_final(root, seed, fold, fingerprint)
    if old is not None:
        return old, True

    sp = state_path(root, seed, fold)
    state = load_or_init_state(sp, fingerprint, len(va))

    # Refit exact matched M0 once for this fold; the baseline must reproduce the frozen M0 evidence.
    bio.seed_all(model_seed)
    row_perm = np.random.default_rng(mix_seed).permutation(len(tr))
    model, params = bio.build_tabpfn(ckpt, model_seed)
    model.fit(view.train[row_perm], bundle.y[tr][row_perm])
    bio.verify_fitted_tabpfn(model)
    baseline = bio.predict_pos(model, view.val)
    max_abs = float(np.max(np.abs(baseline - stored_p)))
    auc_new = float(roc_auc_score(bundle.y[va], baseline))
    auc_old = float(roc_auc_score(bundle.y[va], stored_p))
    if max_abs > c.BASELINE_MAX_ABS_TOL or abs(auc_new - auc_old) > c.BASELINE_AUROC_TOL:
        raise c.StageError(
            f"Frozen M0 baseline reproduction failed seed={seed} fold={fold}: "
            f"max_abs={max_abs:.9g}, auc_diff={abs(auc_new-auc_old):.9g}"
        )
    if np.isfinite(state["baseline"]).all() and not np.allclose(state["baseline"], baseline, rtol=0, atol=c.BASELINE_MAX_ABS_TOL):
        raise c.StageError(f"Checkpoint baseline drift seed={seed} fold={fold}")
    state["baseline"][:] = baseline
    state["stored"][:] = stored_p
    save_state(sp, fingerprint, va, bundle.y[va], stored_sel, state)

    selected_group_counts = {}
    try:
        for gi, gname in enumerate(c.GROUP_NAMES):
            pos = c.group_positions(stored_sel, gname)
            selected_group_counts[gname] = int(len(pos))
            for rep in range(c.PERMUTATION_REPEATS):
                if int(state["done"][gi, rep]) == 1:
                    continue
                if len(pos) == 0:
                    pred = baseline.copy()
                else:
                    perm_seed = c.stable_seed(seed, fold, gi + 1, rep + 1, 12101)
                    rp = np.random.default_rng(perm_seed).permutation(len(va))
                    xv = np.asarray(view.val, np.float32).copy()
                    # One joint row permutation preserves within-group multivariate structure.
                    xv[:, pos] = xv[rp][:, pos]
                    pred = bio.predict_pos(model, xv)
                state["permuted"][gi, rep, :] = np.asarray(pred, np.float64)
                state["done"][gi, rep] = 1
                save_state(sp, fingerprint, va, bundle.y[va], stored_sel, state)
                print(
                    f"seed={seed} fold={fold} group={gname:<7} rep={rep+1}/{c.PERMUTATION_REPEATS} "
                    f"selected={len(pos):3d} PASS",
                    flush=True,
                )
    except KeyboardInterrupt:
        save_state(sp, fingerprint, va, bundle.y[va], stored_sel, state)
        print("\nSAFE PAUSE: completed permutation predictions were checkpointed.")
        print("Resume with the exact same command.")
        raise

    if not np.all(state["done"] == 1) or not np.isfinite(state["permuted"]).all():
        raise c.StageError(f"Incomplete permutation state seed={seed} fold={fold}")

    final_js, final_npz = final_paths(root, seed, fold)
    c.atomic_npz(
        final_npz,
        row_index=np.asarray(va, np.int64),
        label=np.asarray(bundle.y[va], np.int8),
        selected_indices=np.asarray(stored_sel, np.int64),
        baseline_probability=np.asarray(baseline, np.float64),
        stored_m0_probability=np.asarray(stored_p, np.float64),
        permuted_probability=np.asarray(state["permuted"], np.float64),
        group_names=np.asarray(c.GROUP_NAMES),
    )
    final_obj = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "fingerprint": fingerprint,
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "seed": seed,
        "outer_fold": fold,
        "rows": int(len(va)),
        "selected_k": c.SELECTED_K,
        "selected_group_counts": selected_group_counts,
        "mi_seed": int(mi_seed),
        "model_seed": int(model_seed),
        "row_mix_seed": int(mix_seed),
        "row_mix_permutation_sha256": bio.index_hash(row_perm),
        "baseline_reproduction_max_abs": max_abs,
        "baseline_auroc_rebuilt": auc_new,
        "baseline_auroc_stored": auc_old,
        "baseline_auroc_abs_diff": abs(auc_new - auc_old),
        "permutation_repeats": c.PERMUTATION_REPEATS,
        "group_order": c.GROUP_NAMES,
        "model_params": {k: str(v) for k, v in params.items()},
        "parent_fold_json_sha256": c.sha256_file(parent_js),
        "parent_fold_npz_sha256": c.sha256_file(parent_npz),
        "final_npz_sha256": c.sha256_file(final_npz),
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
    }
    c.atomic_json(final_js, final_obj)

    del model, view
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return final_obj, False


def build_overall_audit(root: Path, lock: dict):
    records = []
    artifacts = {}
    for seed in c.SEEDS:
        for fold in c.FOLDS:
            js, npz = final_paths(root, seed, fold)
            if not js.is_file() or not npz.is_file():
                return None
            jo = c.read_json(js)
            if jo.get("status") != "PASS" or jo.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
                raise c.StageError(f"Final permutation fold is not bound to current lock seed={seed} fold={fold}")
            if jo.get("final_npz_sha256") != c.sha256_file(npz):
                raise c.StageError(f"Final permutation artifact hash drift seed={seed} fold={fold}")
            records.append(jo)
            artifacts[str(js.relative_to(root))] = c.sha256_file(js)
            artifacts[str(npz.relative_to(root))] = c.sha256_file(npz)
    max_abs = max(float(x["baseline_reproduction_max_abs"]) for x in records)
    max_auc = max(float(x["baseline_auroc_abs_diff"]) for x in records)
    audit = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "completed_outer_folds": 25,
        "group_count": len(c.GROUP_NAMES),
        "permutation_repeats": c.PERMUTATION_REPEATS,
        "total_group_repeat_predictions": 25 * len(c.GROUP_NAMES) * c.PERMUTATION_REPEATS,
        "maximum_baseline_reproduction_abs_probability_difference": max_abs,
        "maximum_baseline_auroc_abs_difference": max_auc,
        "baseline_reproduction_gate": "PASS",
        "artifact_sha256": artifacts,
        "model_selection_performed": False,
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
    }
    c.atomic_json(root / c.PERM_AUDIT_REL, audit)
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    ap.add_argument("--seeds", default="all", help="all or comma-separated subset of 101,202,303,404,505")
    ap.add_argument("--folds", default="all", help="all or comma-separated subset of 1,2,3,4,5")
    a = ap.parse_args()
    root = a.root.expanduser().resolve()
    seeds = parse_int_list(a.seeds, c.SEEDS)
    folds = parse_int_list(a.folds, c.FOLDS)

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_lock_artifacts(root, lock)
    mi = c.read_json(c.require(root / c.MI_AUDIT_REL))
    if mi.get("status") != "PASS" or mi.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.StageError("MI700 stability audit is not bound to current explanation lock")
    bio, _, _, bundle, _, _ = c.load_parent(root)
    bio.check_env()
    ckpt = bio.find_v26_checkpoint()

    total = len(seeds) * len(folds)
    done = 0
    try:
        for seed in seeds:
            for fold in folds:
                obj, reused = run_fold(root, lock, bio, bundle, ckpt, seed, fold)
                done += 1
                print(
                    f"[{done:02d}/{total:02d}] {'REUSE' if reused else 'PASS'} seed={seed} fold={fold} "
                    f"baseline_max_abs={float(obj['baseline_reproduction_max_abs']):.3e}",
                    flush=True,
                )
    except KeyboardInterrupt:
        return 130

    audit = build_overall_audit(root, lock)
    if audit is None:
        print("Execution subset complete; no scientific aggregation until all 25 folds are complete.")
    else:
        print("\nATTEMPT5 HELD-OUT GROUP PERMUTATION RELIANCE: PASS")
        print("Outer folds               : 25/25")
        print(f"Group x repeat predictions: {audit['total_group_repeat_predictions']}")
        print(f"Baseline max abs diff     : {audit['maximum_baseline_reproduction_abs_probability_difference']:.3e}")
        print("Retraining after permutation: NONE")
        print("Model/anchor change       : NONE")
        print("Challenge predictions used: NO")
        print("Protected benchmark       : NOT ACCESSED")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
