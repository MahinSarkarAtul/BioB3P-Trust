#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

STAGE = "attempt5_e2150_inner_oof_reconstruction_v1"
VERSION = "1.0.0"
SELECTED_EXPERT = "E2_150"
SEEDS = [101, 202, 303]
N_OUTER = 5
N_INNER = 3
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780

EXPECTED_STAGE5A44_SHA256 = "7af469e79bd194d1cd67d01721b5d547fc053d3ea98d1903ccb9bdbea7af70c4"
EXPECTED_STAGE5A_COMMON_SHA256 = "5e296d3a3ad2959db8fe1ae4ea4c04490e68a4b3157edf94f726e1eb71865b59"

LOCK_REL = Path(
    "locks/attempt5_e2150_inner_oof_reconstruction_v1/"
    "ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_LOCK_v1.0.json"
)
RESULT_REL = Path("results/attempt5_e2150_inner_oof_reconstruction_v1")
AUDIT_REL = Path("audits/attempt5_e2150_inner_oof_reconstruction_v1")
STAGE5A_RUNNER_REL = Path("code/44_stage5a_frozen_screen_v1.py")
STAGE5A_COMMON_REL = Path("code/stage5a_common_v1.py")
MANIFEST_REL = Path("cache/stage5a_sequence_peft_v1/DEV_MANIFEST.csv")
CACHE_DIR_REL = Path("cache/stage5a_sequence_peft_v1/cache_e2_150")


class ReconError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_index(a: np.ndarray) -> str:
    arr = np.asarray(a, dtype=np.int64)
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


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


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ReconError(f"Expected JSON object: {path}")
    return obj


def current_versions() -> dict:
    out = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "torch"]:
        try:
            out[name] = md.version(name)
        except Exception:
            out[name] = "UNAVAILABLE"
    return out


def load_lock(root: Path) -> dict:
    p = root / LOCK_REL
    if not p.is_file():
        raise ReconError(f"Missing reconstruction lock: {p}")
    d = read_json(p)
    stored = d.get("lock_payload_sha256")
    body = dict(d)
    body.pop("lock_payload_sha256", None)
    if stored != canonical_hash(body):
        raise ReconError("Reconstruction lock self-integrity failed")
    if d.get("status") != "LOCKED_BEFORE_RECONSTRUCTION_RESULTS":
        raise ReconError("Unexpected reconstruction lock status")
    if d.get("selected_expert") != SELECTED_EXPERT:
        raise ReconError("Reconstruction lock expert drift")

    # Current code and historical scientific source must still match the lock.
    for rel, wanted in d.get("code_sha256", {}).items():
        p2 = root / rel
        if not p2.is_file() or sha256_file(p2) != wanted:
            raise ReconError(f"Locked reconstruction code drift: {p2}")

    stage = d["stage5a_provenance"]
    for key, rel in [
        ("runner_sha256", STAGE5A_RUNNER_REL),
        ("common_sha256", STAGE5A_COMMON_REL),
        ("manifest_sha256", MANIFEST_REL),
        ("cache_meta_sha256", CACHE_DIR_REL / "CACHE_META.json"),
        ("residues_sha256", CACHE_DIR_REL / "RESIDUES_FLOAT16.npy"),
        ("offsets_sha256", CACHE_DIR_REL / "OFFSETS_INT64.npy"),
    ]:
        p2 = root / rel
        if not p2.is_file() or sha256_file(p2) != stage[key]:
            raise ReconError(f"Stage5A provenance drift: {rel}")

    if current_versions() != d.get("runtime_versions_at_lock"):
        raise ReconError(
            "Runtime package versions differ from reconstruction lock. "
            "Do not silently reconstruct under a changed environment."
        )
    return d


def load_stage5a_modules(root: Path):
    # Running code/75... places project code/ on sys.path, but be explicit.
    code_dir = root / "code"
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    common_path = root / STAGE5A_COMMON_REL
    runner_path = root / STAGE5A_RUNNER_REL
    if sha256_file(common_path) != EXPECTED_STAGE5A_COMMON_SHA256:
        raise ReconError("Historical common source SHA mismatch")
    if sha256_file(runner_path) != EXPECTED_STAGE5A44_SHA256:
        raise ReconError("Historical frozen runner SHA mismatch")

    import stage5a_common_v1 as common

    spec = importlib.util.spec_from_file_location("stage5a_frozen_screen_v1_exact", runner_path)
    if spec is None or spec.loader is None:
        raise ReconError("Could not load historical Stage5A1 runner")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    if getattr(runner, "RUNNER_REVISION", None) != "1.1-exact-resume-determinism-hardened":
        raise ReconError("Unexpected historical Stage5A1 runner revision")
    return common, runner


def load_manifest(common) -> Tuple[pd.DataFrame, np.ndarray]:
    rows = common.load_dev_manifest()
    y = common.labels_from_manifest(rows)
    if (len(y), int(y.sum()), int((y == 0).sum())) != (
        EXPECTED_ROWS, EXPECTED_POS, EXPECTED_NEG
    ):
        raise ReconError("Development cohort drift")
    # Build a dataframe only for audit convenience.
    df = pd.DataFrame(rows)
    return df, np.asarray(y, dtype=np.int8)


def splits(y: np.ndarray, seed: int, fold: int):
    from sklearn.model_selection import StratifiedKFold

    outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
    outer_splits = list(outer.split(np.zeros(len(y)), y))
    tr, va = outer_splits[fold - 1]
    inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed * 100 + fold)
    inner_splits = list(inner.split(np.zeros(len(tr)), y[tr]))
    return np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64), inner_splits


def original_task(root: Path, seed: int, fold: int, lock: dict) -> dict:
    key = f"seed{seed}_fold{fold}"
    rec = lock["frozen_stage5a1_e2_150_tasks"][key]
    jp = root / rec["json_path"]
    npz = root / rec["npz_path"]
    if sha256_file(jp) != rec["json_sha256"] or sha256_file(npz) != rec["npz_sha256"]:
        raise ReconError(f"Frozen Stage5A1 result drift {key}")
    d = read_json(jp)
    if not math.isclose(float(d["threshold"]), float(rec["threshold"]), rel_tol=0.0, abs_tol=0.0):
        raise ReconError(f"Frozen threshold metadata drift {key}")
    if not math.isclose(float(d["inner_oof_mcc"]), float(rec["inner_oof_mcc"]), rel_tol=0.0, abs_tol=0.0):
        raise ReconError(f"Frozen inner MCC metadata drift {key}")
    return d


def part_paths(fold_dir: Path, inner_fold: int) -> Tuple[Path, Path]:
    d = fold_dir / "inner_parts"
    return d / f"inner_{inner_fold:02d}.npz", d / f"inner_{inner_fold:02d}.json"


def part_fingerprint(lock: dict, seed: int, fold: int, inner_fold: int, itr: np.ndarray, iva: np.ndarray) -> str:
    payload = {
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "seed": seed,
        "outer_fold": fold,
        "inner_fold": inner_fold,
        "inner_train_index_sha256": sha256_index(itr),
        "inner_val_index_sha256": sha256_index(iva),
        "selected_expert": SELECTED_EXPERT,
    }
    return canonical_hash(payload)


def load_part_if_valid(
    npz_path: Path,
    json_path: Path,
    fingerprint: str,
    expected_iva: np.ndarray,
    y: np.ndarray,
):
    if not npz_path.exists() and not json_path.exists():
        return None
    if not npz_path.is_file() or not json_path.is_file():
        raise ReconError(f"Incomplete inner-part pair: {npz_path} / {json_path}")
    meta = read_json(json_path)
    if meta.get("status") != "PASS" or meta.get("fingerprint") != fingerprint:
        raise ReconError(f"Inner-part metadata/fingerprint mismatch: {json_path}")
    if meta.get("npz_sha256") != sha256_file(npz_path):
        raise ReconError(f"Inner-part NPZ hash mismatch: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        rid = np.asarray(z["row_index"], dtype=np.int64)
        yy = np.asarray(z["y"], dtype=np.int8)
        prob = np.asarray(z["probability"], dtype=float)
    if not np.array_equal(rid, np.asarray(expected_iva, dtype=np.int64)):
        raise ReconError(f"Inner-part row order mismatch: {npz_path}")
    if not np.array_equal(yy, y[expected_iva]):
        raise ReconError(f"Inner-part labels mismatch: {npz_path}")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ReconError(f"Invalid inner-part probabilities: {npz_path}")
    return prob


def save_part(
    npz_path: Path,
    json_path: Path,
    fingerprint: str,
    seed: int,
    fold: int,
    inner_fold: int,
    itr: np.ndarray,
    iva: np.ndarray,
    y: np.ndarray,
    prob: np.ndarray,
    gate: np.ndarray,
    train_meta: dict,
) -> None:
    atomic_npz(
        npz_path,
        row_index=np.asarray(iva, dtype=np.int64),
        y=np.asarray(y[iva], dtype=np.int8),
        probability=np.asarray(prob, dtype=np.float64),
        gate=np.asarray(gate, dtype=np.float32),
    )
    meta = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "fingerprint": fingerprint,
        "seed": seed,
        "outer_fold": fold,
        "inner_fold": inner_fold,
        "selected_expert": SELECTED_EXPERT,
        "inner_train_rows": int(len(itr)),
        "inner_val_rows": int(len(iva)),
        "inner_train_index_sha256": sha256_index(itr),
        "inner_val_index_sha256": sha256_index(iva),
        "npz_sha256": sha256_file(npz_path),
        "training_meta": train_meta,
        "protected_benchmark_accessed": False,
        "new_scientific_model_search": False,
    }
    atomic_json(json_path, meta)


def final_paths(root: Path, seed: int, fold: int) -> Tuple[Path, Path]:
    d = root / RESULT_REL / "folds" / f"seed_{seed:04d}" / f"fold_{fold:02d}"
    return d / "E2_150_INNER_OOF_FINAL.npz", d / "E2_150_INNER_OOF_FINAL.json"


def fold_complete(root: Path, lock: dict, seed: int, fold: int, tr: np.ndarray, y: np.ndarray) -> bool:
    npz, js = final_paths(root, seed, fold)
    if not npz.exists() and not js.exists():
        return False
    if not npz.is_file() or not js.is_file():
        raise ReconError(f"Incomplete final reconstruction pair seed={seed} fold={fold}")
    meta = read_json(js)
    if meta.get("status") != "PASS":
        raise ReconError(f"Final reconstruction not PASS seed={seed} fold={fold}")
    if meta.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise ReconError(f"Final reconstruction lock mismatch seed={seed} fold={fold}")
    if meta.get("npz_sha256") != sha256_file(npz):
        raise ReconError(f"Final reconstruction hash mismatch seed={seed} fold={fold}")
    with np.load(npz, allow_pickle=False) as z:
        rid = np.asarray(z["row_index"], dtype=np.int64)
        yy = np.asarray(z["y"], dtype=np.int8)
        prob = np.asarray(z["probability"], dtype=float)
        inner_id = np.asarray(z["inner_fold_id"], dtype=np.int8)
    if not np.array_equal(rid, tr) or not np.array_equal(yy, y[tr]):
        raise ReconError(f"Final reconstruction row/label mismatch seed={seed} fold={fold}")
    if prob.shape != (len(tr),) or not np.isfinite(prob).all():
        raise ReconError(f"Invalid final probabilities seed={seed} fold={fold}")
    if set(inner_id.tolist()) != {1, 2, 3}:
        raise ReconError(f"Inner-fold IDs incomplete seed={seed} fold={fold}")
    return True


def aggregate(root: Path, lock: dict, y: np.ndarray, common) -> dict:
    rows = []
    all_frames = []
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            tr, _, _ = splits(y, seed, fold)
            npz, js = final_paths(root, seed, fold)
            if not fold_complete(root, lock, seed, fold, tr, y):
                raise ReconError(f"Missing final reconstruction seed={seed} fold={fold}")
            meta = read_json(js)
            with np.load(npz, allow_pickle=False) as z:
                rid = np.asarray(z["row_index"], dtype=np.int64)
                yy = np.asarray(z["y"], dtype=np.int8)
                prob = np.asarray(z["probability"], dtype=float)
                iid = np.asarray(z["inner_fold_id"], dtype=np.int8)
            rows.append({
                "seed": seed,
                "fold": fold,
                "rows": len(rid),
                "threshold": float(meta["reconstructed_threshold"]),
                "inner_oof_mcc": float(meta["reconstructed_inner_oof_mcc"]),
                "original_threshold": float(meta["original_threshold"]),
                "original_inner_oof_mcc": float(meta["original_inner_oof_mcc"]),
                "threshold_exact_match": bool(meta["threshold_exact_match"]),
                "inner_mcc_exact_match": bool(meta["inner_mcc_exact_match"]),
                "final_npz_sha256": sha256_file(npz),
            })
            all_frames.append(pd.DataFrame({
                "seed": seed,
                "outer_fold": fold,
                "row_index": rid,
                "label": yy,
                "probability": prob,
                "inner_fold_id": iid,
            }))

    table = pd.DataFrame(rows).sort_values(["seed", "fold"]).reset_index(drop=True)
    if len(table) != len(SEEDS) * N_OUTER:
        raise ReconError("Expected 15 reconstructed outer folds")
    if not table["threshold_exact_match"].all() or not table["inner_mcc_exact_match"].all():
        raise ReconError("At least one reconstructed fold failed exact Stage5A1 threshold/MCC reproduction")

    out_root = root / RESULT_REL
    table_path = out_root / "TABLE_E2150_INNER_RECONSTRUCTION_VERIFICATION.csv"
    tmp = table_path.with_name(table_path.name + f".tmp.{os.getpid()}")
    table.to_csv(tmp, index=False, float_format="%.17g")
    os.replace(tmp, table_path)

    full = pd.concat(all_frames, ignore_index=True)
    full_path = out_root / "E2_150_RECONSTRUCTED_INNER_OOF_ALL_FOLDS.csv"
    tmp2 = full_path.with_name(full_path.name + f".tmp.{os.getpid()}")
    full.to_csv(tmp2, index=False, float_format="%.17g")
    os.replace(tmp2, full_path)

    # Each seed has five different outer-training datasets, so rows repeat across folds by design.
    summary = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "decision": "E2_150_INNER_OOF_RECONSTRUCTION_VERIFIED",
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "selected_expert": SELECTED_EXPERT,
        "outer_folds_reconstructed": 15,
        "inner_fits_total": 45,
        "all_thresholds_exactly_reproduced": True,
        "all_inner_oof_mcc_exactly_reproduced": True,
        "reconstruction_training_performed": True,
        "new_scientific_model_search": False,
        "new_hyperparameter_selection": False,
        "new_threshold_policy": False,
        "protected_benchmark_accessed": False,
        "table_sha256": sha256_file(table_path),
        "all_inner_oof_csv_sha256": sha256_file(full_path),
    }
    audit_root = root / AUDIT_REL
    audit_root.mkdir(parents=True, exist_ok=True)
    atomic_json(audit_root / "ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_AUDIT.json", summary)
    return summary


def self_test() -> int:
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray([0] * 30 + [1] * 6, dtype=np.int8)
    outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=101)
    seen = np.zeros(len(y), dtype=int)
    for _, va in outer.split(np.zeros(len(y)), y):
        seen[va] += 1
    if not np.all(seen == 1):
        raise ReconError("Synthetic outer split coverage failed")
    a = np.asarray([4, 1, 9], dtype=np.int64)
    if sha256_index(a) == sha256_index(a[::-1]):
        raise ReconError("Index hash is unexpectedly order-insensitive")
    print("ATTEMPT5 E2_150 INNER-OOF RECONSTRUCTION SELF-TEST: PASS")
    print("Split coverage   : PASS")
    print("Index-order hash : PASS")
    print("Scientific search: NONE")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--outer-folds", nargs="*", type=int, default=list(range(1, N_OUTER + 1)))
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    root = args.root.expanduser().resolve()
    lock = load_lock(root)

    if args.seeds != SEEDS:
        raise ReconError("Partial/adaptive seed selection is not allowed; use the locked seeds 101 202 303")
    if args.outer_folds != list(range(1, N_OUTER + 1)):
        raise ReconError("Partial/adaptive fold selection is not allowed; use all locked folds 1..5")

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ReconError(
            "Export CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching Python."
        )

    common, historical = load_stage5a_modules(root)

    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    if not torch.are_deterministic_algorithms_enabled():
        raise ReconError("Strict PyTorch deterministic algorithms are not enabled")
    if not torch.cuda.is_available():
        raise ReconError("CUDA is required to reproduce the historical Stage5A1 training path")

    manifest, y = load_manifest(common)
    store = common.RaggedEmbeddingStore(root / CACHE_DIR_REL)
    if store.hidden != 640 or store.n != EXPECTED_ROWS:
        raise ReconError("E2_150 ragged embedding-store dimensions changed")

    # Verify all frozen parent tasks before any reconstruction fit.
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            _ = original_task(root, seed, fold, lock)

    print("=" * 112)
    print("ATTEMPT-5 E2_150 INNER-OOF MINIMAL EXACT RECONSTRUCTION")
    print("=" * 112)
    print("Rows                  : 7,121")
    print("Expert                : E2_150 frozen Stage5A1")
    print("Outer folds           : 15")
    print("Inner fits            : 45 total")
    print("Representation cache  : frozen E2_150 residue cache (no ESM forward pass)")
    print("Head training         : exact historical Stage5A1 head settings")
    print("Scientific model search: NONE")
    print("Protected benchmark   : NOT ACCESSED")
    print("Preflight             : PASS")

    if args.preflight_only:
        return 0

    total_start = time.time()
    complete_count = 0

    with common.GracefulStop() as stop:
        for seed in SEEDS:
            for fold in range(1, N_OUTER + 1):
                tr, va, inner_splits = splits(y, seed, fold)
                final_npz, final_js = final_paths(root, seed, fold)
                fold_dir = final_npz.parent

                if fold_complete(root, lock, seed, fold, tr, y):
                    complete_count += 1
                    print(
                        f"[{complete_count:02d}/15] REUSE seed={seed} fold={fold} "
                        f"rows={len(tr)}",
                        flush=True,
                    )
                    continue

                print()
                print("-" * 112)
                print(f"[{complete_count+1:02d}/15] START seed={seed} fold={fold} outer_train={len(tr)}")
                print("-" * 112)

                inner_prob = np.full(len(tr), np.nan, dtype=float)
                inner_fold_id = np.zeros(len(tr), dtype=np.int8)
                pos = {int(r): j for j, r in enumerate(tr)}

                for ik, (itr_rel, iva_rel) in enumerate(inner_splits, start=1):
                    itr = tr[np.asarray(itr_rel, dtype=np.int64)]
                    iva = tr[np.asarray(iva_rel, dtype=np.int64)]
                    part_npz, part_js = part_paths(fold_dir, ik)
                    fp = part_fingerprint(lock, seed, fold, ik, itr, iva)
                    prob = load_part_if_valid(part_npz, part_js, fp, iva, y)

                    if prob is None:
                        print(
                            f"    inner {ik}/3 FIT exact: train={len(itr)} val={len(iva)}",
                            flush=True,
                        )
                        ckpt_dir = fold_dir / "training_checkpoints" / f"inner_{ik:02d}"
                        st, train_meta, gate = historical.fit_head(
                            store,
                            y,
                            itr,
                            seed + fold * 1000 + ik * 17,
                            ckpt_dir,
                            stop,
                            **common.FROZEN_HEAD_CONFIG,
                        )
                        if stop.stop:
                            print(
                                "SAFE PAUSE COMPLETE. Re-run the identical command; "
                                "the current exact training checkpoint will resume.",
                                flush=True,
                            )
                            return 130
                        ids, p = historical.predict_head(
                            store,
                            y,
                            iva,
                            st,
                            common.FROZEN_HEAD_CONFIG["dropout"],
                            common.FROZEN_HEAD_CONFIG["hidden_head"],
                        )
                        if set(ids.tolist()) != set(map(int, iva.tolist())):
                            raise ReconError(f"Inner prediction row mismatch seed={seed} fold={fold} inner={ik}")
                        order = {int(r): j for j, r in enumerate(ids)}
                        prob = np.asarray([p[order[int(r)]] for r in iva], dtype=float)
                        if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
                            raise ReconError("Invalid reconstructed inner probabilities")
                        save_part(
                            part_npz, part_js, fp, seed, fold, ik,
                            itr, iva, y, prob, gate, train_meta
                        )
                        del st
                    else:
                        print(f"    inner {ik}/3 REUSE verified indexed probabilities", flush=True)

                    for rid, pr in zip(iva, prob):
                        j = pos[int(rid)]
                        if np.isfinite(inner_prob[j]):
                            raise ReconError(f"Duplicate inner OOF assignment seed={seed} fold={fold} row={rid}")
                        inner_prob[j] = float(pr)
                        inner_fold_id[j] = ik

                if not np.isfinite(inner_prob).all():
                    raise ReconError(f"Incomplete reconstructed inner OOF seed={seed} fold={fold}")
                if set(inner_fold_id.tolist()) != {1, 2, 3}:
                    raise ReconError(f"Incomplete inner-fold IDs seed={seed} fold={fold}")

                threshold, inner_mcc = common.choose_threshold_mcc(y[tr], inner_prob)
                frozen = original_task(root, seed, fold, lock)
                orig_threshold = float(frozen["threshold"])
                orig_inner_mcc = float(frozen["inner_oof_mcc"])

                threshold_match = math.isclose(
                    threshold, orig_threshold, rel_tol=0.0, abs_tol=0.0
                )
                mcc_match = math.isclose(
                    inner_mcc, orig_inner_mcc, rel_tol=0.0, abs_tol=1e-12
                )
                if not threshold_match or not mcc_match:
                    raise ReconError(
                        f"Historical Stage5A1 reproduction failed seed={seed} fold={fold}: "
                        f"threshold {threshold} vs {orig_threshold}; "
                        f"inner MCC {inner_mcc:.17g} vs {orig_inner_mcc:.17g}. "
                        "Do not continue to fusion."
                    )

                atomic_npz(
                    final_npz,
                    row_index=np.asarray(tr, dtype=np.int64),
                    y=np.asarray(y[tr], dtype=np.int8),
                    probability=np.asarray(inner_prob, dtype=np.float64),
                    inner_fold_id=np.asarray(inner_fold_id, dtype=np.int8),
                )
                meta = {
                    "stage": STAGE,
                    "version": VERSION,
                    "status": "PASS",
                    "lock_payload_sha256": lock["lock_payload_sha256"],
                    "seed": seed,
                    "outer_fold": fold,
                    "selected_expert": SELECTED_EXPERT,
                    "outer_train_rows": int(len(tr)),
                    "outer_train_index_sha256": sha256_index(tr),
                    "outer_val_index_sha256": sha256_index(va),
                    "reconstructed_threshold": float(threshold),
                    "original_threshold": orig_threshold,
                    "threshold_exact_match": bool(threshold_match),
                    "reconstructed_inner_oof_mcc": float(inner_mcc),
                    "original_inner_oof_mcc": orig_inner_mcc,
                    "inner_mcc_exact_match": bool(mcc_match),
                    "npz_sha256": sha256_file(final_npz),
                    "reconstruction_training_performed": True,
                    "new_scientific_model_search": False,
                    "protected_benchmark_accessed": False,
                }
                atomic_json(final_js, meta)
                complete_count += 1
                elapsed = time.time() - total_start
                eta = (15 - complete_count) * (elapsed / max(1, complete_count))
                print(
                    f"PASS seed={seed} fold={fold} | threshold={threshold:.3f} "
                    f"| inner-MCC={inner_mcc:.4f} | historical match=EXACT "
                    f"| progress={complete_count}/15 | ETA~{common.hms(eta)}",
                    flush=True,
                )

    summary = aggregate(root, lock, y, common)
    print()
    print("=" * 112)
    print("ATTEMPT5 E2_150 INNER-OOF RECONSTRUCTION: PASS")
    print("=" * 112)
    print("Outer folds reconstructed       : 15/15")
    print("Inner fits represented          : 45")
    print("Historical thresholds reproduced: 15/15 EXACT")
    print("Historical inner-MCC reproduced : 15/15 EXACT")
    print("Scientific model search         : NONE")
    print("Protected benchmark             : NOT ACCESSED")
    print("Decision:", summary["decision"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReconError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        raise SystemExit(2)
