#!/usr/bin/env python3
"""RAIC v2 Stage B — natural-nearest and weighted-kNN controls.

Reuses Stage-A random-balanced and nearest-balanced TabPFN outputs exactly.
The only substantial new GPU work is NATURAL_NEAREST_K32_TABPFN.
"""
from __future__ import annotations

# Apply the execution-only CPU/BLAS guard before importing numpy-heavy modules.
import argparse, os, signal, time
from pathlib import Path

def _preparse():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--cpu-threads", type=int, default=8)
    return p.parse_known_args()[0]
_PRE = _preparse()
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = str(_PRE.cpu_threads)

from datetime import datetime
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import attempt5_raic_next_v2 as V

STAGE = "attempt5_raic_v2_stageB"
VERSION = "2.1.0"
EXPECTED_PARENT_V2_PAYLOAD = "6a482cdce928d54716a9645499dad40258aaaa203167313bd0e3127700125704"
LOCK_REL = Path("locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_PROTOCOL_LOCK_v2.1.json")
RESULT_DIR = Path("results/attempt5_raic_v2_stageB")
REPORT_DIR = Path("reports/attempt5_raic_v2_stageB")
FIG_DIR = REPORT_DIR / "figures"
NATURAL_K = 32
CHUNK_SIZE = 128
CPU_THREADS = 8
BATCH_SIZE = 64
SEED = 101
FIXED_THRESHOLD = 0.5

_STOP = False


def _request_stop(signum, frame):
    global _STOP
    _STOP = True
    print("\nPause requested. The current completed chunk will be checkpointed; finalized evidence will not be overwritten.", flush=True)


def _parse_neighbors(series: pd.Series, k: int) -> np.ndarray:
    rows = []
    for s in series.astype(str):
        x = [int(v) for v in s.split("|") if v != ""]
        if len(x) != k or len(set(x)) != k:
            raise V.V2Error(f"Malformed neighbor list: expected {k} unique rows")
        rows.append(x)
    return np.asarray(rows, np.int32)


def _one_based_rank(values: np.ndarray, higher_is_better: bool, global_rows: np.ndarray) -> np.ndarray:
    v = np.asarray(values, float)
    g = np.asarray(global_rows, int)
    if v.ndim != 1 or g.shape != v.shape or not np.isfinite(v).all():
        raise V.V2Error("Invalid rank inputs")
    primary = -v if higher_is_better else v
    order = np.lexsort((g, primary))
    r = np.empty(len(v), np.int32)
    r[order] = np.arange(1, len(v) + 1, dtype=np.int32)
    return r


def _rank01(values: np.ndarray, higher_is_better: bool, global_rows: np.ndarray) -> np.ndarray:
    r = _one_based_rank(values, higher_is_better, global_rows).astype(float) - 1.0
    return r / float(max(1, len(r) - 1))


def _geometry(prep) -> tuple[np.ndarray, np.ndarray]:
    mi_t = prep.mi_train.astype(np.float32, copy=False)
    mi_q = prep.mi_query.astype(np.float32, copy=False)
    t2 = np.sum(mi_t * mi_t, axis=1, dtype=np.float64)
    q2 = np.sum(mi_q * mi_q, axis=1, dtype=np.float64)
    d2 = q2[:, None] + t2[None, :] - 2.0 * np.asarray(mi_q @ mi_t.T, np.float64)
    np.maximum(d2, 0.0, out=d2)
    md = np.sqrt(d2)
    es = np.asarray(prep.esm_query @ prep.esm_train.T, np.float64)
    if not np.isfinite(md).all() or not np.isfinite(es).all():
        raise V.V2Error("Nonfinite Stage-B retrieval geometry")
    return md, es


def natural_and_knn_chunk(prep, y_train: np.ndarray, train_global: np.ndarray, query_global: np.ndarray,
                           balanced_pos_global: np.ndarray, balanced_neg_global: np.ndarray) -> dict:
    """Compute natural top-32 and fixed inverse-rank kNN on Stage-A balanced neighbors."""
    yt = np.asarray(y_train, np.int8)
    tr = np.asarray(train_global, int)
    qg = np.asarray(query_global, int)
    if len(tr) != len(yt):
        raise V.V2Error("Training-row/label mismatch")
    md, es = _geometry(prep)
    n = len(qg)
    nat_local = np.empty((n, NATURAL_K), np.int32)
    nat_pos = np.empty(n, np.int16)
    knn_p = np.empty(n, np.float64)
    g2l = np.full(V.R1.EXPECTED_ROWS, -1, np.int32)
    g2l[tr] = np.arange(len(tr), dtype=np.int32)

    for j in range(n):
        rm = _rank01(md[j], False, tr)
        re = _rank01(es[j], True, tr)
        fused = 0.5 * rm + 0.5 * re
        order = np.lexsort((tr, fused))[:NATURAL_K]
        nat_local[j] = order.astype(np.int32)
        nat_pos[j] = int(np.sum(yt[order] == 1))

        bg = np.r_[balanced_pos_global[j], balanced_neg_global[j]].astype(int)
        if len(bg) != 32 or len(np.unique(bg)) != 32:
            raise V.V2Error("Balanced Stage-A neighbor set is not 32 unique rows")
        if np.any(bg < 0) or np.any(bg >= len(g2l)) or np.any(g2l[bg] < 0):
            raise V.V2Error("Stage-A balanced neighbor is not in current outer-training memory")
        bl = g2l[bg]
        if int(np.sum(yt[bl] == 1)) != 16 or int(np.sum(yt[bl] == 0)) != 16:
            raise V.V2Error("Stage-A balanced neighbor class count drift")
        rmi = _one_based_rank(md[j, bl], False, bg).astype(float)
        res = _one_based_rank(es[j, bl], True, bg).astype(float)
        w = 0.5 * (1.0 / rmi + 1.0 / res)
        knn_p[j] = float(np.sum(w * yt[bl]) / np.sum(w))

    return {
        "natural_local": nat_local,
        "natural_positive_count": nat_pos,
        "knn_probability": knn_p,
    }


def build_natural_contexts(prep, y_train: np.ndarray, natural_local: np.ndarray, query_global: np.ndarray,
                           seed: int, fold: int) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    xlist, ylist, qlist, positions = [], [], [], []
    fallback = np.zeros(len(query_global), np.uint8)
    fallback_prob = np.full(len(query_global), np.nan, np.float64)
    yt = np.asarray(y_train, np.int8)
    for j, qrow in enumerate(map(int, query_global)):
        loc = np.asarray(natural_local[j], int)
        yy = yt[loc]
        classes = np.unique(yy)
        if len(classes) == 1:
            fallback[j] = 1
            fallback_prob[j] = float(classes[0])
            continue
        if set(map(int, classes)) != {0, 1}:
            raise V.V2Error("Natural context class-set drift")
        rng = np.random.default_rng(V.R1.stable_seed(20260901, seed, fold, qrow, 3201))
        perm = rng.permutation(NATURAL_K)
        xlist.append(np.asarray(prep.mi_train[loc][perm], np.float32))
        ylist.append(np.asarray(yy[perm], np.int8))
        qlist.append(np.asarray(prep.mi_query[j:j+1], np.float32))
        positions.append(j)
    return xlist, ylist, qlist, np.asarray(positions, int), np.column_stack([fallback, fallback_prob])


def fold_paths(root: Path, fold: int) -> dict[str, Path]:
    d = root / RESULT_DIR / f"seed_{SEED:04d}" / f"fold_{fold:02d}"
    return {
        "dir": d,
        "state": d / "STAGEB_RESUME_STATE.npz",
        "pred": d / "RAIC_STAGEB_FOLD_PREDICTIONS.csv",
        "retrieval": d / "RAIC_STAGEB_FOLD_RETRIEVAL.csv",
        "audit": d / "RAIC_STAGEB_FOLD_FINAL.json",
    }


def _config_hash(lock_sha: str, fold: int, tr: np.ndarray, va: np.ndarray, mi_seed: int,
                 selected: np.ndarray, stagea_audit: dict) -> str:
    return V.canonical_hash({
        "stageB_lock": lock_sha, "seed": SEED, "fold": fold,
        "train_hash": V.index_hash(tr), "val_hash": V.index_hash(va),
        "mi_seed": int(mi_seed), "mi_selected_hash": V.index_hash(np.asarray(selected, int)),
        "stageA_audit_payload": stagea_audit.get("audit_payload_sha256"),
        "natural_k": NATURAL_K, "chunk": CHUNK_SIZE, "batch": BATCH_SIZE,
        "fixed_threshold": FIXED_THRESHOLD,
        "knn_formula": "0.5*(1/rank_MI+1/rank_ESM) on exact balanced 16+16 Stage-A neighbors",
        "single_class_rule": "empirical 0/1; no binary TabPFN call",
    })


def _empty_state(n: int, cfg: str) -> dict[str, np.ndarray]:
    return {
        "config_hash": np.asarray([cfg]),
        "done": np.zeros(n, np.uint8),
        "natural_probability": np.full(n, np.nan, np.float64),
        "knn_probability": np.full(n, np.nan, np.float64),
        "natural_neighbor_global": np.full((n, NATURAL_K), -1, np.int32),
        "natural_positive_count": np.full(n, -1, np.int16),
        "natural_single_class_fallback": np.zeros(n, np.uint8),
    }


def _load_state(p: Path, n: int, cfg: str) -> dict[str, np.ndarray]:
    if not p.is_file():
        return _empty_state(n, cfg)
    with np.load(p, allow_pickle=False) as z:
        s = {k: np.asarray(z[k]) for k in z.files}
    if str(s.get("config_hash", np.asarray([""]))[0]) != cfg:
        raise V.V2Error("Stage-B resume config hash mismatch")
    shapes = {
        "done": (n,), "natural_probability": (n,), "knn_probability": (n,),
        "natural_neighbor_global": (n, NATURAL_K), "natural_positive_count": (n,),
        "natural_single_class_fallback": (n,),
    }
    for k, sh in shapes.items():
        if k not in s or s[k].shape != sh:
            raise V.V2Error(f"Stage-B resume shape drift: {k}")
    done = s["done"].astype(bool)
    if done.any():
        if not np.isfinite(s["natural_probability"][done]).all() or not np.isfinite(s["knn_probability"][done]).all():
            raise V.V2Error("Completed Stage-B rows contain nonfinite scores")
        if (s["natural_neighbor_global"][done] < 0).any() or (s["natural_positive_count"][done] < 0).any():
            raise V.V2Error("Completed Stage-B rows missing retrieval provenance")
    return s


def _save_state(p: Path, s: dict[str, np.ndarray]) -> None:
    V.mutable_npz(p, **s)


def load_stageb_lock(root: Path) -> dict:
    p = V.require(root / LOCK_REL, "Stage-B protocol lock")
    o = V.verify_self_hashed_json(p, "lock_payload_sha256")
    if o.get("status") != "RAIC_V2_STAGEB_PROTOCOL_LOCKED_DEVELOPMENT_ONLY":
        raise V.V2Error("Stage-B lock status drift")
    if o.get("activation", {}).get("parent_v2_lock_payload_sha256") != EXPECTED_PARENT_V2_PAYLOAD:
        raise V.V2Error("Stage-B lock parent drift")
    if o.get("protected_benchmark_accessed") is not False:
        raise V.V2Error("Stage-B protected-data boundary drift")
    for rel, want in o.get("code_sha256", {}).items():
        if V.sha256_file(V.require(root / rel, rel)) != want:
            raise V.V2Error(f"Stage-B code hash drift: {rel}")
    for rel, want in o.get("dependency_sha256", {}).items():
        if V.sha256_file(V.require(root / rel, rel)) != want:
            raise V.V2Error(f"Stage-B dependency hash drift: {rel}")
    for rel, want in o.get("parent_input_sha256", {}).items():
        if V.sha256_file(V.require(root / rel, rel)) != want:
            raise V.V2Error(f"Stage-B parent input hash drift: {rel}")
    return o


def verify_existing_fold(root: Path, lock: dict, fold: int) -> dict | None:
    p = fold_paths(root, fold)
    if not p["audit"].is_file():
        return None
    a = V.read_json(p["audit"])
    stored = a.get("audit_payload_sha256"); body = dict(a); body.pop("audit_payload_sha256", None)
    if stored != V.canonical_hash(body):
        raise V.V2Error(f"Stage-B fold audit self-hash failure fold={fold}")
    if a.get("status") != "PASS" or a.get("stageB_lock_payload_sha256") != lock.get("lock_payload_sha256"):
        raise V.V2Error(f"Existing Stage-B fold audit provenance failure fold={fold}")
    for rel, h in a.get("artifact_sha256", {}).items():
        if V.sha256_file(V.require(root / rel, rel)) != h:
            raise V.V2Error(f"Stage-B final artifact hash drift: {rel}")
    return a


def run_fold(root: Path, lock: dict, bio, b, ckpt: Path, fold: int) -> dict:
    old = verify_existing_fold(root, lock, fold)
    if old is not None:
        print(f"[seed {SEED} fold {fold}/5] FINAL PASS exists — hash-verified reuse", flush=True)
        return old

    stagea = V.verify_final_fold(root, V.load_v2_lock(root), SEED, fold)
    if stagea is None:
        raise V.V2Error(f"Stage-A fold {fold} missing")
    sap = V.stagea_paths(root, SEED, fold)
    sa_pred = pd.read_csv(sap["pred"])
    sa_ret = pd.read_csv(sap["retrieval"])
    tr, va = V.fold_rows(b, SEED, fold)
    if not np.array_equal(sa_pred.row_index.to_numpy(int), va):
        raise V.V2Error(f"Stage-A prediction row order mismatch fold={fold}")
    if not np.array_equal(sa_ret.query_row_index.to_numpy(int), va):
        raise V.V2Error(f"Stage-A retrieval row order mismatch fold={fold}")
    bpos = _parse_neighbors(sa_ret["positive_neighbor_row_indices"], 16)
    bneg = _parse_neighbors(sa_ret["negative_neighbor_row_indices"], 16)

    mi_seed = V.R1.stable_seed(SEED, fold, 7701)
    prep = V.R1.prepare_retrieval_views(bio, b, tr, va, mi_seed)
    if not np.array_equal(prep.mi_selected_global.astype(int), np.asarray(stagea.get("mi_selected_global", []), int)):
        raise V.V2Error(f"Fold-local MI700 selection drift from Stage A fold={fold}")

    pth = fold_paths(root, fold); pth["dir"].mkdir(parents=True, exist_ok=True)
    cfg = _config_hash(lock["lock_payload_sha256"], fold, tr, va, mi_seed, prep.mi_selected_global, stagea)
    state = _load_state(pth["state"], len(va), cfg)
    model_seed = V.R1.stable_seed(SEED, fold, 9901)  # exact Stage-A local-model seed
    if int(stagea.get("execution", {}).get("model_seed", -1)) != int(model_seed):
        raise V.V2Error("Stage-A model-seed provenance drift")
    model = fn = params = None
    if not np.all(state["done"] == 1):
        model, fn, params = V.make_persistent_local_model(bio, ckpt, model_seed)

    n_chunks = (len(va) + CHUNK_SIZE - 1) // CHUNK_SIZE
    t0 = time.time(); session_saved = 0
    for ci, start in enumerate(range(0, len(va), CHUNK_SIZE), 1):
        end = min(len(va), start + CHUNK_SIZE)
        if np.all(state["done"][start:end] == 1):
            print(f"[seed {SEED} fold {fold}/5 chunk {ci}/{n_chunks}] checkpoint reuse {end-start} queries", flush=True)
            continue
        if np.any(state["done"][start:end] == 1):
            raise V.V2Error("Partial Stage-B chunk completion invariant broken")
        if _STOP:
            raise KeyboardInterrupt

        qrows = va[start:end]
        cprep = V.slice_prepared(prep, start, end)
        geo = natural_and_knn_chunk(cprep, b.y[tr], tr, qrows, bpos[start:end], bneg[start:end])
        xlist, ylist, qlist, positions, fb = build_natural_contexts(
            cprep, b.y[tr], geo["natural_local"], qrows, SEED, fold
        )
        natp = np.full(len(qrows), np.nan, np.float64)
        fallback = fb[:, 0].astype(np.uint8)
        fbp = fb[:, 1].astype(float)
        natp[fallback == 1] = fbp[fallback == 1]
        if len(positions):
            if fn is None:
                raise V.V2Error("Natural TabPFN inference required but model was not initialized")
            pp = V.predict_with_persistent_model(fn, xlist, ylist, qlist, BATCH_SIZE)
            natp[positions] = pp
        if not np.isfinite(natp).all() or np.any((natp < 0) | (natp > 1)):
            raise V.V2Error("Invalid natural-nearest probability")

        state["natural_probability"][start:end] = natp
        state["knn_probability"][start:end] = geo["knn_probability"]
        state["natural_neighbor_global"][start:end] = tr[geo["natural_local"]]
        state["natural_positive_count"][start:end] = geo["natural_positive_count"]
        state["natural_single_class_fallback"][start:end] = fallback
        state["done"][start:end] = 1
        _save_state(pth["state"], state)

        elapsed = time.time() - t0
        completed = int(state["done"].sum())
        session_saved += end - start
        rate = session_saved / elapsed if elapsed > 0 else float("nan")
        rem = (len(va) - completed) / rate / 60 if rate > 0 else float("nan")
        print(
            f"[seed {SEED} fold {fold}/5 chunk {ci}/{n_chunks}] saved {completed}/{len(va)} queries | "
            f"natural single-class fallback {int(state['natural_single_class_fallback'].sum())} | fold ETA ~{rem:.1f} min",
            flush=True,
        )
        if _STOP:
            raise KeyboardInterrupt

    if not np.all(state["done"] == 1):
        raise V.V2Error("Stage-B fold state incomplete")

    y = b.y[va]
    nat = np.asarray(state["natural_probability"], float)
    knn = np.asarray(state["knn_probability"], float)
    rnd = sa_pred.random_balanced_probability.to_numpy(float)
    r1 = sa_pred.r1_balanced_nearest_probability.to_numpy(float)
    mr = bio.metrics(y, rnd, FIXED_THRESHOLD)
    m1 = bio.metrics(y, r1, FIXED_THRESHOLD)
    mn = bio.metrics(y, nat, FIXED_THRESHOLD)
    mk = bio.metrics(y, knn, FIXED_THRESHOLD)
    # Reuse integrity: Stage-B recomputation of the two reused arms must match Stage-A audit.
    for key in ("auprc", "auroc", "mcc", "target_mcc", "sensitivity", "specificity"):
        if not np.isclose(mr[key], stagea["metrics"]["C_BALANCED_RANDOM_0p5"][key], rtol=0, atol=1e-12):
            raise V.V2Error(f"Random Stage-A reuse metric drift: {key}")
        if not np.isclose(m1[key], stagea["metrics"]["R1_BALANCED_NEAREST_0p5"][key], rtol=0, atol=1e-12):
            raise V.V2Error(f"R1 Stage-A reuse metric drift: {key}")

    manifest = b.manifest.set_index("row_index")
    pred = pd.DataFrame({
        "seed": SEED, "outer_fold": fold, "row_index": va.astype(int),
        "row_id": [str(manifest.loc[int(i), "row_id"]) for i in va],
        "label": y.astype(int),
        "random_balanced_probability": rnd,
        "r1_balanced_nearest_tabpfn_probability": r1,
        "natural_nearest_k32_tabpfn_probability": nat,
        "balanced_nearest_weighted_knn_probability": knn,
        "fixed_threshold": FIXED_THRESHOLD,
        "natural_positive_count": state["natural_positive_count"].astype(int),
        "natural_positive_fraction": state["natural_positive_count"].astype(float) / NATURAL_K,
        "natural_single_class_fallback": state["natural_single_class_fallback"].astype(int),
    })
    ret = pd.DataFrame({
        "seed": SEED, "outer_fold": fold, "query_row_index": va.astype(int),
        "query_row_id": [str(manifest.loc[int(i), "row_id"]) for i in va],
        "natural_neighbor_row_indices": ["|".join(map(str, row)) for row in state["natural_neighbor_global"]],
        "natural_positive_count": state["natural_positive_count"].astype(int),
        "natural_negative_count": (NATURAL_K - state["natural_positive_count"]).astype(int),
        "natural_positive_fraction": state["natural_positive_count"].astype(float) / NATURAL_K,
        "natural_single_class_fallback": state["natural_single_class_fallback"].astype(int),
        "balanced_nearest_weighted_knn_probability": knn,
    })
    V.atomic_csv(pth["pred"], pred); V.atomic_csv(pth["retrieval"], ret)
    audit = {
        "stage": STAGE, "version": VERSION, "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stageB_lock_payload_sha256": lock["lock_payload_sha256"],
        "parent_v2_lock_payload_sha256": EXPECTED_PARENT_V2_PAYLOAD,
        "protected_benchmark_accessed": False,
        "seed": SEED, "outer_fold": fold, "train_n": int(len(tr)), "test_n": int(len(va)),
        "mi_seed": int(mi_seed), "mi_selected_global": prep.mi_selected_global.astype(int).tolist(),
        "stageA_fold_audit_payload_sha256": stagea.get("audit_payload_sha256"),
        "execution": {"cpu_threads": CPU_THREADS, "chunk_size": CHUNK_SIZE, "batch_size": BATCH_SIZE, "model_seed": int(model_seed), "model_params": {k: str(v) for k, v in (params or stagea.get("execution", {}).get("model_params", {})).items()} if isinstance((params or stagea.get("execution", {}).get("model_params", {})), dict) else {}},
        "natural_context": {
            "k": NATURAL_K,
            "mean_positive_count": float(np.mean(state["natural_positive_count"])),
            "median_positive_count": float(np.median(state["natural_positive_count"])),
            "zero_positive_queries": int(np.sum(state["natural_positive_count"] == 0)),
            "zero_negative_queries": int(np.sum(state["natural_positive_count"] == NATURAL_K)),
            "single_class_fallback_queries": int(np.sum(state["natural_single_class_fallback"] == 1)),
            "single_class_rule": "empirical class probability; no binary TabPFN call",
        },
        "metrics": {
            "C_BALANCED_RANDOM_0p5": mr,
            "R1_BALANCED_NEAREST_TABPFN_0p5": m1,
            "NATURAL_NEAREST_K32_TABPFN_0p5": mn,
            "BALANCED_NEAREST_WEIGHTED_KNN_0p5": mk,
        },
        "primary_deltas": {
            "auprc_R1_minus_NATURAL": float(m1["auprc"] - mn["auprc"]),
            "auroc_R1_minus_NATURAL": float(m1["auroc"] - mn["auroc"]),
            "auprc_R1_minus_KNN": float(m1["auprc"] - mk["auprc"]),
            "auroc_R1_minus_KNN": float(m1["auroc"] - mk["auroc"]),
        },
        "artifact_sha256": {
            str(pth["pred"].relative_to(root)): V.sha256_file(pth["pred"]),
            str(pth["retrieval"].relative_to(root)): V.sha256_file(pth["retrieval"]),
            str(pth["state"].relative_to(root)): V.sha256_file(pth["state"]),
        },
    }
    audit["audit_payload_sha256"] = V.canonical_hash(audit)
    V.atomic_json(pth["audit"], audit)
    print(
        f"[seed {SEED} fold {fold}/5] PASS | ΔAUPRC R1-NAT={audit['primary_deltas']['auprc_R1_minus_NATURAL']:+.5f} | "
        f"ΔAUPRC R1-kNN={audit['primary_deltas']['auprc_R1_minus_KNN']:+.5f} | "
        f"natural + count mean={audit['natural_context']['mean_positive_count']:.2f}", flush=True
    )
    return audit


def stageb_decision(fdf: pd.DataFrame) -> dict:
    dn_ap = fdf["delta_auprc_R1_minus_NATURAL"].to_numpy(float)
    dn_ro = fdf["delta_auroc_R1_minus_NATURAL"].to_numpy(float)
    dk_ap = fdf["delta_auprc_R1_minus_KNN"].to_numpy(float)
    dk_ro = fdf["delta_auroc_R1_minus_KNN"].to_numpy(float)
    nwin = int(np.sum(dn_ap > 0)); kwin = int(np.sum(dk_ap > 0))
    balance = float(np.mean(dn_ap)) > 0 and float(np.mean(dn_ro)) >= 0 and nwin >= 4
    tabpfn = float(np.mean(dk_ap)) > 0 and float(np.mean(dk_ro)) >= 0 and kwin >= 4
    if balance and tabpfn:
        decision = "CLEAR_PASS_PROCEED_TO_STAGE_C_TABPFN"
    elif balance:
        decision = "BALANCED_RETRIEVAL_EARNED_BUT_TABPFN_NOT_EARNED_REVIEW_SIMPLER_LOCAL"
    else:
        decision = "CLASS_BALANCE_NOT_EARNED_STOP_BEFORE_STAGE_C"
    return {
        "decision": decision,
        "class_balance_earned": bool(balance),
        "tabpfn_earned_over_weighted_knn": bool(tabpfn),
        "mean_delta_auprc_R1_minus_NATURAL": float(np.mean(dn_ap)),
        "mean_delta_auroc_R1_minus_NATURAL": float(np.mean(dn_ro)),
        "R1_AUPRC_wins_vs_NATURAL": nwin,
        "mean_delta_auprc_R1_minus_KNN": float(np.mean(dk_ap)),
        "mean_delta_auroc_R1_minus_KNN": float(np.mean(dk_ro)),
        "R1_AUPRC_wins_vs_KNN": kwin,
        "rule": {
            "class_balance": "mean ΔAUPRC>0, mean ΔAUROC>=0, AUPRC wins >=4/5",
            "tabpfn": "mean ΔAUPRC>0, mean ΔAUROC>=0, AUPRC wins >=4/5",
        },
    }


def aggregate(root: Path, lock: dict, b) -> dict:
    audits = [verify_existing_fold(root, lock, f) for f in range(1, 6)]
    if any(a is None for a in audits):
        raise V.V2Error("Cannot aggregate incomplete Stage-B folds")
    rows, preds, rets = [], [], []
    for a in audits:
        m = a["metrics"]
        r = {"seed": SEED, "outer_fold": int(a["outer_fold"])}
        for arm, prefix in [
            ("C_BALANCED_RANDOM_0p5", "RANDOM"),
            ("R1_BALANCED_NEAREST_TABPFN_0p5", "R1"),
            ("NATURAL_NEAREST_K32_TABPFN_0p5", "NATURAL"),
            ("BALANCED_NEAREST_WEIGHTED_KNN_0p5", "KNN"),
        ]:
            for k, v in m[arm].items(): r[f"{prefix}_{k}"] = v
        r.update(a["primary_deltas"])
        r["natural_mean_positive_count"] = a["natural_context"]["mean_positive_count"]
        r["natural_single_class_fallback_queries"] = a["natural_context"]["single_class_fallback_queries"]
        rows.append(r)
        p = fold_paths(root, int(a["outer_fold"]))
        preds.append(pd.read_csv(p["pred"])); rets.append(pd.read_csv(p["retrieval"]))
    fdf = pd.DataFrame(rows).sort_values("outer_fold")
    allp = pd.concat(preds, ignore_index=True).sort_values("row_index", kind="mergesort").reset_index(drop=True)
    allr = pd.concat(rets, ignore_index=True).sort_values("query_row_index", kind="mergesort").reset_index(drop=True)
    if len(allp) != V.R1.EXPECTED_ROWS or allp.row_index.duplicated().any():
        raise V.V2Error("Stage-B pooled OOF coverage failure")
    if len(allr) != V.R1.EXPECTED_ROWS or allr.query_row_index.duplicated().any():
        raise V.V2Error("Stage-B retrieval coverage failure")

    rep = root / REPORT_DIR; rep.mkdir(parents=True, exist_ok=True)
    V.atomic_csv(rep / "TABLE_RAIC_STAGEB_SEED101_FOLD_METRICS.csv", fdf)
    V.atomic_csv(rep / "RAIC_STAGEB_SEED101_OOF_PREDICTIONS.csv", allp)
    V.atomic_csv(rep / "RAIC_STAGEB_SEED101_RETRIEVAL_DIAGNOSTICS.csv", allr)

    arms = [
        ("Random-balanced 16+16", "RANDOM"),
        ("Natural-nearest k=32 TabPFN", "NATURAL"),
        ("Balanced-nearest 16+16 weighted kNN", "KNN"),
        ("Balanced-nearest 16+16 TabPFN (RAIC)", "R1"),
    ]
    summary = []
    for name, prefix in arms:
        rr = {"Arm": name}
        for metric in ["auprc", "auroc", "mcc", "target_mcc", "sensitivity", "specificity", "balanced_accuracy", "precision"]:
            rr[f"{metric} mean"] = float(fdf[f"{prefix}_{metric}"].mean())
            rr[f"{metric} SD"] = float(fdf[f"{prefix}_{metric}"].std(ddof=1))
        summary.append(rr)
    sdf = pd.DataFrame(summary)
    V.atomic_csv(rep / "TABLE_RAIC_STAGEB_SEED101_Q1_SUMMARY.csv", sdf)
    V.dataframe_to_latex(
        sdf, rep / "TABLE_RAIC_STAGEB_SEED101_Q1_SUMMARY.tex",
        "Development-only Stage-B controls for Seed 101. Values are mean and SD across five paired outer folds. Fixed 0.5 operating-point metrics are secondary; AUPRC and AUROC are the prespecified control metrics.",
        "tab:raic_stageb_seed101",
    )
    comp = pd.DataFrame([{
        "queries": int(len(allr)),
        "natural_positive_count_mean": float(allr.natural_positive_count.mean()),
        "natural_positive_count_median": float(allr.natural_positive_count.median()),
        "natural_positive_fraction_mean": float(allr.natural_positive_fraction.mean()),
        "natural_zero_positive_queries": int(np.sum(allr.natural_positive_count == 0)),
        "natural_one_or_fewer_positive_queries": int(np.sum(allr.natural_positive_count <= 1)),
        "natural_single_class_fallback_queries": int(allr.natural_single_class_fallback.sum()),
    }])
    V.atomic_csv(rep / "TABLE_RAIC_STAGEB_NATURAL_CONTEXT_COMPOSITION.csv", comp)

    decision = stageb_decision(fdf)

    # Q1 figures.
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    V.configure_plot(); y = allp.label.to_numpy(int)
    probs = [
        ("RAIC balanced TabPFN", allp.r1_balanced_nearest_tabpfn_probability.to_numpy(float)),
        ("Natural k=32 TabPFN", allp.natural_nearest_k32_tabpfn_probability.to_numpy(float)),
        ("Balanced weighted kNN", allp.balanced_nearest_weighted_knn_probability.to_numpy(float)),
        ("Random-balanced TabPFN", allp.random_balanced_probability.to_numpy(float)),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 5.7))
    for name, p in probs:
        prec, rec, _ = precision_recall_curve(y, p); ap = average_precision_score(y, p)
        ax.plot(rec, prec, linewidth=1.8, label=f"{name} (AP={ap:.4f})")
    ax.axhline(float(y.mean()), linestyle="--", linewidth=1.0, label=f"Observed prevalence ({y.mean():.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Stage B — Precision–Recall controls (Seed 101 OOF)"); ax.legend(frameon=False); ax.grid(alpha=.2)
    V.save_figure(fig, root / FIG_DIR / "FIG_RAIC_STAGEB_SEED101_PR_CURVES"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 5.7))
    for name, p in probs:
        fpr, tpr, _ = roc_curve(y, p); au = roc_auc_score(y, p)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUROC={au:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, label="Chance")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.set_title("Stage B — ROC controls (Seed 101 OOF)"); ax.legend(frameon=False); ax.grid(alpha=.2)
    V.save_figure(fig, root / FIG_DIR / "FIG_RAIC_STAGEB_SEED101_ROC_CURVES"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 5.3)); x = np.arange(1, 6)
    ax.axhline(0, linewidth=1.0)
    ax.plot(x, fdf.delta_auprc_R1_minus_NATURAL, marker="o", label="ΔAUPRC: RAIC − natural")
    ax.plot(x, fdf.delta_auprc_R1_minus_KNN, marker="s", label="ΔAUPRC: RAIC − weighted kNN")
    ax.plot(x, fdf.delta_auroc_R1_minus_NATURAL, marker="^", label="ΔAUROC: RAIC − natural")
    ax.plot(x, fdf.delta_auroc_R1_minus_KNN, marker="d", label="ΔAUROC: RAIC − weighted kNN")
    ax.set_xticks(x); ax.set_xlabel("Outer fold"); ax.set_ylabel("Paired metric difference"); ax.set_title("Stage B — Paired control deltas"); ax.legend(frameon=False); ax.grid(alpha=.2)
    V.save_figure(fig, root / FIG_DIR / "FIG_RAIC_STAGEB_SEED101_PAIRED_DELTAS"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    counts = allr.natural_positive_count.to_numpy(int)
    ax.hist(counts, bins=np.arange(-0.5, NATURAL_K + 1.5, 1), edgecolor="black", linewidth=.5)
    ax.axvline(16, linestyle="--", linewidth=1.2, label="Balanced RAIC positive count = 16")
    ax.set_xlabel("Positive examples among natural top-32 neighbors"); ax.set_ylabel("Number of held-out queries")
    ax.set_title("Stage B — Natural-neighborhood class composition"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.2)
    V.save_figure(fig, root / FIG_DIR / "FIG_RAIC_STAGEB_NATURAL_CONTEXT_COMPOSITION"); plt.close(fig)

    report = {
        "stage": STAGE, "version": VERSION, "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stageB_lock_payload_sha256": lock["lock_payload_sha256"],
        "parent_v2_lock_payload_sha256": EXPECTED_PARENT_V2_PAYLOAD,
        "protected_benchmark_accessed": False,
        "seed": SEED, "outer_folds": 5, "queries": int(len(allp)),
        "decision": decision,
        "natural_context_composition": comp.iloc[0].to_dict(),
        "pooled_oof_descriptive": {
            name: {"auprc": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p))}
            for name, p in probs
        },
        "note": "Stage-B gate uses paired outer-fold metrics. Pooled OOF curves/metrics are descriptive. No threshold was tuned and no protected data were accessed.",
    }
    report["report_payload_sha256"] = V.canonical_hash(report)
    V.atomic_json(rep / "ATTEMPT5_RAIC_STAGEB_SEED101_REPORT.json", report)
    return report


def pure_self_test() -> None:
    # Rank determinism and weighted-kNN scoring.
    v = np.asarray([.2, .8, .5, .5]); g = np.asarray([4, 3, 2, 1])
    r = _one_based_rank(v, True, g)
    assert sorted(r.tolist()) == [1, 2, 3, 4]
    # Synthetic retrieval views: 6 training rows, 2 queries, two-dimensional MI/ESM.
    prep = V.R1.RetrievalPrepared(
        mi_train=np.asarray([[0,0],[1,0],[0,1],[3,3],[3,2],[2,3]], np.float32),
        mi_query=np.asarray([[.1,.1],[2.8,2.9]], np.float32),
        esm_train=V.R1.l2_normalize(np.asarray([[1,.1],[1,.2],[.9,.1],[.1,1],[.2,1],[.1,.9]], np.float32)),
        esm_query=V.R1.l2_normalize(np.asarray([[1,.1],[.1,1]], np.float32)),
        mi_selected_global=np.asarray([0,1]),
    )
    yt = np.asarray([1,0,0,1,0,0], np.int8); tr = np.arange(6); q = np.asarray([100,101])
    # For unit test use 2+2 balanced neighbors; natural function expects arrays but not fixed 16 counts,
    # so test lower-level ranks/geometry separately.
    md, es = _geometry(prep)
    assert md.shape == (2,6) and es.shape == (2,6) and np.isfinite(md).all()
    # Gate behavior.
    df = pd.DataFrame({
        "delta_auprc_R1_minus_NATURAL": [.1,.1,.1,.1,-.01],
        "delta_auroc_R1_minus_NATURAL": [.02]*5,
        "delta_auprc_R1_minus_KNN": [.03,.02,.01,.04,-.001],
        "delta_auroc_R1_minus_KNN": [.01]*5,
    })
    assert stageb_decision(df)["decision"] == "CLEAR_PASS_PROCEED_TO_STAGE_C_TABPFN"
    df["delta_auprc_R1_minus_KNN"] = [-.01]*5
    assert stageb_decision(df)["decision"] == "BALANCED_RETRIEVAL_EARNED_BUT_TABPFN_NOT_EARNED_REVIEW_SIMPLER_LOCAL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=V.ROOT_DEFAULT)
    ap.add_argument("--cpu-threads", type=int, default=CPU_THREADS)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        V.pure_self_test(); pure_self_test(); print("ATTEMPT5 RAIC V2 STAGEB SELF-TEST: PASS"); return 0
    if int(a.cpu_threads) != CPU_THREADS:
        raise V.V2Error(f"cpu_threads frozen at {CPU_THREADS}")
    root = a.root.expanduser().resolve()
    parent = V.load_v2_lock(root)
    if parent.get("lock_payload_sha256") != EXPECTED_PARENT_V2_PAYLOAD:
        raise V.V2Error("Unexpected parent v2 lock")
    lock = load_stageb_lock(root)
    thermal = V.apply_cpu_guard(CPU_THREADS)
    signal.signal(signal.SIGINT, _request_stop); signal.signal(signal.SIGTERM, _request_stop)
    bio, b, env, ckpt = V.load_project(root)
    print("=" * 100)
    print("RAIC V2 STAGE B — Seed 101, 5 outer folds")
    print(f"CPU guard: {thermal}")
    print("Reuse: Stage-A RANDOM + balanced RAIC TabPFN are hash-verified and NOT recomputed.")
    print("New GPU work: natural-nearest k=32 TabPFN only. Weighted kNN is computed from the saved balanced neighbors.")
    print("Pause/resume: Ctrl+C is safe; completed chunks/folds are reused. No threshold tuning. No protected data.")
    try:
        with threadpool_limits(limits=CPU_THREADS):
            for fold in range(1, 6):
                run_fold(root, lock, bio, b, ckpt, fold)
        report = aggregate(root, lock, b)
    except KeyboardInterrupt:
        print("\nRAIC V2 STAGE B PAUSED SAFELY. Re-run the identical command to resume from the last completed chunk.", flush=True)
        return 130
    print("=" * 100)
    print("ATTEMPT5 RAIC V2 STAGE B: PASS")
    d = report["decision"]
    print("DECISION:", d["decision"])
    print("mean ΔAUPRC RAIC-NATURAL:", d["mean_delta_auprc_R1_minus_NATURAL"])
    print("mean ΔAUROC RAIC-NATURAL:", d["mean_delta_auroc_R1_minus_NATURAL"])
    print("RAIC AUPRC wins vs NATURAL:", d["R1_AUPRC_wins_vs_NATURAL"], "/ 5")
    print("mean ΔAUPRC RAIC-kNN:", d["mean_delta_auprc_R1_minus_KNN"])
    print("mean ΔAUROC RAIC-kNN:", d["mean_delta_auroc_R1_minus_KNN"])
    print("RAIC AUPRC wins vs kNN:", d["R1_AUPRC_wins_vs_KNN"], "/ 5")
    print("STOP HERE. Review Stage-B outputs before any Stage-C code/run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
