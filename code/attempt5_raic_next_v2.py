#!/usr/bin/env python3
"""BioB3P-Trust RAIC v2 next-stage common utilities.

Development-only post-protected branch. This module deliberately reuses only
verified primitives from the hotfixed v1 RAIC common and the authoritative
BioFusion common. It does NOT call the superseded v1 full nested runner.
"""
from __future__ import annotations

import hashlib, json, math, os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import attempt5_raic_common_v1 as R1

STAGE = "attempt5_raic_v2"
VERSION = "2.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

PARENT_LOCK_REL = Path("locks/attempt5_raic_balanced_retrieval_v1/ATTEMPT5_RAIC_PROTOCOL_LOCK_v1.0.json")
PARENT_AMEND_REL = Path("locks/attempt5_raic_balanced_retrieval_v1/ATTEMPT5_RAIC_TECHNICAL_AMENDMENT_v1.0.1.json")
PARENT_CANARY_REL = Path("audits/attempt5_raic_balanced_retrieval_v1/ATTEMPT5_RAIC_RUNTIME_CANARY_v1.0.json")
V2_LOCK_REL = Path("locks/attempt5_raic_v2/ATTEMPT5_RAIC_V2_PROTOCOL_LOCK_v2.0.json")

EXPECTED_PARENT_LOCK_PAYLOAD = "3814dcee7cbb1d4931ba71b110e27cf234963d97832130924caefb868d4c97ef"
EXPECTED_PARENT_AMEND_PAYLOAD = "971614f4737a2e752749e91d1cdb81ae2999f9efa397a5183e96e76d270741ea"
EXPECTED_R1_COMMON_SHA = "e8e03ce7bdc0ece2662b191f1a46edb34edabeb667002f96b0bc9f204e6a6bf5"
EXPECTED_BIO_COMMON_SHA = "0b86bcd43662351cfa940f47ca1ffce6107239772d0b560e014ef49ef144d566"

STAGE0_RESULT_DIR = Path("results/attempt5_raic_v2_stage0")
STAGE0_REPORT_DIR = Path("reports/attempt5_raic_v2_stage0")
STAGEA_RESULT_DIR = Path("results/attempt5_raic_v2_stageA")
STAGEA_REPORT_DIR = Path("reports/attempt5_raic_v2_stageA")
STAGEA_FIG_DIR = STAGEA_REPORT_DIR / "figures"
STAGE0_FIG_DIR = STAGE0_REPORT_DIR / "figures"

SCIENTIFIC_BATCH_SIZE = 64
STAGEA_CHUNK_SIZE = 128
CPU_THREADS = 8
K_PER_CLASS = 16
SEED_PRIMARY = 101
SEED_BORDERLINE_CONFIRM = 202
FIXED_LOCAL_THRESHOLD = 0.5

STAT_COLUMNS = [
    "mi_positive_mean_distance", "mi_negative_mean_distance",
    "mi_positive_nearest_distance", "mi_negative_nearest_distance",
    "mi_positive_kth_distance", "mi_negative_kth_distance",
    "mi_support_margin",
    "esm_positive_mean_similarity", "esm_negative_mean_similarity",
    "esm_positive_nearest_similarity", "esm_negative_nearest_similarity",
    "esm_positive_kth_similarity", "esm_negative_kth_similarity",
    "esm_support_margin",
    "positive_view_topk_jaccard", "negative_view_topk_jaccard",
    "view_direction_agreement",
]

class V2Error(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(o: Any) -> str:
    raw = json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def require(p: Path, label: str = "file") -> Path:
    if not p.is_file():
        raise FileNotFoundError(f"Missing {label}: {p}")
    return p


def read_json(p: Path) -> dict:
    return json.loads(require(p).read_text())


def atomic_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    if p.exists() and p.read_text() == raw:
        return
    if p.exists():
        raise V2Error(f"Refusing to overwrite non-identical final artifact: {p}")
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw)
    os.replace(tmp, p)


def atomic_csv(p: Path, df: pd.DataFrame) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = df.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    if p.exists() and p.read_text() == raw:
        return
    if p.exists():
        raise V2Error(f"Refusing to overwrite non-identical final artifact: {p}")
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw)
    os.replace(tmp, p)


def mutable_npz(p: Path, **arrays) -> None:
    """Atomic mutable checkpoint. Unlike final evidence, this may be replaced."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, p)


def index_hash(x: np.ndarray) -> str:
    return hashlib.sha256(("\n".join(map(str, np.asarray(x, int).tolist())) + "\n").encode()).hexdigest()


def verify_self_hashed_json(p: Path, hash_key: str, expected: str | None = None) -> dict:
    o = read_json(p)
    stored = o.get(hash_key)
    body = dict(o); body.pop(hash_key, None)
    if stored != canonical_hash(body):
        raise V2Error(f"Self-hash failure: {p}")
    if expected is not None and stored != expected:
        raise V2Error(f"Unexpected payload hash for {p}: {stored}")
    return o


def verify_parent_chain(root: Path) -> dict:
    lockp = require(root / PARENT_LOCK_REL, "v1 RAIC protocol lock")
    amp = require(root / PARENT_AMEND_REL, "v1.0.1 technical amendment")
    canp = require(root / PARENT_CANARY_REL, "passed runtime canary")

    lock = verify_self_hashed_json(lockp, "lock_payload_sha256", EXPECTED_PARENT_LOCK_PAYLOAD)
    am = verify_self_hashed_json(amp, "amendment_payload_sha256", EXPECTED_PARENT_AMEND_PAYLOAD)
    if am.get("parent_protocol_lock_payload_sha256") != EXPECTED_PARENT_LOCK_PAYLOAD:
        raise V2Error("Technical amendment is not bound to expected parent lock")
    if am.get("scientific_change") is not False or am.get("predictive_performance_seen_before_amendment") is not False:
        raise V2Error("Parent technical amendment chronology/scientific-change guard failed")

    can = read_json(canp)
    if can.get("status") != "PASS" or can.get("equivalence_gate_pass") is not True:
        raise V2Error("Runtime canary is not PASS")
    if can.get("scientific_performance_evaluated") is not False:
        raise V2Error("Runtime canary unexpectedly contains scientific performance")
    if can.get("technical_amendment_payload_sha256") not in (None, EXPECTED_PARENT_AMEND_PAYLOAD):
        raise V2Error("Canary amendment binding drift")

    r1_common = require(root / "code/attempt5_raic_common_v1.py")
    bio_common = require(root / "code/attempt5_biofusion_common_v1_2.py")
    if sha256_file(r1_common) != EXPECTED_R1_COMMON_SHA:
        raise V2Error("Hotfixed RAIC common SHA drift")
    if sha256_file(bio_common) != EXPECTED_BIO_COMMON_SHA:
        raise V2Error("Authoritative BioFusion common SHA drift")

    # Critical chronology guard: v2 may supersede the heavy v1 execution route
    # only before any finalized predictive fold/report exists.
    old_res = root / "results/attempt5_raic_balanced_retrieval_v1/crossfitted"
    finalized = list(old_res.rglob("RAIC_FOLD_AUDIT.json")) if old_res.exists() else []
    old_gate = root / "reports/attempt5_raic_balanced_retrieval_v1/ATTEMPT5_RAIC_SEED101_GATE_v1.0.json"
    if finalized or old_gate.exists():
        raise V2Error(
            "Refusing v2 supersession because finalized v1 predictive evidence exists: "
            f"fold_audits={len(finalized)}, seed101_gate={old_gate.exists()}"
        )
    return {
        "parent_lock_file_sha256": sha256_file(lockp),
        "parent_lock_payload_sha256": EXPECTED_PARENT_LOCK_PAYLOAD,
        "parent_amendment_file_sha256": sha256_file(amp),
        "parent_amendment_payload_sha256": EXPECTED_PARENT_AMEND_PAYLOAD,
        "passed_canary_file_sha256": sha256_file(canp),
        "passed_canary": can,
    }


def load_v2_lock(root: Path) -> dict:
    p = require(root / V2_LOCK_REL, "RAIC v2 lock")
    o = verify_self_hashed_json(p, "lock_payload_sha256")
    if o.get("status") != "RAIC_V2_PROTOCOL_LOCKED_DEVELOPMENT_ONLY":
        raise V2Error("RAIC v2 lock status drift")
    if o.get("protected_benchmark_accessed") is not False:
        raise V2Error("RAIC v2 lock violates protected-data boundary")
    if o.get("version") != VERSION or o.get("stage") != STAGE:
        raise V2Error("RAIC v2 lock stage/version drift")
    sa = o.get("stageA", {})
    if sa.get("primary_seed") != SEED_PRIMARY or sa.get("borderline_confirmation_seed") != SEED_BORDERLINE_CONFIRM:
        raise V2Error("RAIC v2 Stage-A seed policy drift")
    lc = sa.get("local_context", {})
    if lc.get("positive") != K_PER_CLASS or lc.get("negative") != K_PER_CLASS or lc.get("total") != 2*K_PER_CLASS:
        raise V2Error("RAIC v2 local-context policy drift")
    tg = o.get("execution_thermal_guard", {})
    if tg.get("cpu_threads") != CPU_THREADS or tg.get("stageA_chunk_size") != STAGEA_CHUNK_SIZE:
        raise V2Error("RAIC v2 execution guard drift")
    tp = o.get("tabpfn", {})
    if tp.get("scientific_batch_size") != SCIENTIFIC_BATCH_SIZE or tp.get("model_version") != "V2.6":
        raise V2Error("RAIC v2 TabPFN execution drift")
    for rel, want in o.get("code_sha256", {}).items():
        if sha256_file(require(root / rel, rel)) != want:
            raise V2Error(f"RAIC v2 code drift: {rel}")
    for rel, want in o.get("dependency_sha256", {}).items():
        if sha256_file(require(root / rel, rel)) != want:
            raise V2Error(f"RAIC v2 dependency drift: {rel}")
    for rel, want in o.get("parent_artifact_sha256", {}).items():
        if sha256_file(require(root / rel, rel)) != want:
            raise V2Error(f"RAIC v2 parent artifact drift: {rel}")
    return o


def load_project(root: Path):
    # R1.load_bio performs dataset, environment, checkpoint, D1 and manifest guards.
    bio, bundle, env, ckpt = R1.load_bio(root)
    if len(bundle.y) != R1.EXPECTED_ROWS or int(bundle.y.sum()) != R1.EXPECTED_POS:
        raise V2Error("Development universe drift")
    return bio, bundle, env, ckpt


def apply_cpu_guard(cpu_threads: int = CPU_THREADS) -> dict:
    """Best-effort execution-only thermal guard; does not alter scientific logic."""
    if int(cpu_threads) != CPU_THREADS:
        raise V2Error(f"This package freezes cpu_threads={CPU_THREADS} for reproducible execution")
    info = {"requested_cpu_threads": int(cpu_threads), "affinity_applied": False}
    try:
        allowed = sorted(os.sched_getaffinity(0))
        chosen = set(allowed[:cpu_threads])
        if len(chosen) < cpu_threads:
            raise V2Error(f"Only {len(chosen)} CPUs available; expected at least {cpu_threads}")
        os.sched_setaffinity(0, chosen)
        info["affinity_applied"] = True
        info["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    except AttributeError:
        info["cpu_affinity"] = "UNAVAILABLE_ON_PLATFORM"
    return info


def fold_rows(bundle, seed: int, fold: int):
    return R1.fold_indices(bundle, seed, fold)


def global_t4_outer(bundle, seed: int, fold: int, va: np.ndarray) -> np.ndarray:
    g = bundle.t4_oof[(bundle.t4_oof.seed.astype(int) == int(seed)) &
                      (bundle.t4_oof.outer_fold.astype(int) == int(fold))].set_index("row_index")
    if len(g) != len(va):
        raise V2Error(f"T4 outer rows mismatch seed={seed} fold={fold}")
    p = np.asarray([g.loc[int(i), "probability"] for i in va], float)
    if not np.isfinite(p).all():
        raise V2Error("Nonfinite T4 probabilities")
    return p


def d1_threshold(bundle, seed: int, fold: int) -> float:
    r = bundle.phase1_paired[(bundle.phase1_paired.seed.astype(int) == int(seed)) &
                             (bundle.phase1_paired.outer_fold.astype(int) == int(fold))]
    if len(r) != 1:
        raise V2Error("D1 threshold lookup failure")
    return float(r.iloc[0]["D1_threshold"])


def distpfn_official(p_positive: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    # Official DistPFN repository recipe (binary specialization):
    # P_test_avg = y_prob.mean(axis=0)
    # y_prior_train = bincount(y_train)/len(y_train)
    # adjusted = (y_prob * P_test_avg)/(y_prior_train+1e-8)
    # normalize rows.
    return R1.distpfn_binary_official(p_positive, y_train)


def fixed_metrics(bio, y: np.ndarray, p: np.ndarray, threshold: float = FIXED_LOCAL_THRESHOLD) -> dict:
    return bio.metrics(np.asarray(y, np.int8), np.asarray(p, float), float(threshold))


def fold_dir(root: Path, seed: int, fold: int) -> Path:
    return root / STAGEA_RESULT_DIR / f"seed_{seed:04d}" / f"fold_{fold:02d}"


def stagea_paths(root: Path, seed: int, fold: int) -> dict[str, Path]:
    d = fold_dir(root, seed, fold)
    return {
        "dir": d,
        "state": d / "STAGEA_RESUME_STATE.npz",
        "pred": d / "RAIC_STAGEA_FOLD_PREDICTIONS.csv",
        "retrieval": d / "RAIC_STAGEA_FOLD_RETRIEVAL.csv",
        "audit": d / "RAIC_STAGEA_FOLD_FINAL.json",
    }


def state_config_hash(lock_sha: str, seed: int, fold: int, tr: np.ndarray, va: np.ndarray, mi_seed: int, selected: np.ndarray) -> str:
    return canonical_hash({
        "lock": lock_sha, "seed": int(seed), "fold": int(fold),
        "train_hash": index_hash(tr), "val_hash": index_hash(va),
        "mi_seed": int(mi_seed), "mi_selected_hash": index_hash(np.asarray(selected, int)),
        "k": K_PER_CLASS, "batch_size": SCIENTIFIC_BATCH_SIZE,
        "chunk_size": STAGEA_CHUNK_SIZE, "fixed_threshold": FIXED_LOCAL_THRESHOLD,
    })


def empty_state(n: int, config_hash: str) -> dict[str, np.ndarray]:
    return {
        "config_hash": np.asarray([config_hash]),
        "done": np.zeros(n, np.uint8),
        "r1_probability": np.full(n, np.nan, np.float64),
        "random_probability": np.full(n, np.nan, np.float64),
        "positive_neighbor_global": np.full((n, K_PER_CLASS), -1, np.int32),
        "negative_neighbor_global": np.full((n, K_PER_CLASS), -1, np.int32),
        "random_positive_global": np.full((n, K_PER_CLASS), -1, np.int32),
        "random_negative_global": np.full((n, K_PER_CLASS), -1, np.int32),
        "stats": np.full((n, len(STAT_COLUMNS)), np.nan, np.float64),
    }


def load_or_init_state(p: Path, n: int, config_hash: str) -> dict[str, np.ndarray]:
    if not p.is_file():
        return empty_state(n, config_hash)
    with np.load(p, allow_pickle=False) as z:
        s = {k: np.asarray(z[k]) for k in z.files}
    if str(s.get("config_hash", np.asarray([""]))[0]) != config_hash:
        raise V2Error(f"Resume-state config hash mismatch: {p}")
    want_shapes = {
        "done": (n,), "r1_probability": (n,), "random_probability": (n,),
        "positive_neighbor_global": (n, K_PER_CLASS),
        "negative_neighbor_global": (n, K_PER_CLASS),
        "random_positive_global": (n, K_PER_CLASS),
        "random_negative_global": (n, K_PER_CLASS),
        "stats": (n, len(STAT_COLUMNS)),
    }
    for k, sh in want_shapes.items():
        if k not in s or s[k].shape != sh:
            raise V2Error(f"Resume-state shape drift: {k} {s.get(k, np.empty(0)).shape} != {sh}")
    done = s["done"].astype(bool)
    if done.any():
        if not np.isfinite(s["r1_probability"][done]).all() or not np.isfinite(s["random_probability"][done]).all():
            raise V2Error("Completed resume rows contain nonfinite probabilities")
        if (s["positive_neighbor_global"][done] < 0).any() or (s["negative_neighbor_global"][done] < 0).any():
            raise V2Error("Completed resume rows missing neighbors")
    return s


def save_state(p: Path, s: dict[str, np.ndarray]) -> None:
    mutable_npz(p, **s)


def slice_prepared(prep: R1.RetrievalPrepared, start: int, end: int) -> R1.RetrievalPrepared:
    return R1.RetrievalPrepared(
        mi_train=prep.mi_train,
        mi_query=prep.mi_query[start:end],
        esm_train=prep.esm_train,
        esm_query=prep.esm_query[start:end],
        mi_selected_global=prep.mi_selected_global,
    )


def make_persistent_local_model(bio, ckpt: Path, model_seed: int):
    bio.seed_all(int(model_seed))
    model, params = bio.build_tabpfn(ckpt, int(model_seed))
    fn = getattr(model, "predict_proba_batched", None)
    if fn is None:
        raise V2Error("Installed TabPFN lacks predict_proba_batched")
    return model, fn, params


def predict_with_persistent_model(fn, xlist, ylist, qlist, batch_size: int = SCIENTIFIC_BATCH_SIZE) -> np.ndarray:
    if not (len(xlist) == len(ylist) == len(qlist)) or not xlist:
        raise V2Error("Invalid local context lists")
    out = []
    for i in range(0, len(xlist), batch_size):
        with R1.suppress_known_tabpfn_futurewarning():
            arr = np.asarray(fn(xlist[i:i+batch_size], ylist[i:i+batch_size], qlist[i:i+batch_size]), float)
        if arr.ndim != 3 or arr.shape[1:] != (1, 2):
            raise V2Error(f"Unexpected predict_proba_batched shape: {arr.shape}")
        out.append(arr[:, 0, 1])
    p = np.concatenate(out)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise V2Error("Invalid local probabilities")
    return p


def verify_final_fold(root: Path, lock: dict, seed: int, fold: int) -> dict | None:
    p = stagea_paths(root, seed, fold)
    if not p["audit"].is_file():
        return None
    a = read_json(p["audit"])
    if a.get("status") != "PASS" or a.get("v2_lock_payload_sha256") != lock.get("lock_payload_sha256"):
        raise V2Error(f"Existing final fold audit invalid seed={seed} fold={fold}")
    for rel, h in a.get("artifact_sha256", {}).items():
        if sha256_file(require(root / rel, rel)) != h:
            raise V2Error(f"Final fold artifact hash drift: {rel}")
    return a


def gate_decision(fold_df: pd.DataFrame) -> dict:
    if len(fold_df) != 5:
        raise V2Error("Stage-A gate requires exactly five outer folds")
    da = fold_df["delta_auprc_R1_minus_RANDOM"].to_numpy(float)
    dr = fold_df["delta_auroc_R1_minus_RANDOM"].to_numpy(float)
    auprc_wins = int(np.sum(da > 0)); auprc_losses = int(np.sum(da < 0))
    mean_da = float(np.mean(da)); mean_dr = float(np.mean(dr))
    if mean_da > 0 and mean_dr > 0 and auprc_wins >= 4:
        decision = "CLEAR_PASS_PROCEED_TO_STAGE_B"
    elif (mean_da <= 0 and mean_dr <= 0) or auprc_losses >= 4:
        decision = "CLEAR_FAIL_STOP_RAIC"
    else:
        decision = "BORDERLINE_RUN_SEED202_CONFIRMATION_ONLY"
    return {
        "decision": decision,
        "mean_delta_auprc_R1_minus_RANDOM": mean_da,
        "mean_delta_auroc_R1_minus_RANDOM": mean_dr,
        "auprc_fold_wins": auprc_wins,
        "auprc_fold_losses": auprc_losses,
        "rule": {
            "clear_pass": "mean ΔAUPRC>0 AND mean ΔAUROC>0 AND AUPRC wins >=4/5 folds",
            "clear_fail": "both mean ranking deltas <=0 OR Random wins AUPRC >=4/5 folds",
            "borderline": "otherwise run Seed 202 once; no other redesign/tuning",
        },
    }


def configure_plot():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.labelsize": 13, "axes.labelweight": "bold",
        "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.fontsize": 10, "savefig.dpi": 600,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.use": True,
    })


def save_figure(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")


def dataframe_to_latex(df: pd.DataFrame, p: Path, caption: str, label: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tex = df.to_latex(index=False, escape=True, float_format=lambda x: f"{x:.4f}", caption=caption, label=label)
    p.write_text(tex)


def pure_self_test() -> None:
    # DistPFN shape/range + monotonic ranking test.
    p = np.asarray([0.05, 0.2, 0.7, 0.9], float)
    y = np.asarray([0, 0, 0, 1, 0, 1, 0, 0, 0, 0], int)
    q = distpfn_official(p, y)
    assert q.shape == p.shape and np.isfinite(q).all() and np.all((q > 0) & (q < 1))
    assert np.array_equal(np.argsort(p, kind="mergesort"), np.argsort(q, kind="mergesort"))
    # State roundtrip assumptions.
    s = empty_state(7, "abc")
    assert s["stats"].shape == (7, len(STAT_COLUMNS)) and s["done"].sum() == 0
    # Gate rules.
    d = pd.DataFrame({"delta_auprc_R1_minus_RANDOM":[.01]*4+[-.001], "delta_auroc_R1_minus_RANDOM":[.002]*5})
    assert gate_decision(d)["decision"] == "CLEAR_PASS_PROCEED_TO_STAGE_B"
