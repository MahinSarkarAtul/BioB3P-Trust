#!/usr/bin/env python3
from __future__ import annotations

"""BioB3P-Trust XAI v1.1.10 final streamlined primary-execution support layer.

This additive layer is bound to the already-PASS v1.1.7.1 fixed-context
bridge and literature/protocol lock.  It does not alter the frozen predictor,
MI700 selection, D1 threshold, calibration, XAI cohorts, feature-family
partition, explanation estimands, or protected-data role.

The v1.1.10 change is a runtime-only streamlining amendment made after a safe stop of the first v1.1.9 audit fold and before any scientific-value analysis. Core estimands are unchanged; expensive replication is prospectively reduced based only on runtime/checkpoint metadata:
  * all 25 outer folds retain the full core cross-fitted attribution stack;
  * centered quantitative faithfulness remains on fold 1 of all five frozen seeds;
  * donor robustness and family permutation-Shapley become targeted secondary audits on seed101/fold1 only;
  * family permutation-Shapley uses 16 antithetic paths with 8-vs-16 convergence;
  * use the locked COMPACT_FIXED_CONTEXT_ELIGIBLE route;
  * method/submethod-level immutable checkpoints with hash verification;
  * Ctrl+C/SIGTERM graceful stop after the current atomic sub-block;
  * power-loss recovery by exact-command rerun;
  * historical low-memory execution is used directly: the first real v1.1.9
    audit fold had already shown that neither acceleration candidate passed
    the strict predeclared numerical bridge, so v1.1.10 does not re-probe them;
  * versioned primary result/report paths that cannot collide with older runs.
"""

import importlib.metadata as md
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import attempt5_xai_common_v1_1_6_1 as B
from attempt5_xai_common_v1_1_6_1 import *  # noqa: F401,F403 - frozen definitions

VERSION = "1.1.10"
RUN_STAGE = "ATTEMPT5_XAI_PRIMARY_CROSSFITTED_v1.1.10"

# Exact PASS evidence supplied by the user's real project on 2026-09-02.
FIXED_CONTEXT_DIAG_REL = Path(
    "audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FIXED_CONTEXT_BRIDGE_DIAGNOSTIC_v1.1.7.1.json"
)
LITERATURE_PROTOCOL_LOCK_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_LITERATURE_PROTOCOL_LOCK_v1.1.7.1.json"
)
EXPECTED_FIXED_CONTEXT_DIAG_PAYLOAD = "602bb7e2468377a96fb85f2c83933d73695e47c32882d005dd1e5f654e80d82d"
EXPECTED_LITERATURE_PROTOCOL_LOCK_PAYLOAD = "46c33c4801e9d67e6b39801404c340a6bf12e85a8c65e2d1a75ea7bc4620765f"
EXPECTED_RUNTIME_AMENDMENT_PAYLOAD = "8cbd10d6eff8fca067db90dda24f3994897bc0f360ac00d302318c20fc044dc0"
EXPECTED_EXECUTION_ROUTE = "COMPACT_FIXED_CONTEXT_ELIGIBLE"

STREAMLINE_AMENDMENT_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_RUNTIME_SCOPE_AMENDMENT_v1.1.10.json"
)
PARENT_V119_EFFICIENCY_AMENDMENT_PAYLOAD = "cebd0bc6e8cfac861a88a0eeee48eed25a981bc52fad546997da2fa1328ed29c"
FAITH_AUDIT_FOLD = 1
FAITH_AUDIT_SEEDS = (101, 202, 303, 404, 505)
TARGETED_AUDIT_SEED = 101
TARGETED_AUDIT_FOLD = 1
DONOR_FAITH_REPS = (1,)
SHAPLEY_PATHS = 16
SHAPLEY_HALF_PATHS = 8

def is_faith_audit_fold(seed: int, fold: int) -> bool:
    return int(seed) in FAITH_AUDIT_SEEDS and int(fold) == FAITH_AUDIT_FOLD

def is_targeted_donor_fold(seed: int, fold: int) -> bool:
    return int(seed) == TARGETED_AUDIT_SEED and int(fold) == TARGETED_AUDIT_FOLD

def is_targeted_shapley_fold(seed: int, fold: int) -> bool:
    return int(seed) == TARGETED_AUDIT_SEED and int(fold) == TARGETED_AUDIT_FOLD

def load_streamline_amendment(root: Path) -> dict[str, Any]:
    p = require(root / STREAMLINE_AMENDMENT_REL, "v1.1.10 runtime-scope amendment")
    obj = read_json(p)
    verify_self_hash(obj, "amendment_payload_sha256")
    if obj.get("status") != "PASS":
        raise XAIError("v1.1.10 runtime-scope amendment is not PASS")
    if obj.get("parent_literature_protocol_lock_payload_sha256") != EXPECTED_LITERATURE_PROTOCOL_LOCK_PAYLOAD:
        raise XAIError("v1.1.10 amendment/protocol binding drift")
    if obj.get("parent_v1_1_9_efficiency_amendment_payload_sha256") != PARENT_V119_EFFICIENCY_AMENDMENT_PAYLOAD:
        raise XAIError("v1.1.10 amendment/v1.1.9 efficiency binding drift")
    if obj.get("scope_decision_uses_scientific_values") is not False:
        raise XAIError("v1.1.10 amendment must be runtime-metadata-only")
    if obj.get("predictor_changed") is not False or obj.get("threshold_changed") is not False or obj.get("calibration_changed") is not False:
        raise XAIError("v1.1.10 amendment indicates forbidden predictor/decision changes")
    if obj.get("protected_benchmark_accessed") is not False:
        raise XAIError("v1.1.10 amendment indicates protected access")
    if obj.get("execution_policy") != "HISTORICAL_LOW_MEMORY_AUTHORITY_DIRECT; acceleration re-probing disabled after first real fold failed the strict bridge":
        raise XAIError("v1.1.10 execution policy drift")
    alloc=obj.get("allocation",{})
    if alloc.get("core_25_fold") != "baseline + 12-family attribution + exact RichRep/ESM2 two-player Shapley on all 25 folds":
        raise XAIError("v1.1.10 core allocation drift")
    if alloc.get("faithfulness_5_seed") != "7 centered strategies on outer fold 1 of all 5 frozen seeds":
        raise XAIError("v1.1.10 faithfulness allocation drift")
    if alloc.get("donor_targeted") != "4 donor single-family reps + donor-faithfulness rep 1 (MoDSF/Random/LRF) on seed 101 fold 1 only":
        raise XAIError("v1.1.10 donor allocation drift")
    if alloc.get("family_shapley_targeted") != "16 antithetic shared-coalition paths with 8-vs-16 convergence on seed 101 fold 1 only":
        raise XAIError("v1.1.10 Shapley allocation drift")
    return obj

# Retained bridge constants/helpers document the already-used v1.1.9
# acceleration eligibility contract. v1.1.10 does NOT call them during
# scientific execution; the historical low-memory model is used directly.
ACCELERATION_PROB_TOL = 1e-6
ACCELERATION_EFFECT_TOL = 1e-6
ACCELERATION_EFFECT_SPEARMAN_MIN = 0.999999

PRIMARY_V110_REL = RESULT_REL / "primary_crossfitted_v1_1_10"
PRIMARY_FOLD_V110_REL = PRIMARY_V110_REL / "folds"
PRIMARY_RUN_COMPLETE_REL = PRIMARY_V110_REL / "ATTEMPT5_XAI_PRIMARY_RUN_COMPLETE_v1.1.10.json"
PRIMARY_AGG_REL = PRIMARY_V110_REL / "aggregate"
REPORT_V110_REL = REPORT_REL / "primary_q1_v1_1_10"
REPORT_SOURCE_REL = REPORT_V110_REL / "source_data"
REPORT_TABLE_REL = REPORT_V110_REL / "tables"
REPORT_FIG_REL = REPORT_V110_REL / "figures"
PRIMARY_Q1_V110_REL = REPORT_V110_REL / "ATTEMPT5_XAI_PRIMARY_Q1_CLOSURE_v1.1.10.json"
PRIMARY_FREEZE_V110_REL = Path(
    f"locks/{P.STAGE}/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.10.json"
)
PRIMARY_EVIDENCE_PACK_V110_REL = Path("evidence/attempt5_xai_primary_v1_1_10")

# Aggregate output names used by analysis.
PRIMARY_ATTR_V110_REL = PRIMARY_AGG_REL / "XAI_FAMILY_ATTRIBUTIONS_OOF.csv"
PRIMARY_SUPER_V110_REL = PRIMARY_AGG_REL / "XAI_SUPERGROUP_EXACT_SHAPLEY_OOF.csv"
PRIMARY_FAITH_V110_REL = PRIMARY_AGG_REL / "XAI_CENTERED_FAITHFULNESS_OOF.csv"
PRIMARY_DONOR_V110_REL = PRIMARY_AGG_REL / "XAI_DONOR_SINGLE_GROUP_OOF.csv"
PRIMARY_DONOR_FAITH_V110_REL = PRIMARY_AGG_REL / "XAI_DONOR_FAITHFULNESS_OOF.csv"
PRIMARY_SHAP_V110_REL = PRIMARY_AGG_REL / "XAI_PERMUTATION_SHAPLEY_OOF.csv"
PRIMARY_BASELINE_V110_REL = PRIMARY_AGG_REL / "XAI_FIXED_CONTEXT_BASELINES_OOF.csv"


def load_fixed_context_diagnostic(root: Path) -> dict[str, Any]:
    p = require(root / FIXED_CONTEXT_DIAG_REL, "v1.1.7.1 fixed-context diagnostic")
    obj = read_json(p)
    verify_self_hash(obj, "diagnostic_payload_sha256")
    if obj.get("diagnostic_payload_sha256") != EXPECTED_FIXED_CONTEXT_DIAG_PAYLOAD:
        raise XAIError("Fixed-context diagnostic payload differs from the reviewed PASS artifact")
    if obj.get("status") != "PASS" or obj.get("classification") != EXPECTED_EXECUTION_ROUTE:
        raise XAIError("Fixed-context diagnostic did not lock COMPACT_FIXED_CONTEXT_ELIGIBLE")
    if obj.get("scientific_xai_outputs_written") is not False or obj.get("protected_benchmark_accessed") is not False:
        raise XAIError("Fixed-context diagnostic safety flags invalid")
    ec = obj.get("execution_contract", {})
    if ec.get("compact_context_eligible") is not True:
        raise XAIError("Fixed-context execution contract does not permit compact context")
    if ec.get("compact_context_probability_invariance_required") is not False:
        raise XAIError("Unexpected compact-context probability-invariance policy")
    if ec.get("compact_context_exact_d1_decision_concordance_required") is not True:
        raise XAIError("Exact D1 concordance requirement missing from fixed-context contract")
    return obj


def load_literature_protocol_lock(root: Path) -> dict[str, Any]:
    p = require(root / LITERATURE_PROTOCOL_LOCK_REL, "v1.1.7.1 literature/protocol lock")
    obj = read_json(p)
    verify_self_hash(obj, "protocol_lock_payload_sha256")
    if obj.get("protocol_lock_payload_sha256") != EXPECTED_LITERATURE_PROTOCOL_LOCK_PAYLOAD:
        raise XAIError("Literature/protocol lock payload differs from the reviewed PASS artifact")
    if obj.get("status") != "PASS":
        raise XAIError("Literature/protocol lock is not PASS")
    if obj.get("fixed_context_diagnostic_payload_sha256") != EXPECTED_FIXED_CONTEXT_DIAG_PAYLOAD:
        raise XAIError("Protocol lock is not bound to the reviewed fixed-context diagnostic")
    if obj.get("parent_amendment_payload_sha256") != EXPECTED_RUNTIME_AMENDMENT_PAYLOAD:
        raise XAIError("Protocol lock runtime-amendment binding drift")
    if obj.get("scientific_xai_results_generated") is not False:
        raise XAIError("Protocol lock was not created pre-result")
    if obj.get("protected_benchmark_accessed") is not False:
        raise XAIError("Protocol lock indicates protected access")
    if obj.get("predictor_changed") or obj.get("threshold_changed") or obj.get("calibration_changed"):
        raise XAIError("Protocol lock indicates forbidden predictor/decision changes")
    diag = load_fixed_context_diagnostic(root)
    if obj.get("primary_xai_context_contract") != diag.get("execution_contract"):
        raise XAIError("Protocol lock fixed-context contract drift")
    required = set(obj.get("required_main_runner_properties", []))
    must_contain = {
        "atomic checkpoint after each completed method block",
        "Ctrl+C graceful stop after current atomic block",
        "power-loss recovery by verified checkpoint reuse",
        "same command resumes from verified completed blocks",
        "no protected access during primary XAI",
    }
    if not must_contain.issubset(required):
        raise XAIError("Protocol lock is missing required restart/resume properties")
    return obj


def assert_primary_before_protected(root: Path) -> None:
    """Fail if any XAI protected-confirmatory artifact already exists.

    This checks filenames only; it never opens protected data or prediction files.
    """
    candidates = [
        root / PROTECTED_ATTR_REL,
        root / PROTECTED_SUPER_REL,
        root / PROTECTED_FAITH_REL,
        root / PROTECTED_SEED_ATTR_REL,
        root / PROTECTED_AUDIT_REL,
        root / B.PROTECTED_AUDIT_V116_REL,
        root / B.FINAL_Q1_V116_REL,
    ]
    if any(p.exists() for p in candidates):
        raise XAIError("Protected XAI artifacts already exist before v1.1.10 primary-conclusion freeze")


def fold_dir(root: Path, seed: int, fold: int) -> Path:
    return root / PRIMARY_FOLD_V110_REL / f"seed_{seed:04d}" / f"fold_{fold:02d}"


def fold_paths(root: Path, seed: int, fold: int) -> dict[str, Path]:
    d = fold_dir(root, seed, fold)
    return {
        "dir": d,
        "sub": d / "subblocks",
        "audits": d / "subblock_audits",
        "baseline": d / "BASELINE_FIXED_CONTEXT.csv",
        "attrib": d / "FAMILY_ATTRIBUTIONS.csv",
        "super": d / "SUPERGROUP_EXACT_SHAPLEY.csv",
        "faith": d / "CENTERED_FAITHFULNESS.csv",
        "donor": d / "DONOR_SINGLE_GROUP.csv",
        "donor_faith": d / "DONOR_FAITHFULNESS.csv",
        "shap_paths": d / "PERMUTATION_SHAPLEY_PATH_CONTRIBUTIONS.csv",
        "shap": d / "PERMUTATION_SHAPLEY.csv",
        "audit": d / "FOLD_XAI_AUDIT_v1.1.10.json",
        "status": d / "RUN_STATUS.json",
    }


def atomic_replace_json(path: Path, obj: Any) -> None:
    """Mutable status/checkpoint JSON with fsync + atomic replace.

    Scientific sub-block outputs remain immutable and are separately hash-bound.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def code_hashes(root: Path) -> dict[str, str]:
    rels = [
        "code/attempt5_xai_common_v1_1_10.py",
        "code/attempt5_xai_methods_v1_1_10.py",
        "code/213_attempt5_xai_runtime_scope_amendment_v1_1_10.py",
        "code/214_attempt5_xai_primary_streamlined_v1_1_10.py",
        "code/215_attempt5_xai_primary_analyze_q1_v1_1_10.py",
        "code/216_attempt5_freeze_xai_primary_conclusions_v1_1_10.py",
    ]
    return {rel: sha256_file(require(root / rel, rel)) for rel in rels}


def subblock_fingerprint(
    root: Path,
    protocol: dict[str, Any],
    seed: int,
    fold: int,
    tr: np.ndarray,
    va: np.ndarray,
    rows: np.ndarray,
    block: str,
    block_key: str,
) -> str:
    return canonical_hash({
        "version": VERSION,
        "protocol_lock_payload_sha256": protocol["protocol_lock_payload_sha256"],
        "fixed_context_diagnostic_payload_sha256": EXPECTED_FIXED_CONTEXT_DIAG_PAYLOAD,
        "seed": int(seed),
        "fold": int(fold),
        "outer_train_hash": historical_index_hash(np.asarray(tr, int)),
        "outer_val_hash": historical_index_hash(np.asarray(va, int)),
        "primary_rows_hash": historical_index_hash(np.asarray(rows, int)),
        "block": str(block),
        "block_key": str(block_key),
        "code_sha256": code_hashes(root),
    })


def subblock_paths(root: Path, seed: int, fold: int, block: str, key: str, ext: str = ".csv") -> tuple[Path, Path]:
    p = fold_paths(root, seed, fold)
    safe = f"{block}__{key}".replace("/", "_").replace(" ", "_")
    return p["sub"] / f"{safe}{ext}", p["audits"] / f"{safe}.json"


def load_reusable_csv_subblock(
    root: Path,
    data_path: Path,
    audit_path: Path,
    expected_fp: str,
    expected_rows: int | None = None,
) -> pd.DataFrame | None:
    if not data_path.exists() and not audit_path.exists():
        return None
    # Commit protocol is data first, audit second.  A data file without its
    # audit can occur if power is lost after atomic data rename but before the
    # commit audit is written.  It is explicitly UNCOMMITTED and safe to
    # discard/recompute.  The reverse state (audit without data) indicates
    # committed-artifact loss and remains fail-closed.
    if data_path.exists() and not audit_path.exists():
        data_path.unlink()
        return None
    if audit_path.exists() and not data_path.exists():
        raise XAIError(f"Committed sub-block audit exists but data is missing: {audit_path}")
    aud = read_json(audit_path)
    verify_self_hash(aud, "subblock_audit_payload_sha256")
    if aud.get("status") != "PASS" or aud.get("fingerprint") != expected_fp:
        raise XAIError(f"Sub-block fingerprint/status drift: {audit_path}")
    if sha256_file(data_path) != aud.get("data_sha256"):
        raise XAIError(f"Sub-block data hash drift: {data_path}")
    df = pd.read_csv(data_path)
    if int(aud.get("rows", -1)) != len(df):
        raise XAIError(f"Sub-block row-count audit drift: {data_path}")
    if expected_rows is not None and len(df) != int(expected_rows):
        raise XAIError(f"Sub-block cardinality drift: {data_path}; {len(df)} != {expected_rows}")
    return df


def write_csv_subblock(
    root: Path,
    data_path: Path,
    audit_path: Path,
    df: pd.DataFrame,
    fingerprint: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    atomic_csv(data_path, df)
    aud = {
        "stage": RUN_STAGE,
        "version": VERSION,
        "status": "PASS",
        "fingerprint": fingerprint,
        "data_relative_path": str(data_path.relative_to(root)),
        "data_sha256": sha256_file(data_path),
        "rows": int(len(df)),
        **metadata,
    }
    aud["subblock_audit_payload_sha256"] = canonical_hash(aud)
    atomic_json(audit_path, aud)
    return aud


def make_accelerated_tabpfn(ckpt: Path, model_seed: int, hist_lock: dict, fit_mode: str = "fit_with_cache"):
    """Create an acceleration-only v2.6 estimator using fit_with_cache.

    It is never historical authority.  The primary runner may use it only after
    the strict per-fold numerical bridge succeeds.  Any constructor/OOM/bridge
    failure causes automatic fallback to B.historical_make_tabpfn(...).
    """
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    if md.version("tabpfn") != B.HIST_TABPFN_VERSION:
        raise XAIError(f"Acceleration candidate requires tabpfn=={B.HIST_TABPFN_VERSION}")
    tp = hist_lock["tabpfn"]
    if sha256_file(ckpt) != tp["checkpoint_sha256"]:
        raise XAIError("Historical T4 checkpoint SHA drift")
    if fit_mode not in {"fit_with_cache", "fit_preprocessors"}:
        raise XAIError(f"Unsupported acceleration fit_mode: {fit_mode}")
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_6,
        model_path=Path(ckpt),
        device="cuda",
        n_estimators=int(tp["scientific_n_estimators"]),
        random_state=int(model_seed),
        fit_mode=fit_mode,
        memory_saving_mode=bool(tp["scientific_memory_saving_mode"]),
        inference_precision=tp["scientific_inference_precision"],
        ignore_pretraining_limits=bool(tp["ignore_pretraining_limits"]),
        balance_probabilities=bool(tp["balance_probabilities"]),
        average_before_softmax=bool(tp["average_before_softmax"]),
        n_preprocessing_jobs=1,
    )


def acceleration_bridge_metrics(
    p_hist: np.ndarray,
    p_acc: np.ndarray,
    threshold: float,
    hist_effects: np.ndarray,
    acc_effects: np.ndarray,
    repeat_delta: float,
) -> dict[str, Any]:
    from scipy.stats import spearmanr
    p_hist = np.asarray(p_hist, float); p_acc = np.asarray(p_acc, float)
    hist_effects = np.asarray(hist_effects, float); acc_effects = np.asarray(acc_effects, float)
    d = np.abs(p_hist - p_acc)
    hard_match = int(np.sum((p_hist >= threshold) == (p_acc >= threshold)))
    n = int(len(p_hist))
    sign_match = int(np.sum(np.sign(hist_effects) == np.sign(acc_effects)))
    if len(hist_effects) == 0:
        rho = math.nan
    elif np.all(hist_effects == hist_effects[0]) or np.all(acc_effects == acc_effects[0]):
        rho = 1.0 if np.array_equal(hist_effects, acc_effects) else 0.0
    else:
        rho = float(spearmanr(hist_effects, acc_effects).statistic)
    eligible = bool(
        float(d.max(initial=0.0)) <= ACCELERATION_PROB_TOL
        and hard_match == n
        and float(repeat_delta) == 0.0
        and sign_match == len(hist_effects)
        and np.isfinite(rho)
        and rho >= ACCELERATION_EFFECT_SPEARMAN_MIN
        and float(np.max(np.abs(hist_effects - acc_effects), initial=0.0)) <= ACCELERATION_EFFECT_TOL
    )
    return {
        "status": "PASS_ACCELERATION_ELIGIBLE" if eligible else "FALLBACK_HISTORICAL_REQUIRED",
        "eligible": eligible,
        "baseline_max_abs_probability_delta": float(d.max(initial=0.0)),
        "exact_d1_agreement_n": hard_match,
        "exact_d1_total_n": n,
        "same_context_repeat_max_abs_delta": float(repeat_delta),
        "effect_sign_agreement_n": sign_match,
        "effect_total_n": int(len(hist_effects)),
        "effect_spearman": rho,
        "effect_max_abs_difference": float(np.max(np.abs(hist_effects - acc_effects), initial=0.0)),
        "predeclared_probability_tolerance": ACCELERATION_PROB_TOL,
        "predeclared_effect_tolerance": ACCELERATION_EFFECT_TOL,
        "predeclared_effect_spearman_min": ACCELERATION_EFFECT_SPEARMAN_MIN,
        "scientific_interpretation": "execution acceleration only; historical low-memory model remains lineage authority",
    }


def configure_q1_plotting() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11.5,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.5,
        "axes.labelweight": "semibold",
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
    })


# Colorblind-aware, publication-friendly palette.  Explicit colors are used in
# the generated local manuscript figures because the user requested colorful,
# domain-informative figures; numeric results never depend on color choices.
PALETTE = {
    "RichRep": "#0072B2",
    "ESM2": "#E69F00",
    "positive": "#009E73",
    "negative": "#CC79A7",
    "MoDSF": "#D55E00",
    "RandomMean": "#999999",
    "Random": "#999999",
    "LRF": "#56B4E9",
    "MOF": "#F0E442",
    "accent": "#5E3C99",
    "dark": "#222222",
}


def save_q1_figure(fig, stem: Path) -> dict[str, str]:
    """Save PDF + SVG + 600-dpi PNG atomically and return hashes."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    outputs = {}
    for suffix in (".pdf", ".svg", ".png"):
        target = stem.with_suffix(suffix)
        if target.exists():
            if target.stat().st_size < 1024:
                raise XAIError(f"Existing figure appears corrupt: {target}")
            outputs[str(target)] = sha256_file(target)
            continue
        tmp = target.with_name(target.stem + f".tmp.{os.getpid()}" + target.suffix)
        if suffix == ".png":
            fig.savefig(tmp, dpi=600, bbox_inches="tight", facecolor="white")
        elif suffix == ".pdf":
            fig.savefig(tmp, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
        else:
            fig.savefig(tmp, bbox_inches="tight", metadata={"Date": None})
        os.replace(tmp, target)
        outputs[str(target)] = sha256_file(target)
    return outputs


def self_test() -> None:
    B.self_test()
    assert VERSION == "1.1.10"
    assert EXPECTED_EXECUTION_ROUTE == "COMPACT_FIXED_CONTEXT_ELIGIBLE"
    assert ACCELERATION_PROB_TOL == 1e-6 and ACCELERATION_EFFECT_TOL == 1e-6
    # Acceleration bridge pass/fail sanity.
    m = acceleration_bridge_metrics(
        np.array([0.2, 0.8]), np.array([0.2, 0.8]), 0.5,
        np.array([0.1, -0.2, 0.3]), np.array([0.1, -0.2, 0.3]), 0.0,
    )
    assert m["eligible"] is True
    m2 = acceleration_bridge_metrics(
        np.array([0.2, 0.8]), np.array([0.21, 0.8]), 0.5,
        np.array([0.1, -0.2, 0.3]), np.array([0.1, -0.2, 0.3]), 0.0,
    )
    assert m2["eligible"] is False
    print("ATTEMPT5 XAI v1.1.10 COMMON SELF-TEST: PASS")
    print("Parent execution route             : COMPACT_FIXED_CONTEXT_ELIGIBLE")
    print("Core scientific estimands            : unchanged; replication/path budget amended transparently")
    print("Protected route                    : absent")
    print("Checkpoint granularity             : method/submethod")
    print("Execution policy                   : historical low-memory authority direct (no acceleration re-probe)")


if __name__ == "__main__":
    self_test()
