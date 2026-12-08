#!/usr/bin/env python3
"""Common integrity/IO utilities for BioB3P-RAIC v2 Stage B.5.

Stage B.5 is development-only and performs no model fitting, no TabPFN inference,
no threshold fitting, and no protected-benchmark access.  It aligns already frozen
Seed-101 OOF evidence from Stage B with the authoritative T4/D1 development OOF
records and the previously frozen sequence-support strata.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"
STAGE = "attempt5_raic_v2_stageB5_complementarity"
VERSION = "2.2.1"
SEED = 101
N_FOLDS = 5
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_ALLSEED_ROWS = 35605
TARGET_PRIOR = 0.50
FIXED_THRESHOLD = 0.50

EXPECTED_STAGEB_LOCK_PAYLOAD = "b2a0f046e8ce31265a763ece3b55b20c917be830cf1b1f1d14c772c8c391fbb6"
EXPECTED_PARENT_V2_PAYLOAD = "6a482cdce928d54716a9645499dad40258aaaa203167313bd0e3127700125704"
EXPECTED_STAGEB_RUNNER_SHA256 = "49117332c09fff62acd5bfee3d63b40d518cb988c99b0d2d5ac8339fa2999dd6"
EXPECTED_STAGEB_HOTFIX_SHA256 = "1fb0c8e94d7144cb53988ed074cf77e658a20dbdca2f116e6c8ff6447c085b60"

STAGEB_LOCK_REL = Path("locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_PROTOCOL_LOCK_v2.1.json")
STAGEB_AMEND_REL = Path("locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_TECHNICAL_AMENDMENT_v2.1.1.json")
STAGEB_REPORT_REL = Path("reports/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_SEED101_REPORT.json")
STAGEB_OOF_REL = Path("reports/attempt5_raic_v2_stageB/RAIC_STAGEB_SEED101_OOF_PREDICTIONS.csv")
STAGEB_FOLD_TABLE_REL = Path("reports/attempt5_raic_v2_stageB/TABLE_RAIC_STAGEB_SEED101_FOLD_METRICS.csv")
STAGEB_RUNNER_REL = Path("code/162_attempt5_raic_stageB_controls_v2.py")
STAGEB_HOTFIX_REL = Path("code/164_attempt5_raic_stageB_aggregation_hotfix_v2_1_1.py")

T4_OOF_REL = Path("results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv")
D1_OOF_REL = Path("results/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_OOF_DECISIONS.csv")
D1_AUDIT_REL = Path("audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json")
PREDICTIVE_CLOSURE_REL = Path("locks/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json")
PREDICTIVE_CLOSURE_AUDIT_REL = Path("audits/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_AUDIT_v1.0.json")
B5_PRELOCK_HOTFIX_REL = Path("audits/attempt5_raic_v2_stageB5_prelock_hotfix/ATTEMPT5_RAIC_STAGEB5_D1_THRESHOLD_PRECISION_HOTFIX_v2.2.1.json")
EXPECTED_B5_PREHOTFIX_COMMON_SHA256 = "33cd08cce2c533636cc7b759b5bc3a014707847a52a62b3f4fa3ca1c83e2e779"

LOCK_REL = Path("locks/attempt5_raic_v2_stageB5/ATTEMPT5_RAIC_STAGEB5_COMPLEMENTARITY_LOCK_v2.2.json")
RESULT_DIR = Path("results/attempt5_raic_v2_stageB5")
REPORT_DIR = Path("reports/attempt5_raic_v2_stageB5")
FIG_DIR = REPORT_DIR / "figures"
REPORT_REL = REPORT_DIR / "ATTEMPT5_RAIC_STAGEB5_COMPLEMENTARITY_REPORT_v2.2.json"

CODE_RELS = [
    Path("code/attempt5_raic_stageB5_common_v2_2.py"),
    Path("code/165_attempt5_lock_raic_stageB5_complementarity_v2.py"),
    Path("code/166_attempt5_raic_stageB5_complementarity_audit_v2.py"),
    Path("code/167_pack_attempt5_raic_stageB5_evidence_v2.sh"),
]

class B5Error(RuntimeError):
    pass


def require(p: Path, label: str | None = None) -> Path:
    if not p.is_file():
        raise B5Error(f"Missing required file: {label or p}")
    return p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def read_json(p: Path) -> dict:
    return json.loads(require(p).read_text(encoding="utf-8"))


def verify_self_hashed_json(p: Path, key: str, expected: str | None = None) -> dict:
    o = read_json(p)
    stored = o.get(key)
    body = dict(o)
    body.pop(key, None)
    got = canonical_hash(body)
    if stored != got:
        raise B5Error(f"Self-hash failure: {p} stored={stored} recomputed={got}")
    if expected is not None and stored != expected:
        raise B5Error(f"Unexpected payload hash: {p} got={stored} expected={expected}")
    return o


def _atomic_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        old = p.read_text(encoding="utf-8")
        if old != text:
            raise B5Error(f"Refusing to overwrite non-identical final artifact: {p}")
        return
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def atomic_json(p: Path, obj: dict) -> None:
    _atomic_text(p, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def atomic_csv(p: Path, df: pd.DataFrame) -> None:
    _atomic_text(p, df.to_csv(index=False, lineterminator="\n"))


def dataframe_to_latex(df: pd.DataFrame, p: Path, caption: str, label: str) -> None:
    # pandas 2.x emits a complete table environment when caption/label are supplied.
    # Keep this deterministic and idempotent like the CSV/JSON artifacts.
    text = df.to_latex(
        index=False,
        escape=True,
        float_format=lambda x: f"{x:.6f}",
        caption=caption,
        label=label,
        position="t",
    )
    _atomic_text(p, "% Auto-generated development-only evidence.\n" + text)


def save_figure(fig, base: Path) -> None:
    """Atomically replace derived figures so a reporting-only interrupted rerun is safe.

    Figures are downstream renderings of already locked numeric evidence; they are not
    scientific inputs. CSV/JSON evidence remains immutable/non-overwriting.
    """
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in [("png", {"dpi": 600}), ("pdf", {}), ("svg", {})]:
        p = base.with_suffix("." + ext)
        tmp = p.with_name(p.stem + f".tmp.{os.getpid()}" + p.suffix)
        fig.savefig(tmp, bbox_inches="tight", **kwargs)
        os.replace(tmp, p)

def _assert_columns(df: pd.DataFrame, cols: Iterable[str], label: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise B5Error(f"{label} missing columns: {miss}; available={list(df.columns)}")


def _resolve_alias(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    hits = [c for c in candidates if c in df.columns]
    if not hits:
        raise B5Error(f"Could not resolve {label}; candidates={candidates}; available={list(df.columns)}")
    if len(hits) == 1:
        return hits[0]
    # Multiple historical aliases are acceptable only when they contain identical values.
    ref = df[hits[0]]
    for c in hits[1:]:
        a, b = ref.to_numpy(), df[c].to_numpy()
        try:
            same = np.allclose(a.astype(float), b.astype(float), rtol=0, atol=1e-15, equal_nan=True)
        except (TypeError, ValueError):
            same = np.array_equal(ref.astype(str).to_numpy(), df[c].astype(str).to_numpy())
        if not same:
            raise B5Error(f"Ambiguous non-identical aliases for {label}: {hits}")
    return hits[0]


def resolve_similarity_support_oof(root: Path) -> Path:
    direct = [
        root / "results/attempt5_similarity_robustness_v1/SIMILARITY_SUPPORT_OOF.csv",
        root / "results/attempt5_similarity_stratified_robustness_v1/SIMILARITY_SUPPORT_OOF.csv",
        root / "audits/attempt5_similarity_robustness_v1/SIMILARITY_SUPPORT_OOF.csv",
        root / "reports/attempt5_similarity_robustness_v1/SIMILARITY_SUPPORT_OOF.csv",
    ]
    hits = [p for p in direct if p.is_file()]
    if not hits:
        for base_name in ("results", "audits", "reports"):
            base = root / base_name
            if base.exists():
                for p in base.rglob("SIMILARITY_SUPPORT_OOF.csv"):
                    low = str(p.relative_to(root)).lower()
                    if "protected" in low or "85x85" in low:
                        continue
                    hits.append(p)
    # canonicalize and de-duplicate paths
    hits = sorted({p.resolve() for p in hits}, key=lambda x: str(x))
    if not hits:
        raise B5Error(
            "Could not locate SIMILARITY_SUPPORT_OOF.csv under results/audits/reports. "
            "Stage B.5 intentionally fails closed rather than silently dropping the frozen support-stratum analysis."
        )
    hashes = {sha256_file(p) for p in hits}
    if len(hashes) != 1:
        raise B5Error(f"Found multiple non-identical SIMILARITY_SUPPORT_OOF.csv files: {[str(p) for p in hits]}")
    return hits[0]


def verify_stageb_parent(root: Path) -> dict:
    if sha256_file(require(root / STAGEB_RUNNER_REL)) != EXPECTED_STAGEB_RUNNER_SHA256:
        raise B5Error("Original Stage-B runner SHA drift")
    if sha256_file(require(root / STAGEB_HOTFIX_REL)) != EXPECTED_STAGEB_HOTFIX_SHA256:
        raise B5Error("Stage-B v2.1.1 hotfix SHA drift")

    lock = verify_self_hashed_json(root / STAGEB_LOCK_REL, "lock_payload_sha256", EXPECTED_STAGEB_LOCK_PAYLOAD)
    if lock.get("protected_benchmark_accessed") is not False:
        raise B5Error("Stage-B lock protected-data boundary drift")

    amend = verify_self_hashed_json(root / STAGEB_AMEND_REL, "amendment_payload_sha256")
    required_false = [
        "protected_benchmark_accessed", "scientific_settings_changed", "new_training", "new_inference",
        "predictions_changed", "retrieval_changed", "metrics_changed", "gate_changed", "threshold_changed",
    ]
    for k in required_false:
        if amend.get(k) is not False:
            raise B5Error(f"Stage-B technical amendment is not technical-only: {k}={amend.get(k)}")
    if amend.get("stageB_lock_payload_sha256") != EXPECTED_STAGEB_LOCK_PAYLOAD:
        raise B5Error("Stage-B amendment parent lock drift")

    report = verify_self_hashed_json(root / STAGEB_REPORT_REL, "report_payload_sha256")
    if report.get("status") != "PASS" or report.get("protected_benchmark_accessed") is not False:
        raise B5Error("Stage-B report is not PASS/development-only")
    if report.get("stageB_lock_payload_sha256") != EXPECTED_STAGEB_LOCK_PAYLOAD:
        raise B5Error("Stage-B report lock binding drift")
    decision = report.get("decision", {})
    if decision.get("decision") != "CLASS_BALANCE_NOT_EARNED_STOP_BEFORE_STAGE_C":
        raise B5Error(f"Unexpected Stage-B decision: {decision.get('decision')}")
    if int(decision.get("R1_AUPRC_wins_vs_NATURAL", -1)) != 0:
        raise B5Error("Stage-B repaired report no longer shows 0/5 R1 AUPRC wins vs natural")
    if not float(decision.get("mean_delta_auprc_R1_minus_NATURAL", 1.0)) < 0:
        raise B5Error("Stage-B repaired report no longer favors natural retrieval on mean AUPRC")

    pooled = pd.read_csv(require(root / STAGEB_OOF_REL))
    _assert_columns(pooled, [
        "seed", "outer_fold", "row_index", "row_id", "label",
        "natural_nearest_k32_tabpfn_probability", "natural_positive_count",
        "natural_single_class_fallback",
    ], "Stage-B pooled OOF")
    if len(pooled) != EXPECTED_ROWS or pooled.row_index.duplicated().any():
        raise B5Error("Stage-B pooled OOF cardinality/uniqueness failure")
    if set(pooled.seed.astype(int)) != {SEED} or set(pooled.outer_fold.astype(int)) != set(range(1, 6)):
        raise B5Error("Stage-B pooled OOF seed/fold drift")
    if int(pooled.label.sum()) != EXPECTED_POS or int((pooled.label == 0).sum()) != EXPECTED_NEG:
        raise B5Error("Stage-B pooled OOF label-count drift")
    if not pooled.row_id.astype(str).str.startswith("BTR_").all():
        raise B5Error("Stage-B OOF contains non-development row IDs")
    nat = pooled.natural_nearest_k32_tabpfn_probability.to_numpy(float)
    if not np.isfinite(nat).all() or ((nat < 0) | (nat > 1)).any():
        raise B5Error("Stage-B natural probabilities invalid")

    # Reconstruct pooled OOF from the five finalized fold artifacts and verify audit hashes.
    parts = []
    for fold in range(1, 6):
        d = root / f"results/attempt5_raic_v2_stageB/seed_{SEED:04d}/fold_{fold:02d}"
        ap = require(d / "RAIC_STAGEB_FOLD_FINAL.json")
        a = verify_self_hashed_json(ap, "audit_payload_sha256")
        if a.get("status") != "PASS" or a.get("protected_benchmark_accessed") is not False:
            raise B5Error(f"Stage-B fold {fold} audit not PASS/development-only")
        if a.get("stageB_lock_payload_sha256") != EXPECTED_STAGEB_LOCK_PAYLOAD:
            raise B5Error(f"Stage-B fold {fold} lock binding drift")
        predp = require(d / "RAIC_STAGEB_FOLD_PREDICTIONS.csv")
        retp = require(d / "RAIC_STAGEB_FOLD_RETRIEVAL.csv")
        arts = a.get("artifact_sha256", {})
        for pp in (predp, retp):
            rel = str(pp.relative_to(root))
            if arts.get(rel) != sha256_file(pp):
                raise B5Error(f"Stage-B fold {fold} artifact hash drift: {rel}")
        parts.append(pd.read_csv(predp))
    recon = pd.concat(parts, ignore_index=True).sort_values("row_index", kind="mergesort").reset_index(drop=True)
    got = pooled.sort_values("row_index", kind="mergesort").reset_index(drop=True)
    cols = [
        "seed", "outer_fold", "row_index", "row_id", "label",
        "natural_nearest_k32_tabpfn_probability", "natural_positive_count",
        "natural_single_class_fallback",
    ]
    if len(recon) != len(got):
        raise B5Error("Stage-B pooled OOF reconstruction length mismatch")
    for c in cols:
        if c.endswith("probability"):
            if not np.allclose(recon[c].to_numpy(float), got[c].to_numpy(float), rtol=0, atol=1e-15):
                raise B5Error(f"Stage-B pooled OOF reconstruction probability mismatch: {c}")
        else:
            if not np.array_equal(recon[c].astype(str).to_numpy(), got[c].astype(str).to_numpy()):
                raise B5Error(f"Stage-B pooled OOF reconstruction mismatch: {c}")

    return {"lock": lock, "amendment": amend, "report": report, "oof": got}


def verify_t4_d1(root: Path, stageb_oof: pd.DataFrame) -> dict:
    t4 = pd.read_csv(require(root / T4_OOF_REL))
    _assert_columns(t4, ["seed", "outer_fold", "row_index", "row_id", "label", "probability", "threshold", "branch"], "T4 OOF")
    if len(t4) != EXPECTED_ALLSEED_ROWS or t4.duplicated(["seed", "row_index"]).any():
        raise B5Error("T4 OOF cardinality/uniqueness drift")
    if set(t4.seed.astype(int)) != {101, 202, 303, 404, 505}:
        raise B5Error("T4 OOF seed set drift")
    if not (t4.branch.astype(str) == "T4").all():
        raise B5Error("T4 OOF contains non-T4 branch rows")

    d1 = pd.read_csv(require(root / D1_OOF_REL))
    _assert_columns(d1, [
        "seed", "outer_fold", "row_index", "row_id", "label", "probability",
        "D0_threshold", "D0_pred_label", "D1_threshold", "D1_pred_label",
    ], "D1 OOF decisions")
    if len(d1) != EXPECTED_ALLSEED_ROWS or d1.duplicated(["seed", "row_index"]).any():
        raise B5Error("D1 OOF cardinality/uniqueness drift")
    if set(d1.seed.astype(int)) != {101, 202, 303, 404, 505}:
        raise B5Error("D1 OOF seed set drift")
    # IMPORTANT: D1_pred_label is the authoritative parent hard decision.  It was
    # computed in-memory from the full-precision threshold before CSV serialization.
    # Reapplying the decimal-serialized D1_threshold column is known to flip exactly
    # one equality-sensitive record (seed 505 / fold 4 / row_index 2029).  This
    # technical edge was independently audited and repaired downstream.  Stage B.5
    # therefore verifies that the *only* serialized-threshold discrepancy is that
    # documented record, while using the immutable parent D1_pred_label for analysis.
    if not set(np.unique(d1.D1_pred_label.to_numpy(int))).issubset({0, 1}):
        raise B5Error("D1 parent hard labels are not binary")
    serial_pred = (d1.probability.to_numpy(float) >= d1.D1_threshold.to_numpy(float)).astype(int)
    parent_pred = d1.D1_pred_label.to_numpy(int)
    mismatch = np.flatnonzero(serial_pred != parent_pred)
    if len(mismatch) != 1:
        raise B5Error(
            f"Expected exactly the documented 1/35605 D1 CSV threshold-serialization edge; got {len(mismatch)}"
        )
    edge = d1.iloc[int(mismatch[0])]
    edge_contract = {
        "seed": 505,
        "outer_fold": 4,
        "row_index": 2029,
        "row_id": "BTR_NEG_01688",
        "label": 0,
        "parent_D1_pred_label": 0,
        "serialized_reapplied_pred_label": 1,
    }
    observed_edge = {
        "seed": int(edge.seed),
        "outer_fold": int(edge.outer_fold),
        "row_index": int(edge.row_index),
        "row_id": str(edge.row_id),
        "label": int(edge.label),
        "parent_D1_pred_label": int(edge.D1_pred_label),
        "serialized_reapplied_pred_label": int(serial_pred[int(mismatch[0])]),
    }
    if observed_edge != edge_contract:
        raise B5Error(f"Documented D1 serialization edge drift: {observed_edge}")

    audit = read_json(require(root / D1_AUDIT_REL))
    if audit.get("status") != "PASS" or audit.get("decision") != "PROMOTE_D1_TARGET_PRIOR_POLICY" or audit.get("protected_test_loaded") is not False:
        raise B5Error("Authoritative D1 audit provenance drift")

    t4s = t4[t4.seed.astype(int) == SEED].sort_values("row_index", kind="mergesort").reset_index(drop=True)
    d1s = d1[d1.seed.astype(int) == SEED].sort_values("row_index", kind="mergesort").reset_index(drop=True)
    sb = stageb_oof.sort_values("row_index", kind="mergesort").reset_index(drop=True)
    if len(t4s) != EXPECTED_ROWS or len(d1s) != EXPECTED_ROWS:
        raise B5Error("Seed-101 T4/D1 OOF coverage failure")
    # The known serialization boundary record belongs to seed 505, not the Seed-101
    # evidence analyzed in Stage B.5.  Seed-101 must reproduce the parent hard labels
    # exactly even when its serialized thresholds are reapplied.
    seed101_serial_pred = (d1s.probability.to_numpy(float) >= d1s.D1_threshold.to_numpy(float)).astype(int)
    if not np.array_equal(seed101_serial_pred, d1s.D1_pred_label.to_numpy(int)):
        raise B5Error("Unexpected D1 threshold-serialization mismatch inside Seed-101 Stage-B.5 evidence")
    for df, name in [(t4s, "T4"), (d1s, "D1")]:
        for c in ("row_index", "row_id", "label", "outer_fold"):
            if not np.array_equal(df[c].astype(str).to_numpy(), sb[c].astype(str).to_numpy()):
                raise B5Error(f"{name} versus Stage-B alignment mismatch: {c}")
    if not np.allclose(t4s.probability.to_numpy(float), d1s.probability.to_numpy(float), rtol=0, atol=1e-12):
        raise B5Error("T4 OOF and D1 decision raw probabilities mismatch")
    if not np.isfinite(t4s.probability.to_numpy(float)).all():
        raise B5Error("Nonfinite T4 raw probabilities")
    return {
        "t4_all": t4, "d1_all": d1, "t4": t4s, "d1": d1s, "d1_audit": audit,
        "d1_threshold_serialization_edge_count": int(len(mismatch)),
        "d1_threshold_serialization_edge": observed_edge,
        "d1_hard_decision_source": "authoritative parent D1_pred_label computed before CSV threshold serialization",
    }


def verify_support(root: Path, stageb_oof: pd.DataFrame) -> dict:
    p = resolve_similarity_support_oof(root)
    sup = pd.read_csv(p)
    _assert_columns(sup, ["seed", "outer_fold", "row_index", "row_id", "label"], "Similarity support OOF")
    if len(sup) != EXPECTED_ALLSEED_ROWS or sup.duplicated(["seed", "row_index"]).any():
        raise B5Error("Similarity-support OOF cardinality/uniqueness drift")
    stratum_col = _resolve_alias(sup, ["support_stratum", "similarity_stratum", "stratum", "support_group"], "support stratum column")
    similarity_col = _resolve_alias(sup, ["support_similarity", "similarity_support", "nearest_support_similarity", "support"], "support similarity column")
    ss = sup[sup.seed.astype(int) == SEED].sort_values("row_index", kind="mergesort").reset_index(drop=True)
    sb = stageb_oof.sort_values("row_index", kind="mergesort").reset_index(drop=True)
    if len(ss) != EXPECTED_ROWS:
        raise B5Error("Seed-101 similarity-support coverage failure")
    for c in ("row_index", "row_id", "label", "outer_fold"):
        if not np.array_equal(ss[c].astype(str).to_numpy(), sb[c].astype(str).to_numpy()):
            raise B5Error(f"Similarity support versus Stage-B alignment mismatch: {c}")
    sim = ss[similarity_col].to_numpy(float)
    if not np.isfinite(sim).all():
        raise B5Error("Nonfinite support similarity")
    strata = set(ss[stratum_col].astype(str))
    expected = {"S1_LOW", "S2_MIDLOW", "S3_MIDHIGH", "S4_HIGH"}
    if strata != expected:
        raise B5Error(f"Unexpected support strata: {sorted(strata)}")
    return {"path": p, "all": sup, "seed": ss, "stratum_col": stratum_col, "similarity_col": similarity_col}


def verify_predictive_closure(root: Path) -> dict:
    p = require(root / PREDICTIVE_CLOSURE_REL, "predictive-tuning closure lock")
    o = read_json(p)
    stored = o.get("lock_payload_sha256")
    body = dict(o); body.pop("lock_payload_sha256", None)
    # Script 140 used ensure_ascii=False for this older closure lock.
    got = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    if stored != got:
        raise B5Error("Predictive-tuning closure self-hash failure")
    if o.get("status") != "PREDICTIVE_TUNING_CLOSED_PERMANENTLY_FOR_CURRENT_PAPER":
        raise B5Error("Predictive-tuning closure status drift")
    forbidden = set(map(str, o.get("permanently_forbidden_for_current_paper", [])))
    if "post-protected probability fusion or reliability-gate optimization" not in forbidden:
        raise B5Error("Predictive-tuning closure no longer records post-protected fusion as forbidden")
    audit = read_json(require(root / PREDICTIVE_CLOSURE_AUDIT_REL, "predictive-tuning closure audit"))
    if audit.get("status") != "PASS" or audit.get("closure_lock_payload_sha256") != stored:
        raise B5Error("Predictive-tuning closure audit linkage drift")
    checks = audit.get("checks", {})
    if checks.get("further_predictive_tuning_closed") is not True or checks.get("xai_allowed_as_analysis_only") is not True:
        raise B5Error("Predictive-tuning closure audit checks drift")
    return {"lock": o, "audit": audit}


def verify_prelock_hotfix(root: Path) -> dict:
    p = require(root / B5_PRELOCK_HOTFIX_REL, "Stage-B.5 pre-lock D1 threshold-precision hotfix audit")
    o = verify_self_hashed_json(p, "hotfix_payload_sha256")
    if o.get("status") != "PASS_TECHNICAL_ONLY_PRELOCK_HOTFIX":
        raise B5Error("Stage-B.5 pre-lock hotfix status drift")
    required_false = [
        "scientific_settings_changed", "new_training", "new_inference",
        "threshold_fitting", "predictive_candidate_selection", "protected_benchmark_accessed",
    ]
    for k in required_false:
        if o.get(k) is not False:
            raise B5Error(f"Stage-B.5 pre-lock hotfix is not technical-only: {k}={o.get(k)}")
    if o.get("old_common_sha256") != EXPECTED_B5_PREHOTFIX_COMMON_SHA256:
        raise B5Error("Stage-B.5 pre-lock hotfix old-common SHA drift")
    current = sha256_file(Path(__file__).resolve())
    if o.get("new_common_sha256") != current:
        raise B5Error("Stage-B.5 pre-lock hotfix new-common SHA does not match installed verifier")
    if int(o.get("documented_D1_serialization_edges", -1)) != 1:
        raise B5Error("Stage-B.5 pre-lock hotfix no longer records exactly one documented D1 serialization edge")
    return o


def load_verified_inputs(root: Path) -> dict:
    hotfix = verify_prelock_hotfix(root)
    closure = verify_predictive_closure(root)
    sb = verify_stageb_parent(root)
    td = verify_t4_d1(root, sb["oof"])
    su = verify_support(root, sb["oof"])
    return {"prelock_hotfix": hotfix, "closure": closure, "stageb": sb, "t4d1": td, "support": su}


def parent_input_paths(root: Path, verified: dict) -> list[Path]:
    p = [
        root / STAGEB_LOCK_REL, root / STAGEB_AMEND_REL, root / STAGEB_REPORT_REL,
        root / STAGEB_OOF_REL, root / STAGEB_FOLD_TABLE_REL,
        root / STAGEB_RUNNER_REL, root / STAGEB_HOTFIX_REL,
        root / T4_OOF_REL, root / D1_OOF_REL, root / D1_AUDIT_REL,
        root / PREDICTIVE_CLOSURE_REL, root / PREDICTIVE_CLOSURE_AUDIT_REL,
        root / B5_PRELOCK_HOTFIX_REL,
        verified["support"]["path"],
    ]
    for fold in range(1, 6):
        d = root / f"results/attempt5_raic_v2_stageB/seed_{SEED:04d}/fold_{fold:02d}"
        p.extend([d / "RAIC_STAGEB_FOLD_FINAL.json", d / "RAIC_STAGEB_FOLD_PREDICTIONS.csv", d / "RAIC_STAGEB_FOLD_RETRIEVAL.csv"])
    return [require(x) for x in p]


def target_mcc_from_sens_spec(sens, spec, pi: float = TARGET_PRIOR):
    sens = np.asarray(sens, float)
    spec = np.asarray(spec, float)
    tp = pi * sens
    fn = pi * (1.0 - sens)
    tn = (1.0 - pi) * spec
    fp = (1.0 - pi) * (1.0 - spec)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den, dtype=float), where=den > 0)


def hard_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    from sklearn.metrics import matthews_corrcoef
    y = np.asarray(y, np.int8)
    pred = np.asarray(pred, np.int8)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {
        "mcc": float(matthews_corrcoef(y, pred)),
        "target_mcc": float(target_mcc_from_sens_spec(sens, spec)),
        "sensitivity": float(sens), "specificity": float(spec),
        "balanced_accuracy": float((sens + spec) / 2.0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def score_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, np.int8); p = np.asarray(p, float)
    return {"auprc": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p))}


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ar = pd.Series(np.asarray(a, float)).rank(method="average").to_numpy(float)
    br = pd.Series(np.asarray(b, float)).rank(method="average").to_numpy(float)
    if np.std(ar) == 0 or np.std(br) == 0:
        raise B5Error("Cannot compute Spearman correlation for constant score")
    return float(np.corrcoef(ar, br)[0, 1])


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        raise B5Error("Cannot compute Pearson correlation for constant score")
    return float(np.corrcoef(a, b)[0, 1])


def pure_self_test() -> None:
    obj = {"b": 2, "a": 1}
    assert canonical_hash(obj) == canonical_hash({"a": 1, "b": 2})
    y = np.asarray([0, 0, 1, 1], np.int8)
    p = np.asarray([0, 1, 0, 1], np.int8)
    m = hard_metrics(y, p)
    assert m["tn"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tp"] == 1
    assert abs(m["target_mcc"]) < 1e-12
    assert abs(spearman_corr(np.arange(10), np.arange(10)) - 1.0) < 1e-12
    # Equality-sensitive threshold serialization can legitimately alter >= decisions;
    # Stage B.5 must use parent hard labels rather than reconstructing them from a
    # decimal reporting threshold.
    prob = np.asarray([0.1, 0.2], float)
    threshold = np.asarray([0.1, np.nextafter(0.2, np.inf)], float)
    assert (prob >= threshold).astype(int).tolist() == [1, 0]
