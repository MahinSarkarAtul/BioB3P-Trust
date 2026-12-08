#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

STAGE = "attempt5_sequence_complementarity_v1"
VERSION = "1.0.0"
SEEDS = [101, 202, 303]
BACKBONES = ["E2_150", "E2_650"]
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
TARGET_PRIOR = 0.50
BOOTSTRAPS = 5000
BOOT_SEED = 20260827

LOCK_REL = "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json"
RESULT_REL = "results/attempt5_sequence_complementarity_v1"
AUDIT_REL = "audits/attempt5_sequence_complementarity_v1"

ALIASES = {
    "seed": ["seed", "outer_seed"],
    "fold": ["fold", "outer_fold"],
    "row_index": ["row_index", "index", "global_row_index"],
    "label": ["label", "true_label", "y", "target"],
    "prob": ["prob", "probability", "pred_prob", "score"],
    "threshold": ["threshold", "decision_threshold"],
    "pred": ["pred", "predicted_label", "pred_label", "prediction"],
    "backbone": ["backbone", "model", "expert"],
}


class AuditError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(obj: dict) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def resolve_col(df: pd.DataFrame, logical: str, required: bool = True) -> str | None:
    for c in ALIASES[logical]:
        if c in df.columns:
            return c
    if required:
        raise AuditError(f"Could not resolve required column {logical!r}; columns={list(df.columns)}")
    return None


def normalize_oof(df: pd.DataFrame, *, need_backbone: bool) -> pd.DataFrame:
    mapping = {}
    for logical in ["seed", "fold", "row_index", "label", "prob"]:
        mapping[resolve_col(df, logical)] = logical
    if need_backbone:
        mapping[resolve_col(df, "backbone")] = "backbone"
    tc = resolve_col(df, "threshold", required=False)
    pc = resolve_col(df, "pred", required=False)
    if tc:
        mapping[tc] = "threshold"
    if pc:
        mapping[pc] = "pred"
    out = df.rename(columns=mapping).copy()
    keep = ["seed", "fold", "row_index", "label", "prob"]
    if need_backbone:
        keep.append("backbone")
    if "threshold" in out:
        keep.append("threshold")
    if "pred" in out:
        keep.append("pred")
    out = out[keep]
    for c in ["seed", "fold", "row_index", "label"]:
        out[c] = pd.to_numeric(out[c], errors="raise").astype(int)
    out["prob"] = pd.to_numeric(out["prob"], errors="raise").astype(float)
    if "threshold" in out:
        out["threshold"] = pd.to_numeric(out["threshold"], errors="raise").astype(float)
    if "pred" in out:
        out["pred"] = pd.to_numeric(out["pred"], errors="raise").astype(int)
    if not np.isfinite(out["prob"]).all():
        raise AuditError("Non-finite OOF probabilities")
    if not ((out["prob"] >= 0) & (out["prob"] <= 1)).all():
        raise AuditError("OOF probability outside [0,1]")
    if not set(out["label"].unique()).issubset({0, 1}):
        raise AuditError("Labels are not binary")
    return out


def load_lock(root: Path) -> dict:
    p = root / LOCK_REL
    if not p.is_file():
        raise AuditError(f"Scientific audit lock missing: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    h = d.get("lock_payload_sha256")
    b = dict(d)
    b.pop("lock_payload_sha256", None)
    if h != canonical_hash(b):
        raise AuditError("Scientific audit lock self-integrity failed")
    if d.get("stage") != STAGE or d.get("version") != VERSION:
        raise AuditError("Scientific audit lock stage/version mismatch")
    # Verify all bound inputs and this runner.
    for key, rec in d["authoritative_inputs"].items():
        p2 = root / rec["path"]
        if not p2.is_file() or sha256_file(p2) != rec["sha256"]:
            raise AuditError(f"Authoritative input drift: {key}: {p2}")
    for rel, expected in d.get("code_sha256", {}).items():
        cp = root / rel
        if not cp.is_file() or sha256_file(cp) != expected:
            raise AuditError(f"Locked code drift: {cp}")
    return d


def load_manifest(path: Path) -> pd.DataFrame:
    m = pd.read_csv(path)
    rc = resolve_col(m, "row_index")
    lc = resolve_col(m, "label")
    rename = {rc: "row_index", lc: "label"}
    # Preserve useful identifiers if available without making them mandatory.
    for c in ["row_id", "sequence_sha256", "canonical_sequence"]:
        if c in m.columns:
            rename[c] = c
    m = m.rename(columns=rename)
    cols = ["row_index", "label"] + [c for c in ["row_id", "sequence_sha256", "canonical_sequence"] if c in m.columns]
    m = m[cols].copy()
    m["row_index"] = pd.to_numeric(m["row_index"], errors="raise").astype(int)
    m["label"] = pd.to_numeric(m["label"], errors="raise").astype(int)
    if len(m) != EXPECTED_ROWS or m["row_index"].nunique() != EXPECTED_ROWS:
        raise AuditError(f"Manifest row count/uniqueness mismatch: rows={len(m)}")
    if sorted(m["row_index"].tolist()) != list(range(EXPECTED_ROWS)):
        raise AuditError("Manifest row_index is not exactly 0..7120")
    if int(m["label"].sum()) != EXPECTED_POS or int((m["label"] == 0).sum()) != EXPECTED_NEG:
        raise AuditError("Manifest class counts changed")
    return m.sort_values("row_index").reset_index(drop=True)


def load_d1_thresholds(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    if "seed" not in d.columns:
        raise AuditError("D1 paired table missing seed")
    fold_col = "outer_fold" if "outer_fold" in d.columns else ("fold" if "fold" in d.columns else None)
    if fold_col is None or "D1_threshold" not in d.columns:
        raise AuditError("D1 paired table missing fold or D1_threshold")
    d = d.rename(columns={fold_col: "fold"})[["seed", "fold", "D1_threshold"]].copy()
    d["seed"] = d["seed"].astype(int)
    d["fold"] = d["fold"].astype(int)
    d["D1_threshold"] = d["D1_threshold"].astype(float)
    d = d[d["seed"].isin(SEEDS)].sort_values(["seed", "fold"]).reset_index(drop=True)
    if len(d) != len(SEEDS) * 5 or d.duplicated(["seed", "fold"]).any():
        raise AuditError("Expected exactly 15 D1 thresholds for seeds 101/202/303")
    if set(d["fold"]) != {1, 2, 3, 4, 5}:
        raise AuditError("Unexpected D1 fold IDs")
    return d


def load_t4(path: Path, d1: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    raw = normalize_oof(pd.read_csv(path), need_backbone=False)
    raw = raw[raw["seed"].isin(SEEDS)].copy()
    if len(raw) != EXPECTED_ROWS * len(SEEDS):
        raise AuditError(f"T4 matched OOF rows={len(raw)}, expected={EXPECTED_ROWS * len(SEEDS)}")
    if raw.duplicated(["seed", "row_index"]).any():
        raise AuditError("Duplicate T4 seed/row OOF assignments")
    for seed in SEEDS:
        s = raw[raw.seed == seed]
        if len(s) != EXPECTED_ROWS or s.row_index.nunique() != EXPECTED_ROWS:
            raise AuditError(f"T4 OOF coverage failure seed={seed}")
    raw = raw.merge(d1, on=["seed", "fold"], how="left", validate="many_to_one")
    if raw["D1_threshold"].isna().any():
        raise AuditError("T4 row missing D1 threshold")
    raw["pred"] = (raw["prob"] >= raw["D1_threshold"]).astype(int)
    raw["expert"] = "T4_D1"
    mm = manifest[["row_index", "label"]].rename(columns={"label": "manifest_label"})
    raw = raw.merge(mm, on="row_index", how="left", validate="many_to_one")
    if not np.array_equal(raw["label"].to_numpy(int), raw["manifest_label"].to_numpy(int)):
        raise AuditError("T4 labels differ from immutable manifest")
    return raw.drop(columns=["manifest_label"]).sort_values(["seed", "row_index"]).reset_index(drop=True)


def load_sequence(path: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    raw = normalize_oof(pd.read_csv(path), need_backbone=True)
    raw["backbone"] = raw["backbone"].astype(str)
    raw = raw[raw["backbone"].isin(BACKBONES) & raw["seed"].isin(SEEDS)].copy()
    expected = EXPECTED_ROWS * len(SEEDS) * len(BACKBONES)
    if len(raw) != expected:
        raise AuditError(f"Stage5A1 matched OOF rows={len(raw)}, expected={expected}")
    if raw.duplicated(["backbone", "seed", "row_index"]).any():
        raise AuditError("Duplicate Stage5A1 backbone/seed/row OOF assignments")
    if "threshold" not in raw.columns:
        raise AuditError("Stage5A1 OOF must contain its already-selected threshold")
    raw["derived_pred"] = (raw["prob"] >= raw["threshold"]).astype(int)
    if "pred" in raw.columns and not np.array_equal(raw["pred"].to_numpy(int), raw["derived_pred"].to_numpy(int)):
        raise AuditError("Stored Stage5A1 prediction disagrees with probability/threshold")
    raw["pred"] = raw["derived_pred"]
    raw = raw.drop(columns=["derived_pred"])
    mm = manifest[["row_index", "label"]].rename(columns={"label": "manifest_label"})
    raw = raw.merge(mm, on="row_index", how="left", validate="many_to_one")
    if not np.array_equal(raw["label"].to_numpy(int), raw["manifest_label"].to_numpy(int)):
        raise AuditError("Stage5A1 labels differ from immutable manifest")
    raw = raw.drop(columns=["manifest_label"])
    for b in BACKBONES:
        for seed in SEEDS:
            s = raw[(raw.backbone == b) & (raw.seed == seed)]
            if len(s) != EXPECTED_ROWS or s.row_index.nunique() != EXPECTED_ROWS:
                raise AuditError(f"Stage5A1 coverage failure {b} seed={seed}")
            if set(s.fold.unique()) != {1, 2, 3, 4, 5}:
                raise AuditError(f"Stage5A1 fold coverage failure {b} seed={seed}")
    return raw.sort_values(["backbone", "seed", "row_index"]).reset_index(drop=True)


def target_mcc_from_binary(y: np.ndarray, pred: np.ndarray, prior: float = TARGET_PRIOR) -> float:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    pos = y == 1
    neg = ~pos
    sens = float(np.mean(pred[pos] == 1)) if pos.any() else 0.0
    spec = float(np.mean(pred[neg] == 0)) if neg.any() else 0.0
    tp = prior * sens
    fn = prior * (1.0 - sens)
    tn = (1.0 - prior) * spec
    fp = (1.0 - prior) * (1.0 - spec)
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if den <= 0:
        return 0.0
    return float((tp * tn - fp * fn) / math.sqrt(den))


def safe_corr(a: np.ndarray, b: np.ndarray, method: str) -> float:
    s = pd.Series(a)
    t = pd.Series(b)
    if s.nunique() < 2 or t.nunique() < 2:
        return float("nan")
    return float(s.corr(t, method=method))


def align_pair(t4: pd.DataFrame, seq: pd.DataFrame, backbone: str, manifest: pd.DataFrame) -> pd.DataFrame:
    s = seq[seq.backbone == backbone].copy()
    t = t4.copy()
    t = t.rename(columns={
        "fold": "t4_fold", "label": "t4_label", "prob": "t4_prob", "pred": "t4_pred", "D1_threshold": "t4_threshold"
    })
    s = s.rename(columns={
        "fold": "seq_fold", "label": "seq_label", "prob": "seq_prob", "pred": "seq_pred", "threshold": "seq_threshold"
    })
    cols_t = ["seed", "row_index", "t4_fold", "t4_label", "t4_prob", "t4_pred", "t4_threshold"]
    cols_s = ["seed", "row_index", "seq_fold", "seq_label", "seq_prob", "seq_pred", "seq_threshold"]
    a = t[cols_t].merge(s[cols_s], on=["seed", "row_index"], how="inner", validate="one_to_one")
    if len(a) != EXPECTED_ROWS * len(SEEDS):
        raise AuditError(f"Aligned {backbone} rows={len(a)}, expected={EXPECTED_ROWS * len(SEEDS)}")
    if not np.array_equal(a.t4_label.to_numpy(int), a.seq_label.to_numpy(int)):
        raise AuditError(f"Label mismatch after T4/{backbone} alignment")
    if not np.array_equal(a.t4_fold.to_numpy(int), a.seq_fold.to_numpy(int)):
        bad = int(np.sum(a.t4_fold.to_numpy(int) != a.seq_fold.to_numpy(int)))
        raise AuditError(f"T4/{backbone} fold assignments differ on {bad} seed-row records")
    a["fold"] = a["t4_fold"].astype(int)
    a["label"] = a["t4_label"].astype(int)
    a["backbone"] = backbone
    a["t4_correct"] = (a["t4_pred"] == a["label"]).astype(int)
    a["seq_correct"] = (a["seq_pred"] == a["label"]).astype(int)
    a["t4_error"] = 1 - a["t4_correct"]
    a["seq_error"] = 1 - a["seq_correct"]
    a["both_correct"] = ((a.t4_correct == 1) & (a.seq_correct == 1)).astype(int)
    a["both_wrong"] = ((a.t4_correct == 0) & (a.seq_correct == 0)).astype(int)
    a["t4_only_correct"] = ((a.t4_correct == 1) & (a.seq_correct == 0)).astype(int)
    a["seq_only_correct"] = ((a.t4_correct == 0) & (a.seq_correct == 1)).astype(int)
    a["t4_fn"] = ((a.label == 1) & (a.t4_pred == 0)).astype(int)
    a["t4_fp"] = ((a.label == 0) & (a.t4_pred == 1)).astype(int)
    a["seq_fn"] = ((a.label == 1) & (a.seq_pred == 0)).astype(int)
    a["seq_fp"] = ((a.label == 0) & (a.seq_pred == 1)).astype(int)
    a["t4_fn_rescued"] = ((a.t4_fn == 1) & (a.seq_pred == 1)).astype(int)
    a["t4_fp_rescued"] = ((a.t4_fp == 1) & (a.seq_pred == 0)).astype(int)
    a["seq_fn_rescued"] = ((a.seq_fn == 1) & (a.t4_pred == 1)).astype(int)
    a["seq_fp_rescued"] = ((a.seq_fp == 1) & (a.t4_pred == 0)).astype(int)
    a["t4_error_rescued"] = a["seq_only_correct"].astype(int)
    a["seq_error_rescued"] = a["t4_only_correct"].astype(int)
    a["disagree"] = (a.t4_pred != a.seq_pred).astype(int)

    idcols = [c for c in ["row_id", "sequence_sha256"] if c in manifest.columns]
    if idcols:
        a = a.merge(manifest[["row_index"] + idcols], on="row_index", how="left", validate="many_to_one")
    return a.sort_values(["seed", "row_index"]).reset_index(drop=True)


def ratio(num: int | float, den: int | float) -> float:
    return float(num / den) if den else float("nan")


def summarize_group(g: pd.DataFrame, backbone: str, seed=None, fold=None) -> dict:
    y = g.label.to_numpy(int)
    tpred = g.t4_pred.to_numpy(int)
    spred = g.seq_pred.to_numpy(int)
    t4err = int(g.t4_error.sum())
    seqerr = int(g.seq_error.sum())
    t4fn = int(g.t4_fn.sum())
    t4fp = int(g.t4_fp.sum())
    seqfn = int(g.seq_fn.sum())
    seqfp = int(g.seq_fp.sum())
    return {
        "backbone": backbone,
        "seed": seed if seed is not None else "POOLED",
        "fold": fold if fold is not None else "POOLED",
        "records": int(len(g)),
        "unique_rows": int(g.row_index.nunique()),
        "positives": int((g.label == 1).sum()),
        "negatives": int((g.label == 0).sum()),
        "pearson_probability": safe_corr(g.t4_prob.to_numpy(float), g.seq_prob.to_numpy(float), "pearson"),
        "spearman_probability": safe_corr(g.t4_prob.to_numpy(float), g.seq_prob.to_numpy(float), "spearman"),
        "error_indicator_corr": safe_corr(g.t4_error.to_numpy(float), g.seq_error.to_numpy(float), "pearson"),
        "both_correct": int(g.both_correct.sum()),
        "both_wrong": int(g.both_wrong.sum()),
        "t4_only_correct": int(g.t4_only_correct.sum()),
        "sequence_only_correct": int(g.seq_only_correct.sum()),
        "both_correct_rate": ratio(g.both_correct.sum(), len(g)),
        "both_wrong_rate": ratio(g.both_wrong.sum(), len(g)),
        "t4_only_correct_rate": ratio(g.t4_only_correct.sum(), len(g)),
        "sequence_only_correct_rate": ratio(g.seq_only_correct.sum(), len(g)),
        "disagreement_rate": ratio(g.disagree.sum(), len(g)),
        "t4_errors": t4err,
        "t4_error_rescued": int(g.t4_error_rescued.sum()),
        "t4_error_rescue_rate": ratio(g.t4_error_rescued.sum(), t4err),
        "t4_false_negatives": t4fn,
        "t4_fn_rescued": int(g.t4_fn_rescued.sum()),
        "t4_fn_rescue_rate": ratio(g.t4_fn_rescued.sum(), t4fn),
        "t4_false_positives": t4fp,
        "t4_fp_rescued": int(g.t4_fp_rescued.sum()),
        "t4_fp_rescue_rate": ratio(g.t4_fp_rescued.sum(), t4fp),
        "sequence_errors": seqerr,
        "sequence_error_rescued_by_t4": int(g.seq_error_rescued.sum()),
        "sequence_error_rescue_by_t4_rate": ratio(g.seq_error_rescued.sum(), seqerr),
        "sequence_false_negatives": seqfn,
        "sequence_fn_rescued_by_t4": int(g.seq_fn_rescued.sum()),
        "sequence_fn_rescue_by_t4_rate": ratio(g.seq_fn_rescued.sum(), seqfn),
        "sequence_false_positives": seqfp,
        "sequence_fp_rescued_by_t4": int(g.seq_fp_rescued.sum()),
        "sequence_fp_rescue_by_t4_rate": ratio(g.seq_fp_rescued.sum(), seqfp),
        "net_unique_correct": int(g.seq_only_correct.sum() - g.t4_only_correct.sum()),
        "net_unique_correct_rate": ratio(g.seq_only_correct.sum() - g.t4_only_correct.sum(), len(g)),
        "t4_target_mcc_at_D1": target_mcc_from_binary(y, tpred),
        "sequence_target_mcc_at_native_threshold": target_mcc_from_binary(y, spred),
    }


def bootstrap_cluster_rescue(g: pd.DataFrame, n_boot: int = BOOTSTRAPS, seed: int = BOOT_SEED) -> dict:
    # Aggregate numerators/denominators to the unique peptide row, then resample
    # peptide rows while retaining all seed-level contributions within each row.
    cols = [
        "t4_error", "t4_error_rescued",
        "t4_fn", "t4_fn_rescued",
        "t4_fp", "t4_fp_rescued",
        "seq_only_correct", "t4_only_correct",
    ]
    row = g.groupby("row_index", sort=True)[cols].sum()
    if len(row) != EXPECTED_ROWS:
        raise AuditError(f"Cluster bootstrap expected {EXPECTED_ROWS} unique rows, found {len(row)}")
    arr = row.to_numpy(float)
    idx = {c: i for i, c in enumerate(cols)}
    rng = np.random.default_rng(seed)
    vals = {
        "t4_error_rescue_rate": [],
        "t4_fn_rescue_rate": [],
        "t4_fp_rescue_rate": [],
        "sequence_only_correct_rate": [],
        "net_unique_correct_rate": [],
    }
    total_seed_records = float(len(SEEDS) * EXPECTED_ROWS)
    for _ in range(n_boot):
        take = rng.integers(0, EXPECTED_ROWS, size=EXPECTED_ROWS)
        s = arr[take].sum(axis=0)
        te = s[idx["t4_error"]]
        tfn = s[idx["t4_fn"]]
        tfp = s[idx["t4_fp"]]
        vals["t4_error_rescue_rate"].append(s[idx["t4_error_rescued"]] / te if te else np.nan)
        vals["t4_fn_rescue_rate"].append(s[idx["t4_fn_rescued"]] / tfn if tfn else np.nan)
        vals["t4_fp_rescue_rate"].append(s[idx["t4_fp_rescued"]] / tfp if tfp else np.nan)
        vals["sequence_only_correct_rate"].append(s[idx["seq_only_correct"]] / total_seed_records)
        vals["net_unique_correct_rate"].append(
            (s[idx["seq_only_correct"]] - s[idx["t4_only_correct"]]) / total_seed_records
        )
    out = {}
    for k, v in vals.items():
        a = np.asarray(v, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) == 0:
            out[k + "_ci_lo"] = float("nan")
            out[k + "_ci_hi"] = float("nan")
        else:
            out[k + "_ci_lo"] = float(np.quantile(a, 0.025))
            out[k + "_ci_hi"] = float(np.quantile(a, 0.975))
    return out


def validate_inputs(root: Path, lock: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ip = {k: root / v["path"] for k, v in lock["authoritative_inputs"].items()}
    manifest = load_manifest(ip["manifest"])
    d1 = load_d1_thresholds(ip["d1_paired"])
    t4 = load_t4(ip["t4_oof"], d1, manifest)
    seq = load_sequence(ip["stage5a1_oof"], manifest)

    # Threshold must be constant within each immutable sequence outer fold.
    nu = seq.groupby(["backbone", "seed", "fold"])["threshold"].nunique()
    if (nu != 1).any():
        raise AuditError("Stage5A1 threshold is not constant within a backbone/seed/fold")
    return manifest, t4, seq


def self_test() -> None:
    y = np.array([1, 1, 0, 0], dtype=int)
    p1 = np.array([1, 0, 0, 1], dtype=int)
    m = target_mcc_from_binary(y, p1, 0.5)
    if abs(m) > 1e-12:
        raise AuditError(f"Synthetic target-MCC identity failed: {m}")
    if not math.isclose(ratio(2, 4), 0.5):
        raise AuditError("ratio self-test failed")

    d = pd.DataFrame({
        "t4_prob": [0.9, 0.2, 0.1, 0.8],
        "seq_prob": [0.8, 0.7, 0.2, 0.1],
        "label": [1, 1, 0, 0],
        "t4_pred": [1, 0, 0, 1],
        "seq_pred": [1, 1, 0, 0],
        "row_index": [0, 1, 2, 3],
        "seed": [101] * 4,
        "fold": [1] * 4,
    })
    d["t4_correct"] = (d.t4_pred == d.label).astype(int)
    d["seq_correct"] = (d.seq_pred == d.label).astype(int)
    d["t4_error"] = 1 - d.t4_correct
    d["seq_error"] = 1 - d.seq_correct
    d["both_correct"] = ((d.t4_correct == 1) & (d.seq_correct == 1)).astype(int)
    d["both_wrong"] = ((d.t4_correct == 0) & (d.seq_correct == 0)).astype(int)
    d["t4_only_correct"] = ((d.t4_correct == 1) & (d.seq_correct == 0)).astype(int)
    d["seq_only_correct"] = ((d.t4_correct == 0) & (d.seq_correct == 1)).astype(int)
    d["t4_fn"] = ((d.label == 1) & (d.t4_pred == 0)).astype(int)
    d["t4_fp"] = ((d.label == 0) & (d.t4_pred == 1)).astype(int)
    d["seq_fn"] = ((d.label == 1) & (d.seq_pred == 0)).astype(int)
    d["seq_fp"] = ((d.label == 0) & (d.seq_pred == 1)).astype(int)
    d["t4_fn_rescued"] = ((d.t4_fn == 1) & (d.seq_pred == 1)).astype(int)
    d["t4_fp_rescued"] = ((d.t4_fp == 1) & (d.seq_pred == 0)).astype(int)
    d["seq_fn_rescued"] = ((d.seq_fn == 1) & (d.t4_pred == 1)).astype(int)
    d["seq_fp_rescued"] = ((d.seq_fp == 1) & (d.t4_pred == 0)).astype(int)
    d["t4_error_rescued"] = d.seq_only_correct
    d["seq_error_rescued"] = d.t4_only_correct
    d["disagree"] = (d.t4_pred != d.seq_pred).astype(int)
    s = summarize_group(d, "SYNTH")
    if s["t4_error_rescued"] != 2 or s["t4_error_rescue_rate"] != 1.0:
        raise AuditError("rescue accounting self-test failed")
    print("ATTEMPT5 SEQUENCE COMPLEMENTARITY SELF-TEST: PASS")
    print("Target-MCC identity : PASS")
    print("Rescue accounting   : PASS")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    root = args.root.expanduser().resolve()
    lock = load_lock(root)
    manifest, t4, seq = validate_inputs(root, lock)

    # Exact matched alignment preflight for both mandatory sequence experts.
    aligned = {b: align_pair(t4, seq, b, manifest) for b in BACKBONES}
    if args.preflight_only:
        print("ATTEMPT5 SEQUENCE COMPLEMENTARITY PREFLIGHT: PASS")
        print("Development rows       :", EXPECTED_ROWS)
        print("Matched seeds          :", SEEDS)
        print("Records per expert pair:", EXPECTED_ROWS * len(SEEDS))
        print("Fold alignment         : EXACT")
        print("New model training     : NONE")
        print("Threshold fitting      : NONE")
        print("Protected benchmark    : NOT ACCESSED")
        return 0

    result_root = root / RESULT_REL
    audit_root = root / AUDIT_REL
    result_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)

    pair_rows = []
    seed_rows = []
    fold_rows = []
    aligned_rows = []

    for b in BACKBONES:
        a = aligned[b]
        pooled = summarize_group(a, b)
        pooled.update(bootstrap_cluster_rescue(a))
        seed_summaries = []
        for seed in SEEDS:
            g = a[a.seed == seed]
            r = summarize_group(g, b, seed=seed)
            seed_rows.append(r)
            seed_summaries.append(r)
            for fold in range(1, 6):
                gf = g[g.fold == fold]
                fold_rows.append(summarize_group(gf, b, seed=seed, fold=fold))

        pooled["median_seed_spearman"] = float(np.nanmedian([r["spearman_probability"] for r in seed_summaries]))
        pooled["min_seed_t4_error_rescue_rate"] = float(np.nanmin([r["t4_error_rescue_rate"] for r in seed_summaries]))
        pooled["max_seed_t4_error_rescue_rate"] = float(np.nanmax([r["t4_error_rescue_rate"] for r in seed_summaries]))
        pair_rows.append(pooled)

        keep = [
            "backbone", "seed", "fold", "row_index", "label",
            "t4_prob", "t4_threshold", "t4_pred",
            "seq_prob", "seq_threshold", "seq_pred",
            "t4_correct", "seq_correct", "both_correct", "both_wrong",
            "t4_only_correct", "seq_only_correct", "disagree",
            "t4_fn", "t4_fn_rescued", "t4_fp", "t4_fp_rescued",
        ] + [c for c in ["row_id", "sequence_sha256"] if c in a.columns]
        aligned_rows.append(a[keep])

    pair_df = pd.DataFrame(pair_rows)
    seed_df = pd.DataFrame(seed_rows).sort_values(["backbone", "seed"]).reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows).sort_values(["backbone", "seed", "fold"]).reset_index(drop=True)
    aligned_df = pd.concat(aligned_rows, ignore_index=True).sort_values(["backbone", "seed", "row_index"])

    # Predeclared descriptive prioritization only; not a fusion promotion.
    pair_df = pair_df.sort_values(
        ["t4_error_rescue_rate", "sequence_only_correct_rate", "median_seed_spearman", "backbone"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    pair_df.insert(0, "complementarity_rank", np.arange(1, len(pair_df) + 1))

    atomic_csv(result_root / "TABLE_SEQCOMP_PAIR_SUMMARY.csv", pair_df)
    atomic_csv(result_root / "TABLE_SEQCOMP_BY_SEED.csv", seed_df)
    atomic_csv(result_root / "TABLE_SEQCOMP_BY_FOLD.csv", fold_df)
    atomic_csv(result_root / "SEQCOMP_ALIGNED_OOF.csv", aligned_df)

    summary = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "decision": "COMPLEMENTARITY_AUDIT_COMPLETE_NO_FUSION_PROMOTION",
        "scientific_lock_payload_sha256": lock["lock_payload_sha256"],
        "development_rows": EXPECTED_ROWS,
        "matched_seeds": SEEDS,
        "matched_records_per_pair": EXPECTED_ROWS * len(SEEDS),
        "protected_benchmark_accessed": False,
        "new_model_training_performed": False,
        "new_threshold_fitting_performed": False,
        "hard_error_interpretation": lock["matched_scope"]["hard_error_interpretation"],
        "highest_complementarity_candidate": str(pair_df.iloc[0]["backbone"]),
        "candidate_ranking_is_promotion": False,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_unit": "unique development peptide row_index with all seed records retained",
        "pair_results": {
            str(r.backbone): {
                "pearson_probability": float(r.pearson_probability),
                "spearman_probability": float(r.spearman_probability),
                "median_seed_spearman": float(r.median_seed_spearman),
                "error_indicator_corr": float(r.error_indicator_corr),
                "t4_error_rescue_rate": float(r.t4_error_rescue_rate),
                "t4_error_rescue_rate_ci95": [float(r.t4_error_rescue_rate_ci_lo), float(r.t4_error_rescue_rate_ci_hi)],
                "t4_fn_rescue_rate": float(r.t4_fn_rescue_rate),
                "t4_fn_rescue_rate_ci95": [float(r.t4_fn_rescue_rate_ci_lo), float(r.t4_fn_rescue_rate_ci_hi)],
                "t4_fp_rescue_rate": float(r.t4_fp_rescue_rate),
                "t4_fp_rescue_rate_ci95": [float(r.t4_fp_rescue_rate_ci_lo), float(r.t4_fp_rescue_rate_ci_hi)],
                "sequence_only_correct_rate": float(r.sequence_only_correct_rate),
                "sequence_only_correct_rate_ci95": [float(r.sequence_only_correct_rate_ci_lo), float(r.sequence_only_correct_rate_ci_hi)],
                "net_unique_correct_rate": float(r.net_unique_correct_rate),
                "net_unique_correct_rate_ci95": [float(r.net_unique_correct_rate_ci_lo), float(r.net_unique_correct_rate_ci_hi)],
            }
            for r in pair_df.itertuples(index=False)
        },
        "next_action_guardrail": (
            "Do not fit a fusion model from this script. Review this locked audit first. "
            "Any fusion must be defined in a new pre-result scientific lock."
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "output_sha256": {},
    }
    for rel in [
        "TABLE_SEQCOMP_PAIR_SUMMARY.csv",
        "TABLE_SEQCOMP_BY_SEED.csv",
        "TABLE_SEQCOMP_BY_FOLD.csv",
        "SEQCOMP_ALIGNED_OOF.csv",
    ]:
        summary["output_sha256"][rel] = sha256_file(result_root / rel)
    atomic_json(audit_root / "ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json", summary)

    print("=" * 100)
    print("ATTEMPT-5 T4 × FROZEN-SEQUENCE COMPLEMENTARITY AUDIT")
    print("=" * 100)
    for r in pair_df.itertuples(index=False):
        print(
            f"{r.backbone}: Spearman={r.spearman_probability:.4f} | "
            f"T4-error rescue={r.t4_error_rescue_rate:.4f} "
            f"[{r.t4_error_rescue_rate_ci_lo:.4f},{r.t4_error_rescue_rate_ci_hi:.4f}] | "
            f"FN rescue={r.t4_fn_rescue_rate:.4f} | FP rescue={r.t4_fp_rescue_rate:.4f} | "
            f"seq-only={r.sequence_only_correct_rate:.4f}"
        )
    print()
    print("Highest complementarity candidate:", pair_df.iloc[0]["backbone"])
    print("Decision: COMPLEMENTARITY_AUDIT_COMPLETE_NO_FUSION_PROMOTION")
    print("New model training : NONE")
    print("Threshold fitting  : NONE")
    print("Protected benchmark: NOT ACCESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
