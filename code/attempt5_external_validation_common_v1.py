#!/usr/bin/env python3
from __future__ import annotations

import hashlib, json, math, os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import attempt5_deployment_challenge_common_v1 as d

STAGE = "attempt5_external_experimental_panel_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

RAW_REL = Path(f"inputs/{STAGE}/external_panel_raw.csv")
AUDIT_DIR = Path(f"audits/{STAGE}")
AUDITED_REL = AUDIT_DIR / "EXTERNAL_CANDIDATE_AUDITED_MANIFEST.csv"
ANALYSIS_REL = AUDIT_DIR / "EXTERNAL_ANALYSIS_MANIFEST.csv"
CANDIDATE_AUDIT_REL = AUDIT_DIR / "ATTEMPT5_EXTERNAL_CANDIDATE_AUDIT.json"

LOCK_REL = Path(f"locks/{STAGE}/ATTEMPT5_EXTERNAL_PANEL_LOCK_v1.0.json")

FEATURE_DIR = Path(f"cache/{STAGE}/external_fusion2121")
FUSION_REL = FEATURE_DIR / "EXTERNAL_FUSION2121_FLOAT32.npy"
FEATURE_AUDIT_REL = FEATURE_DIR / "EXTERNAL_FEATURE_AUDIT.json"

PRED_DIR = Path(f"results/{STAGE}/external_predictions")
PRED_REL = PRED_DIR / "EXTERNAL_FROZEN_PREDICTIONS.csv"
PRED_AUDIT_REL = PRED_DIR / "EXTERNAL_PREDICTION_AUDIT.json"

REPORT_DIR = Path(f"reports/{STAGE}")
ANALYSIS_AUDIT_REL = AUDIT_DIR / "ATTEMPT5_EXTERNAL_ANALYSIS_AUDIT.json"

ALLOWED_ROLES = {"POSITIVE_CONFIRMED", "COMPARATIVE_CONTROL", "EXCLUDE"}
ALLOWED_TIERS = {"STRICT_LINEAR_UNMODIFIED", "STRUCTURAL_MISMATCH_EXPLORATORY"}
ALLOWED_YN = {"YES", "NO"}

REQUIRED_COLUMNS = [
    "external_id","sequence","evidence_role","label",
    "source_name","source_year","source_record_id","source_reference",
    "sequence_evidence_reference","endpoint_summary","experimental_context",
    "molecular_form","terminal_modification","conformation",
    "representation_tier","known_legacy_genealogy","genealogy_basis",
    "provenance_notes","exclude_reason"
]

AA20 = set(d.AA20)

class StageError(RuntimeError):
    pass

def sha256_file(p: Path) -> str:
    return d.sha256_file(p)

def canonical_hash(o: Any) -> str:
    return d.canonical_hash(o)

def require(p: Path, label="file") -> Path:
    return d.require(p, label)

def read_json(p: Path) -> dict:
    return d.read_json(p)

def verify_self_hash(obj: dict, key: str) -> str:
    return d.verify_self_hash(obj, key)

def atomic_json(p: Path, o: Any):
    return d.atomic_json(p, o)

def atomic_csv(p: Path, df: pd.DataFrame):
    return d.atomic_csv(p, df)

def canonicalize(seq: str) -> str:
    return d.canonicalize(seq)

def validate_raw_schema(df: pd.DataFrame):
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise StageError(f"External raw CSV missing columns: {sorted(missing)}")
    if df["external_id"].astype(str).duplicated().any():
        raise StageError("external_id must be unique")
    roles = set(df["evidence_role"].astype(str))
    if not roles.issubset(ALLOWED_ROLES):
        raise StageError(f"Invalid evidence_role values: {sorted(roles-ALLOWED_ROLES)}")
    tiers = set(df["representation_tier"].astype(str))
    if not tiers.issubset(ALLOWED_TIERS):
        raise StageError(f"Invalid representation_tier values: {sorted(tiers-ALLOWED_TIERS)}")
    yn = set(df["known_legacy_genealogy"].astype(str))
    if not yn.issubset(ALLOWED_YN):
        raise StageError(f"known_legacy_genealogy must be YES/NO: {sorted(yn-ALLOWED_YN)}")

def load_project(root: Path):
    # Reuse the already-audited deployment common. This loads development data only.
    bio, parent_lock, parent_audit, bundle = d.load_parent(root)
    bio.check_env()
    return bio, parent_lock, parent_audit, bundle

def load_deployment_lock(root: Path):
    obj = read_json(require(root / d.DEPLOY_LOCK_REL, "deployment policy lock"))
    verify_self_hash(obj, "lock_payload_sha256")
    return obj

def load_challenge_context(root: Path):
    lock = read_json(require(root / d.CHALLENGE_LOCK_REL, "challenge corpus lock"))
    verify_self_hash(lock, "lock_payload_sha256")
    manifest = pd.read_csv(require(root / d.CHALLENGE_AUDITED_REL, "challenge audited manifest"))
    if "canonical_sequence" not in manifest.columns:
        raise StageError("Challenge audited manifest missing canonical_sequence")
    return lock, manifest

def support_against_development(bundle, seqs):
    idx, sim = d.challenge_support(
        bundle.manifest.canonical_sequence.astype(str).to_numpy(object),
        np.asarray(list(seqs), dtype=object)
    )
    row_ids = bundle.manifest.iloc[idx].row_id.astype(str).tolist()
    return idx, sim, row_ids

def deploy_strata(root: Path, sims):
    q = d.similarity_deployment_quartiles(root)
    return [d.deployment_stratum(float(x), q) for x in sims], q

def wilson(k, n):
    return d.wilson(int(k), int(n))

def self_test():
    df = pd.DataFrame([{
        "external_id":"X","sequence":"ACDEFG","evidence_role":"POSITIVE_CONFIRMED","label":"1",
        "source_name":"S","source_year":"2026","source_record_id":"R","source_reference":"D",
        "sequence_evidence_reference":"D","endpoint_summary":"E","experimental_context":"C",
        "molecular_form":"FREE_PEPTIDE","terminal_modification":"NONE","conformation":"LINEAR",
        "representation_tier":"STRICT_LINEAR_UNMODIFIED","known_legacy_genealogy":"NO",
        "genealogy_basis":"none","provenance_notes":"","exclude_reason":""
    }])
    validate_raw_schema(df)
    assert canonicalize(" acd efg ") == "ACDEFG"
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    print("ATTEMPT5 EXTERNAL EXPERIMENTAL PANEL COMMON SELF-TEST: PASS")
    print("Primary external tier       : STRICT_LINEAR_UNMODIFIED")
    print("Structural mismatch tier    : EXPLORATORY ONLY")
    print("Challenge/model tuning      : FORBIDDEN")
    print("Protected benchmark         : NOT ACCESSED")

if __name__ == "__main__":
    self_test()
