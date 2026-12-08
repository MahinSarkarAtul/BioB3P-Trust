#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

ROOT_DEFAULT = Path.home() / "BioB3P_Trust"
STAGE = "attempt5_external_experimental_panel_v1"

AUDIT_REL = Path(f"audits/{STAGE}/ATTEMPT5_EXTERNAL_CANDIDATE_AUDIT.json")
ANALYSIS_REL = Path(f"audits/{STAGE}/EXTERNAL_ANALYSIS_MANIFEST.csv")
RAW_REL = Path(f"inputs/{STAGE}/external_panel_raw.csv")
OUT_REL = Path(f"audits/{STAGE}/ATTEMPT5_EXTERNAL_NO_STRICT_PANEL_CLOSURE_v1.0.json")

PRED_REL = Path(f"results/{STAGE}/external_predictions/EXTERNAL_FROZEN_PREDICTIONS.csv")
PRED_AUDIT_REL = Path(f"results/{STAGE}/external_predictions/EXTERNAL_PREDICTION_AUDIT.json")

class StageError(RuntimeError):
    pass

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def canonical_hash(o) -> str:
    return hashlib.sha256(
        json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode()
    ).hexdigest()

def atomic_json(p: Path, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(o, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if p.exists():
        if p.read_text() == raw:
            return
        raise StageError(f"Refusing to overwrite non-identical closure: {p}")
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw)
    os.replace(tmp, p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    audit_path = root / AUDIT_REL
    raw_path = root / RAW_REL
    analysis_path = root / ANALYSIS_REL

    for p in (audit_path, raw_path, analysis_path):
        if not p.is_file():
            raise StageError(f"Missing required external-candidate artifact: {p}")

    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "PASS":
        raise StageError("External candidate audit is not PASS")

    strict_n = int(audit.get("strict_primary_rows", -1))
    exploratory_n = int(audit.get("exploratory_structural_mismatch_rows", -1))
    excluded_n = int(audit.get("excluded_rows", -1))

    if strict_n != 0:
        raise StageError(
            f"Strict external records exist ({strict_n}); this no-panel closure is not applicable."
        )

    if audit.get("model_predictions_accessed") is not False:
        raise StageError("Candidate audit says model predictions were accessed")
    if audit.get("protected_benchmark_accessed") is not False:
        raise StageError("Candidate audit says protected benchmark was accessed")

    forbidden = [root / PRED_REL, root / PRED_AUDIT_REL]
    existing = [str(p) for p in forbidden if p.exists()]
    if existing:
        raise StageError(
            "External prediction artifacts already exist; cannot claim pre-prediction closure:\n"
            + "\n".join(existing)
        )

    if sha256_file(raw_path) != audit.get("raw_csv_sha256"):
        raise StageError("external_panel_raw.csv changed after candidate audit")

    closure = {
        "stage": STAGE,
        "version": "1.0.0",
        "status": "CLOSED_WITHOUT_EXTERNAL_PREDICTION",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scientific_decision": "NO_STRICT_SEQUENCE_COMPATIBLE_INDEPENDENT_EXTERNAL_PANEL_AVAILABLE",
        "reason": (
            "The pre-prediction audit retained zero STRICT primary records. "
            "Only structurally mismatched exploratory positives remained; the other candidates "
            "were excluded by exact development overlap and/or known legacy genealogy. "
            "The external route is therefore closed without model prediction rather than promoted "
            "from a non-independent or representation-mismatched panel."
        ),
        "strict_primary_rows": strict_n,
        "exploratory_structural_mismatch_rows": exploratory_n,
        "excluded_rows": excluded_n,
        "exact_development_overlap_rows": int(audit.get("exact_development_overlap_rows", 0)),
        "exact_challenge_overlap_rows": int(audit.get("exact_challenge_overlap_rows", 0)),
        "known_legacy_genealogy_rows": int(audit.get("known_legacy_genealogy_rows", 0)),
        "raw_csv_sha256": sha256_file(raw_path),
        "candidate_audit_sha256": sha256_file(audit_path),
        "analysis_manifest_sha256": sha256_file(analysis_path),
        "external_prediction_performed": False,
        "external_model_tuning_performed": False,
        "deployment_anchor_changed": False,
        "protected_benchmark_accessed": False,
        "next_stage": "FINAL_IMMUTABLE_PREPROTECTED_FREEZE_THEN_ONE_PROTECTED_85_PLUS_85_OPENING",
        "claim_boundary": (
            "Do not report the three structural-mismatch candidates as strict external validation. "
            "They may be described only as candidate records excluded from the strict external tier."
        ),
    }
    closure["closure_payload_sha256"] = canonical_hash(closure)
    atomic_json(root / OUT_REL, closure)

    print("ATTEMPT5 EXTERNAL NO-STRICT-PANEL CLOSURE: PASS")
    print(f"STRICT primary              : {strict_n}")
    print(f"Exploratory mismatch        : {exploratory_n} -> NOT PREDICTED")
    print(f"Excluded                    : {excluded_n}")
    print(f"Exact development overlap   : {closure['exact_development_overlap_rows']} -> EXCLUDED")
    print(f"Known legacy genealogy      : {closure['known_legacy_genealogy_rows']} -> EXCLUDED")
    print("External prediction         : NOT PERFORMED")
    print("Deployment anchor changed   : NO")
    print("Protected benchmark         : NOT ACCESSED")
    print("Scientific decision         : NO_STRICT_SEQUENCE_COMPATIBLE_INDEPENDENT_EXTERNAL_PANEL_AVAILABLE")
    print(f"Closure payload SHA256      : {closure['closure_payload_sha256']}")

if __name__ == "__main__":
    main()
