#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import pandas as pd
import attempt5_external_validation_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    aud = c.read_json(c.require(root / c.CANDIDATE_AUDIT_REL, "external candidate audit"))
    if aud.get("status") != "PASS":
        raise c.StageError("External candidate audit is not PASS")

    raw = c.require(root / c.RAW_REL)
    audited = c.require(root / c.AUDITED_REL)
    analysis = c.require(root / c.ANALYSIS_REL)

    if c.sha256_file(raw) != aud["raw_csv_sha256"]:
        raise c.StageError("External raw CSV changed after audit")
    if c.sha256_file(audited) != aud["audited_manifest_sha256"]:
        raise c.StageError("External audited manifest changed after audit")
    if c.sha256_file(analysis) != aud["analysis_manifest_sha256"]:
        raise c.StageError("External analysis manifest changed after audit")

    df = pd.read_csv(analysis)
    if len(df) == 0:
        raise c.StageError(
            "No external analysis-eligible records remain. Do not lock an empty external panel; "
            "document candidate incompatibility and proceed to final freeze/protected evaluation."
        )

    dep = c.load_deployment_lock(root)
    ch_lock, _ = c.load_challenge_context(root)

    lock = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scientific_purpose": "Frozen, decontaminated external experimental positive-panel evaluation.",
        "strict_primary_definition": "POSITIVE_CONFIRMED + canonical 20-aa + length 5-50 + linear/unmodified representation tier + no exact development/challenge overlap + no known legacy genealogy.",
        "exploratory_definition": "POSITIVE_CONFIRMED records passing decontamination but with molecular-form details not encoded by the primary-sequence representation; reported separately and never merged into strict primary.",
        "deployment_lock_payload_sha256": dep["lock_payload_sha256"],
        "challenge_lock_payload_sha256": ch_lock["lock_payload_sha256"],
        "artifact_sha256": {
            str(c.RAW_REL): c.sha256_file(raw),
            str(c.AUDITED_REL): c.sha256_file(audited),
            str(c.ANALYSIS_REL): c.sha256_file(analysis),
            str(c.CANDIDATE_AUDIT_REL): c.sha256_file(root / c.CANDIDATE_AUDIT_REL),
        },
        "analysis_rows": int(len(df)),
        "strict_primary_rows": int((df.effective_tier == "STRICT_PRIMARY").sum()),
        "exploratory_structural_mismatch_rows": int((df.effective_tier == "EXPLORATORY_STRUCTURAL_MISMATCH").sum()),
        "model_change_forbidden": True,
        "threshold_change_forbidden": True,
        "feature_change_forbidden": True,
        "external_tuning_forbidden": True,
        "protected_benchmark_accessed": False,
    }
    lock["lock_payload_sha256"] = c.canonical_hash(lock)
    c.atomic_json(root / c.LOCK_REL, lock)

    print("ATTEMPT5 EXTERNAL EXPERIMENTAL PANEL LOCK: CREATED")
    print(f"lock_payload_sha256        : {lock['lock_payload_sha256']}")
    print(f"Analysis rows              : {lock['analysis_rows']}")
    print(f"STRICT primary             : {lock['strict_primary_rows']}")
    print(f"Exploratory mismatch       : {lock['exploratory_structural_mismatch_rows']}")
    print("External tuning            : FORBIDDEN")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
