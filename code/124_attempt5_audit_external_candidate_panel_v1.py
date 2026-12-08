#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_external_validation_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    c.self_test()
    raw_path = c.require(root / c.RAW_REL, "external raw candidate CSV")
    raw = pd.read_csv(raw_path, dtype=str).fillna("")
    c.validate_raw_schema(raw)

    _, _, _, bundle = c.load_project(root)
    challenge_lock, challenge = c.load_challenge_context(root)

    dev_seq_to_row = dict(zip(
        bundle.manifest.canonical_sequence.astype(str),
        bundle.manifest.row_id.astype(str)
    ))
    challenge_seq = set(challenge.canonical_sequence.astype(str))

    rows = []
    for r in raw.to_dict("records"):
        seq = c.canonicalize(r["sequence"])
        reasons = []
        role = r["evidence_role"]
        tier = r["representation_tier"]
        label_txt = str(r["label"]).strip()

        canonical_aa = bool(seq) and set(seq).issubset(c.AA20)
        length = len(seq)

        if not canonical_aa:
            reasons.append("NONCANONICAL_RESIDUE")
        if not (5 <= length <= 50):
            reasons.append("LENGTH_OUTSIDE_5_50")
        if role == "POSITIVE_CONFIRMED" and label_txt != "1":
            reasons.append("POSITIVE_ROLE_REQUIRES_LABEL_1")
        if role == "COMPARATIVE_CONTROL" and label_txt not in {"", "0", "1"}:
            reasons.append("INVALID_CONTROL_LABEL")
        if role == "EXCLUDE":
            reasons.append("SOURCE_PREDECLARED_EXCLUDE")

        exact_dev = seq in dev_seq_to_row
        if exact_dev:
            reasons.append("EXACT_DEVELOPMENT_OVERLAP")

        exact_challenge = seq in challenge_seq
        if exact_challenge:
            reasons.append("EXACT_CHALLENGE_OVERLAP")

        legacy = r["known_legacy_genealogy"] == "YES"
        if legacy:
            reasons.append("KNOWN_LEGACY_GENEALOGY")

        if tier == "STRUCTURAL_MISMATCH_EXPLORATORY":
            # This does not automatically discard the record, but it cannot enter
            # the strict primary external tier.
            primary_eligible = False
        else:
            primary_eligible = True

        hard_exclude = any(x in reasons for x in [
            "NONCANONICAL_RESIDUE","LENGTH_OUTSIDE_5_50",
            "POSITIVE_ROLE_REQUIRES_LABEL_1","INVALID_CONTROL_LABEL",
            "SOURCE_PREDECLARED_EXCLUDE","EXACT_DEVELOPMENT_OVERLAP",
            "EXACT_CHALLENGE_OVERLAP","KNOWN_LEGACY_GENEALOGY"
        ])

        if hard_exclude:
            effective_tier = "EXCLUDE"
            analysis_eligible = False
        elif role != "POSITIVE_CONFIRMED":
            effective_tier = "CONTROL_ONLY"
            analysis_eligible = False
        elif primary_eligible:
            effective_tier = "STRICT_PRIMARY"
            analysis_eligible = True
        else:
            effective_tier = "EXPLORATORY_STRUCTURAL_MISMATCH"
            analysis_eligible = True

        rr = dict(r)
        rr.update({
            "canonical_sequence": seq,
            "sequence_sha256": c.d.sequence_sha(seq),
            "length": length,
            "canonical_aa": canonical_aa,
            "exact_development_overlap": exact_dev,
            "development_overlap_row_id": dev_seq_to_row.get(seq, ""),
            "exact_challenge_overlap": exact_challenge,
            "challenge_lock_payload_sha256": challenge_lock["lock_payload_sha256"],
            "effective_tier": effective_tier,
            "analysis_eligible": analysis_eligible,
            "effective_exclude_reason": ";".join(reasons)
        })
        rows.append(rr)

    aud = pd.DataFrame(rows)

    # Fail closed on same exact sequence receiving conflicting positive/control roles.
    for seq, g in aud.groupby("canonical_sequence"):
        if len(g) > 1:
            roles = set(g.evidence_role.astype(str))
            labels = set(g.label.astype(str))
            if len(roles) > 1 or len(labels - {""}) > 1:
                raise c.StageError(f"Conflicting external evidence for exact sequence {seq}")

    eligible = aud[aud.analysis_eligible == True].copy()
    if len(eligible):
        idx, sims, row_ids = c.support_against_development(bundle, eligible.canonical_sequence.tolist())
        strata, q = c.deploy_strata(root, sims)
        eligible["development_top1_support_similarity"] = sims
        eligible["development_top1_neighbor_row_id"] = row_ids
        eligible["deployment_support_stratum"] = strata
        support_q = q
    else:
        eligible["development_top1_support_similarity"] = pd.Series(dtype=float)
        eligible["development_top1_neighbor_row_id"] = pd.Series(dtype=str)
        eligible["deployment_support_stratum"] = pd.Series(dtype=str)
        support_q = c.d.similarity_deployment_quartiles(root)

    # Add support fields back to audited rows.
    aud["development_top1_support_similarity"] = np.nan
    aud["development_top1_neighbor_row_id"] = ""
    aud["deployment_support_stratum"] = ""
    if len(eligible):
        emap = eligible.set_index("external_id")
        for i, r in aud.iterrows():
            eid = r["external_id"]
            if eid in emap.index:
                aud.at[i, "development_top1_support_similarity"] = float(emap.loc[eid, "development_top1_support_similarity"])
                aud.at[i, "development_top1_neighbor_row_id"] = str(emap.loc[eid, "development_top1_neighbor_row_id"])
                aud.at[i, "deployment_support_stratum"] = str(emap.loc[eid, "deployment_support_stratum"])

    c.atomic_csv(root / c.AUDITED_REL, aud)
    c.atomic_csv(root / c.ANALYSIS_REL, eligible)

    counts = aud.effective_tier.value_counts().to_dict()
    audit = {
        "stage": c.STAGE,
        "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "raw_csv_sha256": c.sha256_file(raw_path),
        "raw_rows": int(len(raw)),
        "strict_primary_rows": int((aud.effective_tier == "STRICT_PRIMARY").sum()),
        "exploratory_structural_mismatch_rows": int((aud.effective_tier == "EXPLORATORY_STRUCTURAL_MISMATCH").sum()),
        "control_only_rows": int((aud.effective_tier == "CONTROL_ONLY").sum()),
        "excluded_rows": int((aud.effective_tier == "EXCLUDE").sum()),
        "effective_tier_counts": {str(k): int(v) for k,v in counts.items()},
        "exact_development_overlap_rows": int(aud.exact_development_overlap.astype(bool).sum()),
        "exact_challenge_overlap_rows": int(aud.exact_challenge_overlap.astype(bool).sum()),
        "known_legacy_genealogy_rows": int((aud.known_legacy_genealogy == "YES").sum()),
        "support_quartiles": support_q,
        "model_predictions_accessed": False,
        "challenge_predictions_accessed": False,
        "protected_benchmark_accessed": False,
        "audited_manifest_sha256": c.sha256_file(root / c.AUDITED_REL),
        "analysis_manifest_sha256": c.sha256_file(root / c.ANALYSIS_REL),
    }
    c.atomic_json(root / c.CANDIDATE_AUDIT_REL, audit)

    print("ATTEMPT5 EXTERNAL CANDIDATE AUDIT: PASS")
    print(f"Raw candidate rows          : {len(raw)}")
    print(f"STRICT primary              : {audit['strict_primary_rows']}")
    print(f"Exploratory mismatch        : {audit['exploratory_structural_mismatch_rows']}")
    print(f"Control-only                : {audit['control_only_rows']}")
    print(f"Excluded                    : {audit['excluded_rows']}")
    print(f"Exact development overlap   : {audit['exact_development_overlap_rows']} -> EXCLUDED")
    print(f"Exact challenge overlap     : {audit['exact_challenge_overlap_rows']} -> EXCLUDED")
    print(f"Known legacy genealogy      : {audit['known_legacy_genealogy_rows']} -> EXCLUDED")
    print("Model predictions           : NOT ACCESSED")
    print("Protected benchmark         : NOT ACCESSED")

if __name__ == "__main__":
    main()
