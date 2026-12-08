#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_external_validation_common_v1 as c

def summarize_positive(g):
    n = len(g)
    k = int(g.predicted_positive.sum())
    lo, hi = c.wilson(k, n)
    return {
        "n": n,
        "predicted_positive": k,
        "sensitivity_descriptive": k / n if n else float("nan"),
        "wilson95_low": lo,
        "wilson95_high": hi,
        "mean_probability": float(g.ensemble_probability.mean()) if n else float("nan"),
        "median_probability": float(g.ensemble_probability.median()) if n else float("nan"),
        "mean_margin": float(g.d1_logit_margin.mean()) if n else float("nan"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_self_hash(lock, "lock_payload_sha256")
    pa = c.read_json(c.require(root / c.PRED_AUDIT_REL))
    pred_path = c.require(root / c.PRED_REL)
    if pa.get("status") != "PASS" or pa.get("prediction_csv_sha256") != c.sha256_file(pred_path):
        raise c.StageError("External prediction audit drift")
    if pa.get("external_lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.StageError("External prediction not bound to current lock")

    df = pd.read_csv(pred_path)
    strict = df[df.effective_tier == "STRICT_PRIMARY"].copy()
    explor = df[df.effective_tier == "EXPLORATORY_STRUCTURAL_MISMATCH"].copy()

    strict_s = summarize_positive(strict)
    explor_s = summarize_positive(explor)

    report_dir = root / c.REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, s in [("STRICT_PRIMARY", strict_s), ("EXPLORATORY_STRUCTURAL_MISMATCH", explor_s)]:
        rr = {"tier": name}
        rr.update(s)
        rows.append(rr)
    summary_df = pd.DataFrame(rows)
    c.atomic_csv(report_dir / "TABLE_EXTERNAL_PANEL_SUMMARY.csv", summary_df)

    per_cols = [
        "external_id","canonical_sequence","source_name","source_year","source_record_id",
        "source_reference","effective_tier","development_top1_support_similarity",
        "deployment_support_stratum","ensemble_probability","predicted_positive","d1_logit_margin"
    ]
    c.atomic_csv(report_dir / "TABLE_EXTERNAL_PANEL_PER_RECORD.csv", df[per_cols].copy())

    audit = {
        "stage": c.STAGE,
        "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scientific_decision": "EXTERNAL_EXPERIMENTAL_PANEL_COMPLETE_NO_TUNING",
        "strict_primary": strict_s,
        "exploratory_structural_mismatch": explor_s,
        "claim_boundary": (
            "Positive-only experimental panel. Report predicted-positive fraction / sensitivity descriptively. "
            "Do not report AUROC, AUPRC, MCC, specificity, or population-level external accuracy without a valid negative class. "
            "Structural-mismatch tier is exploratory and must not be merged into the strict primary tier."
        ),
        "deployment_anchor_changed": False,
        "external_tuning_performed": False,
        "protected_benchmark_accessed": False,
        "prediction_csv_sha256": c.sha256_file(pred_path),
        "summary_table_sha256": c.sha256_file(report_dir / "TABLE_EXTERNAL_PANEL_SUMMARY.csv"),
        "per_record_table_sha256": c.sha256_file(report_dir / "TABLE_EXTERNAL_PANEL_PER_RECORD.csv"),
    }
    c.atomic_json(root / c.ANALYSIS_AUDIT_REL, audit)

    print("ATTEMPT5 EXTERNAL EXPERIMENTAL PANEL ANALYSIS/Q1: PASS")
    print(f"STRICT primary              : {strict_s['n']} | predicted-positive={strict_s['predicted_positive']}")
    print(f"Exploratory mismatch        : {explor_s['n']} | predicted-positive={explor_s['predicted_positive']}")
    print("Scientific decision         : EXTERNAL_EXPERIMENTAL_PANEL_COMPLETE_NO_TUNING")
    print("Deployment anchor changed   : NO")
    print("Protected benchmark         : NOT ACCESSED")

if __name__ == "__main__":
    main()
