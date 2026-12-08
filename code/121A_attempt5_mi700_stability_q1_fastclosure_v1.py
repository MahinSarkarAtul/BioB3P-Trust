#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import attempt5_explanation_stability_common_v1 as c

AMEND_REL = Path(f"audits/{c.STAGE}/ATTEMPT5_EXPLANATION_RUNTIME_SCOPE_AMENDMENT_v1.0.json")
FAST_AUD_REL = Path(f"audits/{c.STAGE}/ATTEMPT5_EXPLANATION_MI_ONLY_FASTCLOSURE_AUDIT_v1.0.json")
FAST_REPORT_DIR = Path(f"reports/{c.STAGE}/mi_only_fastclosure")
DECISION = "MI700_STABILITY_CHARACTERIZED_GROUP_PERMUTATION_WITHDRAWN_NO_MODEL_CHANGE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_lock_artifacts(root, lock)
    h = lock["lock_payload_sha256"]
    mi = c.read_json(c.require(root / c.MI_AUDIT_REL))
    amend = c.read_json(c.require(root / AMEND_REL))
    if mi.get("status") != "PASS" or mi.get("lock_payload_sha256") != h:
        raise c.StageError("MI700 stability audit is not PASS/bound")
    if amend.get("status") != "PASS" or amend.get("lock_payload_sha256") != h:
        raise c.StageError("Runtime/scope amendment is not PASS/bound")
    if amend.get("decision") != "GROUP_PERMUTATION_WITHDRAWN_PRE_AGGREGATION_FOR_COMPUTE_EFFICIENCY":
        raise c.StageError("Unexpected amendment decision")

    mi_dir = root / c.MI_DIR
    feat = pd.read_csv(c.require(mi_dir / "TABLE_MI700_FEATURE_FREQUENCY.csv"))
    grp = pd.read_csv(c.require(mi_dir / "TABLE_MI700_GROUP_STABILITY.csv"))
    jac = pd.read_csv(c.require(mi_dir / "TABLE_MI700_PAIRWISE_JACCARD.csv"))
    top = pd.read_csv(c.require(mi_dir / "TABLE_MI700_TOP50_STABLE_RICHREP.csv"))

    report = root / FAST_REPORT_DIR
    report.mkdir(parents=True, exist_ok=True)
    c.atomic_csv(report / "TABLE_MI700_GROUP_STABILITY.csv", grp)
    c.atomic_csv(report / "TABLE_TOP20_STABLE_RICHREP_FEATURES.csv", top.head(20))

    core = feat.loc[feat["selected_folds"] == 25].copy()
    core_summary = pd.DataFrame([
        {"metric": "pairwise_jaccard_mean", "value": float(jac.jaccard.mean())},
        {"metric": "pairwise_jaccard_median", "value": float(jac.jaccard.median())},
        {"metric": "features_selected_25_of_25", "value": int(len(core))},
        {"metric": "core_fraction_of_MI700_budget", "value": float(len(core) / c.SELECTED_K)},
        {"metric": "richrep_selected_occurrence_share", "value": float(mi["summary"]["richrep_selected_occurrence_share"])},
        {"metric": "esm2_selected_occurrence_share", "value": float(mi["summary"]["esm2_selected_occurrence_share"])},
    ])
    c.atomic_csv(report / "TABLE_MI700_FASTCLOSURE_SUMMARY.csv", core_summary)

    c.configure_plot()
    import matplotlib.pyplot as plt

    g = grp.copy()
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    xx = np.arange(len(g))
    ax.bar(xx, g.eligible_adjusted_selection_enrichment.to_numpy(float))
    ax.axhline(1.0, linewidth=1.2, linestyle="--", label="Overall variance-eligible selection rate")
    ax.set_xticks(xx, g.group.tolist(), rotation=45, ha="right")
    ax.set_ylabel("Selection enrichment among variance-eligible dimensions")
    ax.set_title("Frozen MI700 Representation-Family Selection Stability")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_MI700_GROUP_SELECTION_STABILITY")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6.3))
    ax.hist(jac.jaccard.to_numpy(float), bins=20)
    ax.axvline(float(jac.jaccard.mean()), linestyle="--", label=f"Mean = {jac.jaccard.mean():.3f}")
    ax.set_xlabel("Pairwise Jaccard overlap of frozen MI700 selected sets")
    ax.set_ylabel("Fold-pair count")
    ax.set_title("Frozen MI700 Selection-Set Stability")
    ax.legend()
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_MI700_PAIRWISE_JACCARD")
    plt.close(fig)

    block = feat.groupby("block", as_index=False)["selected_folds"].sum()
    total = float(block.selected_folds.sum())
    block["selection_occurrence_share"] = block.selected_folds / total
    c.atomic_csv(report / "TABLE_MI700_BLOCK_SELECTION_SHARE.csv", block)
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    ax.bar(block.block.tolist(), block.selection_occurrence_share.to_numpy(float))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of all MI700 selection occurrences")
    ax.set_title("RichRep vs ESM2 Contribution to Frozen MI700 Selection")
    ax.grid(axis="y", alpha=.25)
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_MI700_RICHREP_ESM_SELECTION_SHARE")
    plt.close(fig)

    assets = {}
    for p in sorted(report.glob("*")):
        if p.is_file():
            assets[str(p.relative_to(root))] = {"sha256": c.sha256_file(p), "bytes": p.stat().st_size}

    audit = {
        "stage": c.STAGE,
        "fastclosure_version": "1.0.0",
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256": h,
        "amendment_payload_sha256": amend["amendment_payload_sha256"],
        "scientific_decision": DECISION,
        "retained_scope": "frozen MI700 selection-set stability only",
        "withdrawn_scope": "held-out group permutation reliance; incomplete and not scientifically interpreted",
        "summary": mi["summary"],
        "main_result": {
            "pairwise_jaccard_mean": float(jac.jaccard.mean()),
            "pairwise_jaccard_median": float(jac.jaccard.median()),
            "features_selected_all_25_folds": int(len(core)),
            "richrep_selected_occurrence_share": float(mi["summary"]["richrep_selected_occurrence_share"]),
            "esm2_selected_occurrence_share": float(mi["summary"]["esm2_selected_occurrence_share"]),
        },
        "partial_group_permutation_results_reported": False,
        "official_development_anchor_changed": False,
        "model_fitting_performed_by_fastclosure": False,
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
        "asset_sha256": assets,
    }
    c.atomic_json(root / FAST_AUD_REL, audit)

    print("ATTEMPT5 EXPLANATION MI-ONLY FAST CLOSURE: PASS")
    print(f"Pairwise Jaccard mean      : {float(jac.jaccard.mean()):.6f}")
    print(f"Pairwise Jaccard median    : {float(jac.jaccard.median()):.6f}")
    print(f"Features selected 25/25    : {len(core)}")
    print(f"RichRep selection share    : {float(mi['summary']['richrep_selected_occurrence_share']):.4f}")
    print(f"ESM2 selection share       : {float(mi['summary']['esm2_selected_occurrence_share']):.4f}")
    print("Group permutation result   : NOT REPORTED / WITHDRAWN")
    print(f"Scientific decision        : {DECISION}")
    print("Model/anchor change        : NO")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
