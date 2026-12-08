#!/usr/bin/env python3
"""RAIC v2 Stage 0: zero-new-inference DistPFN prior-effect diagnostic + Q1 assets."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
import attempt5_raic_next_v2 as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=V.ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        V.pure_self_test(); print("ATTEMPT5 RAIC V2 STAGE0 SELF-TEST: PASS"); return 0
    root = a.root.expanduser().resolve(); lock = V.load_v2_lock(root)
    bio, b, env, ckpt = V.load_project(root)

    outdir = root / V.STAGE0_RESULT_DIR; repdir = root / V.STAGE0_REPORT_DIR
    outdir.mkdir(parents=True, exist_ok=True); repdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in V.R1.SEEDS:
        for fold in range(1, 6):
            tr, va = V.fold_rows(b, seed, fold)
            p = V.global_t4_outer(b, seed, fold, va)
            td1 = V.d1_threshold(b, seed, fold)
            pdist = V.distpfn_official(p, b.y[tr])
            m_raw = bio.metrics(b.y[va], p, 0.5)
            m_d1 = bio.metrics(b.y[va], p, td1)
            m_dist = bio.metrics(b.y[va], pdist, 0.5)
            # Binary DistPFN is a strictly monotone transform for fixed fold priors;
            # ranking metrics therefore should be invariant apart from numerical ties.
            if abs(m_dist["auroc"] - m_raw["auroc"]) > 1e-12 or abs(m_dist["auprc"] - m_raw["auprc"]) > 1e-12:
                raise V.V2Error(f"Unexpected DistPFN ranking drift seed={seed} fold={fold}")
            for arm, mm in [("T4_RAW_0p5", m_raw), ("T4_D1", m_d1), ("T4_DISTPFN_0p5", m_dist)]:
                row = {"seed": seed, "outer_fold": fold, "arm": arm}
                row.update(mm); rows.append(row)
    df = pd.DataFrame(rows)
    detail = outdir / "TABLE_RAIC_STAGE0_25FOLD_METRICS.csv"; V.atomic_csv(detail, df)

    metrics = ["target_mcc", "mcc", "auprc", "auroc", "sensitivity", "specificity", "balanced_accuracy", "brier_balanced"]
    summ = []
    for arm, g in df.groupby("arm", sort=False):
        r = {"arm": arm, "folds": len(g)}
        for m in metrics:
            r[f"{m}_mean"] = float(g[m].mean()); r[f"{m}_sd"] = float(g[m].std(ddof=1))
        summ.append(r)
    sdf = pd.DataFrame(summ)
    summary = repdir / "TABLE_RAIC_STAGE0_Q1_SUMMARY.csv"; V.atomic_csv(summary, sdf)
    V.dataframe_to_latex(sdf, repdir / "TABLE_RAIC_STAGE0_Q1_SUMMARY.tex",
        "Prior-effect diagnostic across 25 frozen T4 outer folds. DistPFN uses the published test-time posterior adjustment; D1 is the already-promoted BioB3P-Trust operating policy.",
        "tab:raic_stage0_prior")

    # Pairwise deltas relative to frozen D1 for decision metrics.
    piv = df.pivot(index=["seed","outer_fold"], columns="arm", values=["target_mcc","sensitivity","specificity","balanced_accuracy"]).reset_index()
    flat = pd.DataFrame({"seed": piv[("seed","")].astype(int), "outer_fold": piv[("outer_fold","")].astype(int)})
    for m in ["target_mcc","sensitivity","specificity","balanced_accuracy"]:
        flat[f"delta_{m}_DISTPFN_minus_D1"] = piv[(m,"T4_DISTPFN_0p5")] - piv[(m,"T4_D1")]
    V.atomic_csv(repdir / "TABLE_RAIC_STAGE0_DISTPFN_MINUS_D1.csv", flat)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V.configure_plot()
    # Figure 1: paired target-MCC across 25 folds.
    dd = df.pivot_table(index=["seed","outer_fold"], columns="arm", values="target_mcc").reset_index()
    x = np.arange(len(dd))
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(x, dd["T4_D1"], marker="o", markersize=3, linewidth=1.2, label="Frozen T4 + D1")
    ax.plot(x, dd["T4_DISTPFN_0p5"], marker="s", markersize=3, linewidth=1.2, label="T4 + DistPFN")
    ax.set_xlabel("Paired outer fold (25 total)"); ax.set_ylabel("Target-prior MCC (π*=0.50)")
    ax.set_title("Stage 0 — Prior correction without retrieval")
    ax.legend(frameon=False); ax.grid(alpha=.2)
    V.save_figure(fig, root / V.STAGE0_FIG_DIR / "FIG_RAIC_STAGE0_TARGET_MCC")
    plt.close(fig)

    # Figure 2: operating-point deltas DistPFN minus D1.
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axhline(0.0, linewidth=1.0)
    ax.plot(x, flat["delta_sensitivity_DISTPFN_minus_D1"], marker="o", markersize=3, label="Δ sensitivity")
    ax.plot(x, flat["delta_specificity_DISTPFN_minus_D1"], marker="s", markersize=3, label="Δ specificity")
    ax.set_xlabel("Paired outer fold (25 total)"); ax.set_ylabel("DistPFN − D1")
    ax.set_title("Stage 0 — Operating-point shift relative to frozen D1")
    ax.legend(frameon=False); ax.grid(alpha=.2)
    V.save_figure(fig, root / V.STAGE0_FIG_DIR / "FIG_RAIC_STAGE0_OPERATING_POINT_DELTA")
    plt.close(fig)

    report = {
        "stage": "attempt5_raic_v2_stage0", "version": V.VERSION, "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "v2_lock_payload_sha256": lock["lock_payload_sha256"],
        "protected_benchmark_accessed": False,
        "new_tabpfn_inference": False,
        "distpfn_source": "official DistPFN repository formula; binary specialization",
        "ranking_invariance_check": "PASS in all 25 folds",
        "artifacts": {
            str(detail.relative_to(root)): V.sha256_file(detail),
            str(summary.relative_to(root)): V.sha256_file(summary),
        },
    }
    report["report_payload_sha256"] = V.canonical_hash(report)
    V.atomic_json(repdir / "ATTEMPT5_RAIC_V2_STAGE0_REPORT.json", report)
    print("="*100)
    print("ATTEMPT5 RAIC V2 STAGE0 DISTPFN DIAGNOSTIC: PASS")
    print("25/25 frozen T4 outer folds analyzed; new TabPFN inference: FALSE")
    print(summary)
    print("next: python code/159_attempt5_raic_stageA_gate_v2.py")
    return 0

if __name__ == "__main__": raise SystemExit(main())
