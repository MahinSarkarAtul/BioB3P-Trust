#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from attempt5_asymfusion_common_v1 import *


def require_results(root: Path):
    audp = require_file(root, AUDIT_REL / "ATTEMPT5_ASYMFUSION_AUDIT_SUMMARY.json", "fusion audit")
    aud = read_json(audp)
    if aud.get("status") != "PASS":
        raise FusionError("Fusion audit is not PASS")
    if aud.get("protected_benchmark_accessed") is not False:
        raise FusionError("Fusion audit provenance guard failed")
    paths = {
        "fold": root / RESULT_REL / "TABLE_ASYMFUSION_PAIRED_OUTER.csv",
        "oof": root / RESULT_REL / "ASYMFUSION_OOF_PREDICTIONS.csv",
        "params": root / RESULT_REL / "TABLE_ASYMFUSION_F2_PARAMETERS.csv",
        "summary": root / RESULT_REL / "TABLE_ASYMFUSION_BRANCH_SUMMARY.csv",
        "seed": root / RESULT_REL / "TABLE_ASYMFUSION_BY_SEED.csv",
    }
    for k, p in paths.items():
        if not p.is_file():
            raise FusionError(f"Missing fusion result {p}")
        if aud["output_sha256"].get(k) != sha256_file(p):
            raise FusionError(f"Fusion result hash mismatch {p}")
    return aud, paths


def savefig_all(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")


def bold_ticks(ax):
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontweight("bold")


def write_tex_table(df: pd.DataFrame, path: Path, caption: str, label: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tex = df.to_latex(index=False, escape=True)
    body = (
        "\\begin{table}[t]\n\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\footnotesize\n"
        + tex
        + "\\end{table}\n"
    )
    path.write_text(body, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    aud, paths = require_results(root)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
    })

    fold = pd.read_csv(paths["fold"])
    params = pd.read_csv(paths["params"])
    summary = pd.read_csv(paths["summary"])
    seed = pd.read_csv(paths["seed"])

    report = root / REPORT_REL
    tables = report / "tables"
    figures = report / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    labels = {
        "F0_T4_D1": "F0: T4+D1",
        "F1_EQUAL_MARGIN": "F1: equal-margin",
        "F2_ASYM_NEGCONF": "F2: asymmetric NC",
    }

    # Manuscript summary table.
    ms = summary.copy()
    ms["Model"] = ms.branch.map(labels)
    keep = [
        "Model",
        "target_mcc_mean", "target_mcc_sd",
        "auroc_mean", "auroc_sd",
        "target_auprc_mean", "target_auprc_sd",
        "sensitivity_mean", "specificity_mean",
        "balanced_accuracy_mean",
    ]
    ms = ms[keep]
    for c in keep[1:]:
        ms[c] = ms[c].map(lambda x: f"{float(x):.3f}")
    atomic_csv(tables / "TABLE_Q1_ASYMFUSION_PRIMARY.csv", ms)
    write_tex_table(
        ms,
        tables / "TABLE_Q1_ASYMFUSION_PRIMARY.tex",
        (
            "Three-seed matched outer-fold evaluation of the frozen T4+D1 reference, "
            "a fixed equal-margin fusion sanity baseline, and the predeclared "
            "T4-anchored one-sided E2_150 negative-confirmation fusion. "
            "Values summarize 15 outer evaluations."
        ),
        "tab:asymfusion_primary",
    )

    # Paired F2-F0 table.
    f0 = fold[fold.branch == "F0_T4_D1"].sort_values(["seed","outer_fold"]).reset_index(drop=True)
    f2 = fold[fold.branch == "F2_ASYM_NEGCONF"].sort_values(["seed","outer_fold"]).reset_index(drop=True)
    paired = f0[["seed","outer_fold"]].copy()
    for m in ["target_mcc","auroc","target_auprc","sensitivity","specificity","balanced_accuracy"]:
        paired[f"F0_{m}"] = f0[m].to_numpy(float)
        paired[f"F2_{m}"] = f2[m].to_numpy(float)
        paired[f"delta_{m}"] = paired[f"F2_{m}"] - paired[f"F0_{m}"]
    paired = paired.merge(params[["seed","outer_fold","gamma","F2_threshold"]], on=["seed","outer_fold"], how="left", validate="one_to_one")
    atomic_csv(tables / "TABLE_Q1_ASYMFUSION_PAIRED_F2_VS_F0.csv", paired)
    tex = paired.copy()
    for c in tex.columns:
        if c not in {"seed","outer_fold"}:
            tex[c] = tex[c].map(lambda x: f"{float(x):.3f}")
    write_tex_table(
        tex,
        tables / "TABLE_Q1_ASYMFUSION_PAIRED_F2_VS_F0.tex",
        "Paired fold-level comparison of the predeclared F2 asymmetric negative-confirmation fusion against the frozen F0 T4+D1 anchor.",
        "tab:asymfusion_paired",
    )

    # Figure 1 — paired target MCC.
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    x = np.arange(len(paired))
    ax.axhline(0.0, linewidth=1.2)
    ax.bar(x, paired.delta_target_mcc.to_numpy(float))
    ax.set_xticks(x, [f"{s}/{f}" for s,f in zip(paired.seed, paired.outer_fold)], rotation=45, ha="right")
    ax.set_ylabel("Δ target-MCC (F2 − F0)")
    ax.set_xlabel("Seed / outer fold")
    ax.set_title("Fold-wise Effect of T4-Anchored Negative-Confirmation Fusion")
    ax.grid(True, axis="y", alpha=0.25)
    bold_ticks(ax)
    savefig_all(fig, figures / "FIG_Q1_ASYMFUSION_TARGET_MCC_DELTA")
    plt.close(fig)

    # Figure 2 — operating points.
    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    for branch in BRANCHES:
        g = fold[fold.branch == branch]
        ax.scatter(g.specificity, g.sensitivity, label=labels[branch], alpha=0.8)
        ax.scatter([g.specificity.mean()], [g.sensitivity.mean()], marker="X", s=160)
    ax.set_xlabel("Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Outer-Fold Operating Points")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    bold_ticks(ax)
    savefig_all(fig, figures / "FIG_Q1_ASYMFUSION_OPERATING_POINTS")
    plt.close(fig)

    # Figure 3 — gamma by fold.
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    p = params.sort_values(["seed","outer_fold"]).reset_index(drop=True)
    x = np.arange(len(p))
    ax.bar(x, p.gamma.to_numpy(float))
    ax.set_xticks(x, [f"{s}/{f}" for s,f in zip(p.seed, p.outer_fold)], rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Seed / outer fold")
    ax.set_ylabel("Fitted negative-confirmation strength γ")
    ax.set_title("Stability of the One-Parameter Asymmetric Correction")
    ax.grid(True, axis="y", alpha=0.25)
    bold_ticks(ax)
    savefig_all(fig, figures / "FIG_Q1_ASYMFUSION_GAMMA")
    plt.close(fig)

    # Figure 4 — seed-level target MCC.
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    xpos = np.arange(len(SEEDS))
    width = 0.24
    for i, branch in enumerate(BRANCHES):
        g = seed[seed.branch == branch].set_index("seed").loc[SEEDS]
        ax.bar(xpos + (i-1)*width, g.target_mcc_mean.to_numpy(float), width=width, label=labels[branch])
    ax.set_xticks(xpos, [str(s) for s in SEEDS])
    ax.set_xlabel("Seed")
    ax.set_ylabel("Mean target-MCC across 5 outer folds")
    ax.set_title("Seed-Level Reproducibility")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    bold_ticks(ax)
    savefig_all(fig, figures / "FIG_Q1_ASYMFUSION_BY_SEED")
    plt.close(fig)

    # Figure 5 — heatmap-like 3x5 primary delta using imshow with identical fixed scale around zero.
    mat = paired.pivot(index="seed", columns="outer_fold", values="delta_target_mcc").loc[SEEDS, range(1,6)].to_numpy(float)
    lim = max(0.01, float(np.max(np.abs(mat))))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    im = ax.imshow(mat, aspect="auto", vmin=-lim, vmax=lim)
    ax.set_xticks(range(5), [str(i) for i in range(1,6)])
    ax.set_yticks(range(3), [str(s) for s in SEEDS])
    ax.set_xlabel("Outer fold")
    ax.set_ylabel("Seed")
    ax.set_title("F2 − F0 Target-MCC Across Matched Partitions")
    for i in range(3):
        for j in range(5):
            ax.text(j, i, f"{mat[i,j]:+.3f}", ha="center", va="center", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Δ target-MCC")
    bold_ticks(ax)
    savefig_all(fig, figures / "FIG_Q1_ASYMFUSION_DELTA_HEATMAP")
    plt.close(fig)

    # Human-readable report.
    pdec = aud["promotion"]
    ci = aud["bootstrap_primary_delta"]["ci95"]
    report_txt = f"""BioB3P-Trust — Attempt-5 T4-Anchored Asymmetric Fusion Q1 Report

Scientific lock:
  {aud['lock_payload_sha256']}

Promotable branch:
  F2_ASYM_NEGCONF

F1 status:
  Descriptive sanity baseline only; not promotable by the scientific lock.

Primary F2 vs F0:
  Mean target-MCC delta: {pdec['mean_delta_target_mcc']:+.6f}
  Fold wins: {pdec['fold_wins']}/15
  Seed wins: {pdec['seed_wins']}/3
  Mean AUROC delta: {pdec['mean_delta_auroc']:+.6f}
  Mean target-AUPRC delta: {pdec['mean_delta_target_auprc']:+.6f}
  Mean sensitivity delta: {pdec['mean_delta_sensitivity']:+.6f}
  Cluster-bootstrap target-MCC delta CI95: [{ci[0]:+.6f}, {ci[1]:+.6f}]

Decision:
  {aud['decision']}

Protected benchmark:
  NOT ACCESSED
"""
    (report / "ASYMFUSION_Q1_REPORT.txt").write_text(report_txt, encoding="utf-8")

    # Asset manifest after all assets exist.
    assets = []
    for pth in sorted(report.rglob("*")):
        if pth.is_file() and pth.name != "Q1_ASSET_MANIFEST.csv":
            assets.append({
                "path": str(pth.relative_to(report)),
                "bytes": pth.stat().st_size,
                "sha256": sha256_file(pth),
            })
    atomic_csv(report / "Q1_ASSET_MANIFEST.csv", pd.DataFrame(assets))

    print("=" * 112)
    print("ATTEMPT5 ASYMMETRIC FUSION Q1 ASSETS: PASS")
    print("=" * 112)
    print("Decision :", aud["decision"])
    print("Tables   : CSV + LaTeX")
    print("Figures  : 600-DPI PNG + vector PDF/SVG")
    print("Assets   :", len(assets))
    print("Protected benchmark: NOT ACCESSED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FusionError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        raise SystemExit(2)
