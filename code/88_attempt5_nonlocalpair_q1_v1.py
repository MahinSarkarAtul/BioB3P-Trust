#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from attempt5_nonlocalpair_common_v1 import *


def bootstrap_delta(pred: pd.DataFrame, candidate: str, reference: str, reps: int = 5000) -> dict:
    rows = sorted(pred.row_index.astype(int).unique())
    rid_to_pos = {r: i for i, r in enumerate(rows)}
    n = len(rows)
    if n != EXPECTED_ROWS:
        raise GateError(f"Bootstrap requires {EXPECTED_ROWS} unique peptides, found {n}")

    contrib = {}
    for br in (candidate, reference):
        arr = np.zeros((n, 4), dtype=np.int32)  # tp,tn,fp,fn accumulated across seeds
        for r in pred.itertuples(index=False):
            i = rid_to_pos[int(r.row_index)]
            y = int(r.label)
            yp = int(getattr(r, f"{br}_prediction"))
            if y == 1 and yp == 1: arr[i, 0] += 1
            elif y == 0 and yp == 0: arr[i, 1] += 1
            elif y == 0 and yp == 1: arr[i, 2] += 1
            elif y == 1 and yp == 0: arr[i, 3] += 1
        contrib[br] = arr

    def tmcc_from_counts(c):
        tp, tn, fp, fn = map(float, c)
        se = tp / (tp + fn) if tp + fn else 0.0
        sp = tn / (tn + fp) if tn + fp else 0.0
        return bio.target_mcc(se, sp, TARGET_PRIOR)

    obs = tmcc_from_counts(contrib[candidate].sum(axis=0)) - tmcc_from_counts(contrib[reference].sum(axis=0))
    rng = np.random.default_rng(20260828)
    vals = np.empty(reps, dtype=float)
    for b in range(reps):
        ix = rng.integers(0, n, size=n)
        ca = contrib[candidate][ix].sum(axis=0)
        cr = contrib[reference][ix].sum(axis=0)
        vals[b] = tmcc_from_counts(ca) - tmcc_from_counts(cr)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {
        "candidate": candidate,
        "reference": reference,
        "replicates": reps,
        "random_seed": 20260828,
        "unit": "unique development peptide row_index; retain all available seed OOF records",
        "observed_pooled_target_mcc_delta": float(obs),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "positive_fraction": float(np.mean(vals > 0)),
    }


def summary_table(fold_df: pd.DataFrame, branches: list[str]) -> pd.DataFrame:
    metrics = [
        "target_mcc", "auroc", "target_auprc", "sensitivity",
        "specificity", "balanced_accuracy", "mcc", "auprc", "brier",
    ]
    rows = []
    for br in branches:
        rec = {"branch": br}
        for m in metrics:
            col = f"{br}_{m}"
            if col not in fold_df:
                continue
            x = fold_df[col].to_numpy(float)
            rec[f"{m}_mean"] = float(x.mean())
            rec[f"{m}_sd"] = float(x.std(ddof=1))
        rows.append(rec)
    return pd.DataFrame(rows)


def save_three(fig, stem: Path):
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def bold_axes(ax):
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.title.set_fontweight("bold")


def latex_primary(df: pd.DataFrame) -> str:
    labels = {
        HIST_REFERENCE: "Historical T4+D1",
        PRIMARY_REFERENCE: "Matched T4 refit",
        "G1_CKSAAP123": "G1: CKSAAP(1--3)",
        "G2_CKSAAP123_ASDC": "G2: CKSAAP(1--3)+ASDC",
    }
    cols = [
        ("target_mcc", "Target MCC"),
        ("auroc", "AUROC"),
        ("target_auprc", "Target AUPRC"),
        ("sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
    ]
    out = [
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        "Branch & " + " & ".join(c[1] for c in cols) + r" \\",
        r"\midrule",
    ]
    for r in df.itertuples(index=False):
        vals = []
        d = r._asdict()
        for key, _ in cols:
            vals.append(f"{d.get(key+'_mean', float('nan')):.4f} $\\pm$ {d.get(key+'_sd', float('nan')):.4f}")
        out.append(labels.get(r.branch, r.branch.replace("_", r"\_")) + " & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    lock = load_stage_lock(root)
    screen = read_json(root / SCREEN_AUDIT_REL)
    if screen.get("status") != "PASS" or screen.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise GateError("Clean screen audit required before Q1 assets")

    confirm_p = root / CONFIRM_AUDIT_REL
    if confirm_p.exists():
        confirm = read_json(confirm_p)
        if confirm.get("status") != "PASS" or confirm.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
            raise GateError("Confirmation audit is not clean")
        selected = confirm["screen_selected_candidate"]
        fold_df = pd.read_csv(root / RESULT_REL / "TABLE_NONLOCALPAIR_FINAL_5SEED_PAIRED_OUTER.csv")
        pred = pd.read_csv(root / RESULT_REL / "NONLOCALPAIR_FINAL_5SEED_OOF_PREDICTIONS.csv")
        freq = pd.read_csv(root / RESULT_REL / "TABLE_NONLOCALPAIR_FINAL_FEATURE_STABILITY.csv")
        branches = [HIST_REFERENCE, PRIMARY_REFERENCE, selected]
        candidates = [selected]
        closure_decision = confirm["decision"]
        scope = "5-seed confirmed"
    else:
        if screen.get("selected_confirmation_candidate") is not None:
            raise GateError(
                "Screen promoted a candidate but confirmation evidence is missing. "
                "Run script 87 before Q1 closure."
            )
        fold_df = pd.read_csv(root / RESULT_REL / "TABLE_NONLOCALPAIR_SCREEN_PAIRED_OUTER.csv")
        pred = pd.read_csv(root / RESULT_REL / "NONLOCALPAIR_SCREEN_OOF_PREDICTIONS.csv")
        freq = pd.read_csv(root / RESULT_REL / "TABLE_NONLOCALPAIR_SCREEN_FEATURE_STABILITY.csv")
        branches = [HIST_REFERENCE, PRIMARY_REFERENCE] + list(BRANCHES)
        candidates = list(BRANCHES)
        closure_decision = screen["decision"]
        scope = "3-seed screen closure"

    report = root / REPORT_REL
    report.mkdir(parents=True, exist_ok=True)

    primary = summary_table(fold_df, branches)
    atomic_csv(report / "TABLE_NONLOCALPAIR_PRIMARY_SUMMARY.csv", primary)
    (report / "TABLE_NONLOCALPAIR_PRIMARY_SUMMARY.tex").write_text(
        latex_primary(primary), encoding="utf-8"
    )

    family = (
        freq.groupby(["branch", "family"], as_index=False)["selected_folds"]
        .sum()
        .sort_values(["branch", "selected_folds"], ascending=[True, False])
        .reset_index(drop=True)
    )
    atomic_csv(report / "TABLE_NONLOCALPAIR_FEATURE_FAMILY_STABILITY.csv", family)

    boot = {}
    for cand in candidates:
        boot[cand] = {
            PRIMARY_REFERENCE: bootstrap_delta(pred, cand, PRIMARY_REFERENCE),
            HIST_REFERENCE: bootstrap_delta(pred, cand, HIST_REFERENCE),
        }
    atomic_json(report / "NONLOCALPAIR_CLUSTER_BOOTSTRAP.json", boot)

    # Figure 1: primary target-MCC mean ± SD.
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    x = np.arange(len(primary))
    ax.errorbar(
        x,
        primary["target_mcc_mean"].to_numpy(float),
        yerr=primary["target_mcc_sd"].to_numpy(float),
        fmt="o",
        capsize=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(primary["branch"].str.replace("_", " ", regex=False), rotation=18, ha="right")
    ax.set_ylabel("Target MCC (mean ± SD)")
    ax.set_title(f"NonLocalPair final gate — {scope}")
    ax.axhline(float(primary.loc[primary.branch == PRIMARY_REFERENCE, "target_mcc_mean"].iloc[0]), linestyle="--")
    bold_axes(ax)
    fig.tight_layout()
    save_three(fig, report / "FIG_NONLOCALPAIR_PRIMARY_TARGET_MCC")

    # Figure 2: paired fold deltas vs matched G0.
    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    order = fold_df.sort_values(["seed", "outer_fold"]).reset_index(drop=True)
    xx = np.arange(1, len(order) + 1)
    for cand in candidates:
        delta = order[f"{cand}_target_mcc"] - order[f"{PRIMARY_REFERENCE}_target_mcc"]
        ax.plot(xx, delta.to_numpy(float), marker="o", label=cand)
    ax.axhline(0.0, linestyle="--")
    ax.set_xlabel("Matched outer evaluation")
    ax.set_ylabel("Δ Target MCC vs matched T4")
    ax.set_title("Paired NonLocalPair target-MCC deltas")
    if len(candidates) > 1:
        ax.legend()
    bold_axes(ax)
    fig.tight_layout()
    save_three(fig, report / "FIG_NONLOCALPAIR_PAIRED_DELTA")

    # Figure 3: seed-level deltas.
    seed_df = seed_summary_from_predictions(pred, branches)
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    xpos = np.arange(len(seed_df))
    width = 0.8 / max(1, len(candidates))
    for j, cand in enumerate(candidates):
        delta = seed_df[f"{cand}_target_mcc"] - seed_df[f"{PRIMARY_REFERENCE}_target_mcc"]
        ax.bar(xpos + (j - (len(candidates)-1)/2) * width, delta, width=width, label=cand)
    ax.axhline(0.0, linestyle="--")
    ax.set_xticks(xpos)
    ax.set_xticklabels(seed_df.seed.astype(str))
    ax.set_xlabel("Seed")
    ax.set_ylabel("Δ Target MCC vs matched T4")
    ax.set_title("Seed-level reproducibility")
    if len(candidates) > 1:
        ax.legend()
    bold_axes(ax)
    fig.tight_layout()
    save_three(fig, report / "FIG_NONLOCALPAIR_SEED_REPRODUCIBILITY")

    # Figure 4: feature-family selection totals.
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    plotfam = family[family.branch.isin(candidates)]
    fams = sorted(plotfam.family.unique())
    xx = np.arange(len(fams))
    width = 0.8 / max(1, len(candidates))
    for j, cand in enumerate(candidates):
        g = plotfam[plotfam.branch == cand].set_index("family")["selected_folds"]
        vals = [float(g.get(f, 0)) for f in fams]
        ax.bar(xx + (j - (len(candidates)-1)/2) * width, vals, width=width, label=cand)
    ax.set_xticks(xx)
    ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_ylabel("Total selections across outer folds")
    ax.set_title("Selected feature-family stability")
    if len(candidates) > 1:
        ax.legend()
    bold_axes(ax)
    fig.tight_layout()
    save_three(fig, report / "FIG_NONLOCALPAIR_FEATURE_FAMILY_STABILITY")

    # One 5x5 or 3x5 heatmap per candidate.
    for cand in candidates:
        seeds = sorted(order.seed.astype(int).unique())
        mat = np.full((len(seeds), 5), np.nan)
        for i, seed in enumerate(seeds):
            g = order[order.seed.astype(int) == seed]
            for r in g.itertuples(index=False):
                mat[i, int(r.outer_fold) - 1] = (
                    float(getattr(r, f"{cand}_target_mcc"))
                    - float(getattr(r, f"{PRIMARY_REFERENCE}_target_mcc"))
                )
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        im = ax.imshow(mat, aspect="auto")
        fig.colorbar(im, ax=ax, label="Δ Target MCC")
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(["1", "2", "3", "4", "5"])
        ax.set_yticks(np.arange(len(seeds)))
        ax.set_yticklabels([str(s) for s in seeds])
        ax.set_xlabel("Outer fold")
        ax.set_ylabel("Seed")
        ax.set_title(f"{cand}: matched Δ Target MCC")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i,j]:+.3f}", ha="center", va="center", fontweight="bold")
        bold_axes(ax)
        fig.tight_layout()
        save_three(fig, report / f"FIG_NONLOCALPAIR_DELTA_HEATMAP_{cand}")

    # Asset manifest.
    assets = {}
    for p in sorted(report.iterdir()):
        if p.is_file() and p.name != "Q1_ASSET_MANIFEST.json":
            assets[p.name] = {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
    manifest = {
        "status": "PASS",
        "stage": STAGE,
        "version": VERSION,
        "scope": scope,
        "decision": closure_decision,
        "assets": assets,
        "protected_benchmark_accessed": False,
    }
    atomic_json(report / "Q1_ASSET_MANIFEST.json", manifest)

    print("ATTEMPT5 NONLOCALPAIR Q1 ASSETS: PASS")
    print(f"Scope    : {scope}")
    print(f"Decision : {closure_decision}")
    print(f"Assets   : {len(assets)}")
    print("Figures  : PNG 600 DPI + vector PDF + SVG")
    print("Protected benchmark: NOT ACCESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
