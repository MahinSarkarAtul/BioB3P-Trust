#!/usr/bin/env python3
"""
BioB3P-Trust — Attempt-5 Phase 2 Q1 reporting v1.0.0.

Consumes only a COMPLETE/PASS Phase-2 development result and produces
publication-oriented tables and figures. It does not fit models and does not
access the protected benchmark.

Figure standard: 600-dpi PNG + vector PDF + SVG, bold legible typography,
large tick labels and direct numeric annotations where useful.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE = "ATTEMPT5_BIOVIEW_EXPERT_REPRESENTATION"
VERSION = "1.0.0"
ROOT = Path.home() / "BioB3P_Trust"
EXPECTED_FOLDS = 25
EXPECTED_SEEDS = {101, 202, 303, 404, 505}
BRANCHES = ["P0", "P1", "P2"]
BRANCH_LABELS = {
    "P0": "P0: T4 + D1",
    "P1": "P1: BioView expert",
    "P2": "P2: T4 + BioView stack",
}


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(obj: dict) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict) -> None:
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    os.replace(tmp, path)


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def verify_runner_evidence_hashes(root: Path, audit_dir: Path) -> None:
    manifest = audit_dir / "SHA256_ATTEMPT5_BIOVIEW_EVIDENCE.csv"
    require(manifest, "Phase-2 evidence SHA256 manifest")
    df = pd.read_csv(manifest)
    if not {"path", "sha256"}.issubset(df.columns):
        raise RuntimeError("Phase-2 SHA256 evidence manifest schema mismatch")
    for r in df.itertuples(index=False):
        p = root / str(r.path)
        require(p, str(r.path))
        actual = sha256_file(p)
        if actual != str(r.sha256):
            raise RuntimeError(f"Phase-2 evidence hash mismatch: {r.path}")


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.size": 14,
        "font.weight": "bold",
        "axes.labelsize": 15,
        "axes.labelweight": "bold",
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
        "lines.linewidth": 2.2,
        "lines.markersize": 7,
        "figure.titlesize": 18,
        "figure.titleweight": "bold",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def bold_ticks(ax) -> None:
    for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tick.set_fontweight("bold")


def save_figure(fig, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def fmt_pm(mean: float, sd: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def latex_escape(text: str) -> str:
    repl = {
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in str(text))


def write_latex_table(path: Path, headers: list[str], rows: list[list[str]], caption: str, label: str,
                      bold_row: int | None = None, column_align: str | None = None) -> None:
    if column_align is None:
        column_align = "l" + "c" * (len(headers) - 1)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{column_align}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{latex_escape(h)}}}" for h in headers) + r" \\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        cells = [latex_escape(x) for x in row]
        if bold_row is not None and i == bold_row:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    atomic_text(path, "\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    result = root / "results/attempt5_bioview_expert_repr_v1"
    audit = root / "audits/attempt5_bioview_expert_repr_v1"
    report = root / "reports/attempt5_bioview_expert_repr_v1"
    lock_path = root / "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"
    require(lock_path, "Phase-2 execution lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    own_rel = "code/52_attempt5_bioview_q1_tables_figures_v1.py"
    expected_own = lock.get("code_sha256", {}).get(own_rel)
    if expected_own != sha256_file(Path(__file__).resolve()):
        raise RuntimeError("Q1 reporting script SHA256 does not match the immutable Phase-2 lock")
    tables = report / "tables"
    figures = report / "figures"

    summary_path = audit / "ATTEMPT5_BIOVIEW_AUDIT_SUMMARY.json"
    paired_path = result / "TABLE_ATTEMPT5_BIOVIEW_PAIRED_OUTER.csv"
    primary_path = result / "TABLE_ATTEMPT5_BIOVIEW_PRIMARY_SUMMARY.csv"
    seed_path = result / "TABLE_ATTEMPT5_BIOVIEW_SEED_SUMMARY.csv"
    channel_path = result / "TABLE_ATTEMPT5_BIOVIEW_CHANNEL_SUMMARY.csv"
    coeff_path = result / "TABLE_ATTEMPT5_BIOVIEW_P1_COEFFICIENT_STABILITY.csv"
    for p, label in [
        (summary_path, "audit summary"), (paired_path, "paired outer table"),
        (primary_path, "primary summary"), (seed_path, "seed summary"),
        (channel_path, "channel summary"), (coeff_path, "coefficient stability"),
    ]:
        require(p, label)

    verify_runner_evidence_hashes(root, audit)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "PASS" or int(summary.get("fold_evaluations", -1)) != EXPECTED_FOLDS:
        raise RuntimeError("Q1 reporting requires a full 25-fold Phase-2 PASS")
    if summary.get("protected_test_loaded") is not False:
        raise RuntimeError("Protected-test provenance guardrail failed")
    stored_summary_sha = summary.get("summary_sha256")
    body = dict(summary)
    body.pop("summary_sha256", None)
    if stored_summary_sha != canonical_hash(body):
        raise RuntimeError("Phase-2 audit summary self-hash mismatch")

    paired = pd.read_csv(paired_path)
    primary = pd.read_csv(primary_path)
    seeds = pd.read_csv(seed_path)
    channels = pd.read_csv(channel_path)
    coeff = pd.read_csv(coeff_path)
    if len(paired) != 25 or set(paired.seed.astype(int)) != EXPECTED_SEEDS:
        raise RuntimeError("Paired outer-fold result universe mismatch")
    if list(primary.branch.astype(str)) != BRANCHES:
        raise RuntimeError("Primary branch order/universe mismatch")
    if len(seeds) != 15 or set(seeds.seed.astype(int)) != EXPECTED_SEEDS or set(seeds.branch.astype(str)) != set(BRANCHES):
        raise RuntimeError("Seed-summary universe mismatch")
    if len(channels) != 36 or len(coeff) != 36:
        raise RuntimeError("Expected 36 BioView channels in Q1 diagnostics")

    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Q1 table 1: primary branch comparison.
    # ------------------------------------------------------------------
    q1_rows = []
    for r in primary.itertuples(index=False):
        q1_rows.append({
            "Branch": BRANCH_LABELS[str(r.branch)],
            "Target MCC": fmt_pm(float(r.target_mcc_mean), float(r.target_mcc_sd)),
            "AUROC": fmt_pm(float(r.auroc_mean), float(r.auroc_sd)),
            "Target AUPRC": fmt_pm(float(r.target_auprc_mean), float(r.target_auprc_sd)),
            "Source AUPRC": fmt_pm(float(r.auprc_mean), float(r.auprc_sd)),
            "Sensitivity": fmt_pm(float(r.sensitivity_mean), float(r.sensitivity_sd)),
            "Specificity": fmt_pm(float(r.specificity_mean), float(r.specificity_sd)),
            "Balanced Acc.": fmt_pm(float(r.balanced_accuracy_mean), float(r.balanced_accuracy_sd)),
            "Class-bal. Brier": fmt_pm(float(r.class_balanced_brier_mean), float(r.class_balanced_brier_sd)),
        })
    q1_primary = pd.DataFrame(q1_rows)
    atomic_csv(tables / "TABLE_Q1_BIOVIEW_PRIMARY.csv", q1_primary)
    best_idx = int(np.nanargmax(primary.target_mcc_mean.to_numpy(float)))
    write_latex_table(
        tables / "TABLE_Q1_BIOVIEW_PRIMARY.tex", list(q1_primary.columns), q1_primary.astype(str).values.tolist(),
        "Nested development comparison of the immutable T4 anchor, the cross-fitted biological-view expert, and their sparse stack. Values are descriptive mean ± SD across 25 repeated outer folds.",
        "tab:a5_bioview_primary", bold_row=best_idx,
    )

    # ------------------------------------------------------------------
    # Q1 table 2: paired deltas P1/P2 against P0.
    # ------------------------------------------------------------------
    delta_rows = []
    for branch in ["P1", "P2"]:
        row = {"Comparison": f"{branch} − P0"}
        for metric, label in [
            ("target_mcc", "Δ Target MCC"), ("auroc", "Δ AUROC"),
            ("target_auprc", "Δ Target AUPRC"), ("balanced_accuracy", "Δ Balanced Acc."),
            ("sensitivity", "Δ Sensitivity"), ("specificity", "Δ Specificity"),
        ]:
            x = paired[f"delta_{metric}_{branch}_minus_P0"].to_numpy(float)
            row[label] = fmt_pm(float(np.mean(x)), float(np.std(x, ddof=1)))
        tmcc = paired[f"delta_target_mcc_{branch}_minus_P0"].to_numpy(float)
        row["Target-MCC wins"] = f"{int(np.sum(tmcc > 0))}/25"
        delta_rows.append(row)
    q1_delta = pd.DataFrame(delta_rows)
    atomic_csv(tables / "TABLE_Q1_BIOVIEW_PAIRED_DELTAS.csv", q1_delta)
    write_latex_table(
        tables / "TABLE_Q1_BIOVIEW_PAIRED_DELTAS.tex", list(q1_delta.columns), q1_delta.astype(str).values.tolist(),
        "Matched outer-fold changes relative to P0. These repeated-fold summaries are descriptive and are not independent-sample inferential confidence intervals.",
        "tab:a5_bioview_deltas", bold_row=1 if summary.get("decision") == "PROMOTE_P2_BIOVIEW_FUSION" else None,
    )

    # ------------------------------------------------------------------
    # Q1 table 3: seed-level reproducibility.
    # ------------------------------------------------------------------
    seed_wide = []
    for seed in sorted(EXPECTED_SEEDS):
        row = {"Seed": str(seed)}
        sg = seeds[seeds.seed.astype(int) == seed].set_index("branch")
        for branch in BRANCHES:
            row[f"{branch} Target MCC"] = f"{float(sg.loc[branch, 'target_mcc']):.4f}"
            row[f"{branch} AUROC"] = f"{float(sg.loc[branch, 'auroc']):.4f}"
            row[f"{branch} Target AUPRC"] = f"{float(sg.loc[branch, 'target_auprc']):.4f}"
        seed_wide.append(row)
    q1_seed = pd.DataFrame(seed_wide)
    atomic_csv(tables / "TABLE_Q1_BIOVIEW_SEED_LEVEL.csv", q1_seed)
    write_latex_table(
        tables / "TABLE_Q1_BIOVIEW_SEED_LEVEL.tex", list(q1_seed.columns), q1_seed.astype(str).values.tolist(),
        "Seed-level pooled out-of-fold reproducibility for the three frozen Phase-2 branches.",
        "tab:a5_bioview_seed",
    )

    # ------------------------------------------------------------------
    # Q1 table 4/5: view channels and sparse meta stability.
    # ------------------------------------------------------------------
    ch = channels.copy()
    ch.insert(0, "Rank", np.arange(1, len(ch) + 1))
    atomic_csv(tables / "TABLE_Q1_BIOVIEW_CHANNEL_SUMMARY.csv", ch)
    top_ch = ch.head(12).copy()
    ch_rows = []
    for r in top_ch.itertuples(index=False):
        ch_rows.append([
            str(int(r.Rank)), str(r.channel),
            fmt_pm(float(r.auroc_mean), float(r.auroc_sd)),
            fmt_pm(float(r.target_auprc_mean), float(r.target_auprc_sd)),
        ])
    write_latex_table(
        tables / "TABLE_Q1_BIOVIEW_TOP_CHANNELS.tex",
        ["Rank", "View expert", "AUROC", "Target AUPRC"], ch_rows,
        "Top biological-view probability channels by mean outer-fold AUROC; all 36 channels remain available in the accompanying CSV.",
        "tab:a5_bioview_channels",
    )

    coeff_out = coeff.copy()
    coeff_out.insert(0, "Rank", np.arange(1, len(coeff_out) + 1))
    atomic_csv(tables / "TABLE_Q1_BIOVIEW_P1_COEFFICIENT_STABILITY.csv", coeff_out)
    top_coef = coeff_out.head(12)
    coef_rows = [[
        str(int(r.Rank)), str(r.feature), str(int(r.nonzero_folds)),
        f"{float(r.mean_abs_coefficient):.4f}", f"{float(r.mean_coefficient):+.4f}",
    ] for r in top_coef.itertuples(index=False)]
    write_latex_table(
        tables / "TABLE_Q1_BIOVIEW_TOP_META_FEATURES.tex",
        ["Rank", "Probability feature", "Nonzero folds", "Mean |coef|", "Mean coef"], coef_rows,
        "Most recurrent P1 elastic-net probability features across the 25 outer folds. Coefficients are model-scale quantities, not causal effects.",
        "tab:a5_bioview_meta",
    )

    configure_matplotlib()

    # Figure 1 — paired target-MCC fold trajectories.
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    x = np.arange(1, 26)
    for branch in BRANCHES:
        vals = paired[f"{branch}_target_mcc"].to_numpy(float)
        ax.plot(x, vals, marker="o", label=BRANCH_LABELS[branch])
    ax.set_title("Matched Outer-Fold Target-Prior MCC")
    ax.set_xlabel("Matched outer-fold evaluation")
    ax.set_ylabel("Target-prior MCC (π = 0.50)")
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    bold_ticks(ax)
    save_figure(fig, figures / "FIG_Q1_BIOVIEW_PAIRED_TARGET_MCC")

    # Figure 2 — primary ranking metrics with direct numeric labels.
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    metric_labels = ["Target MCC", "AUROC", "Target AUPRC"]
    metric_cols = ["target_mcc_mean", "auroc_mean", "target_auprc_mean"]
    xpos = np.arange(len(BRANCHES))
    width = 0.23
    for j, (lab, col) in enumerate(zip(metric_labels, metric_cols)):
        vals = primary.set_index("branch").loc[BRANCHES, col].to_numpy(float)
        bars = ax.bar(xpos + (j - 1) * width, vals, width=width, label=lab)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=11, fontweight="bold", rotation=90)
    ax.set_title("Phase-2 Primary Development Metrics")
    ax.set_ylabel("Score")
    ax.set_xticks(xpos, ["P0", "P1", "P2"])
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.25)
    bold_ticks(ax)
    save_figure(fig, figures / "FIG_Q1_BIOVIEW_PRIMARY_METRICS")

    # Figure 3 — operating point.
    fig, ax = plt.subplots(figsize=(7.6, 7.0))
    for branch in BRANCHES:
        r = primary[primary.branch == branch].iloc[0]
        xval = float(r.specificity_mean)
        yval = float(r.sensitivity_mean)
        ax.scatter([xval], [yval], s=150, label=BRANCH_LABELS[branch])
        ax.annotate(f"{branch}\nSn={yval:.3f}\nSp={xval:.3f}", (xval, yval),
                    xytext=(8, 8), textcoords="offset points", fontweight="bold", fontsize=12)
    ax.set_title("Target-Aligned Operating Point")
    ax.set_xlabel("Specificity")
    ax.set_ylabel("Sensitivity")
    spec_vals = primary.specificity_mean.to_numpy(float)
    sens_vals = primary.sensitivity_mean.to_numpy(float)
    ax.set_xlim(max(0.0, float(np.min(spec_vals)) - 0.08), min(1.01, float(np.max(spec_vals)) + 0.04))
    ax.set_ylim(max(0.0, float(np.min(sens_vals)) - 0.08), min(1.01, float(np.max(sens_vals)) + 0.04))
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="lower left")
    bold_ticks(ax)
    save_figure(fig, figures / "FIG_Q1_BIOVIEW_OPERATING_POINT")

    # Figure 4 — thresholds.
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    data = [paired[f"{b}_threshold"].to_numpy(float) for b in BRANCHES]
    bp = ax.boxplot(data, tick_labels=["P0", "P1", "P2"], showmeans=True)
    for med in bp["medians"]:
        med.set_linewidth(2.5)
    for i, vals in enumerate(data, start=1):
        ax.text(i, float(np.max(vals)) + 0.01, f"mean={np.mean(vals):.3f}", ha="center", fontweight="bold", fontsize=12)
    ax.set_title("Nested Target-Prior Threshold Distributions")
    ax.set_ylabel("Decision threshold")
    ax.grid(True, axis="y", alpha=0.25)
    bold_ticks(ax)
    save_figure(fig, figures / "FIG_Q1_BIOVIEW_THRESHOLDS")

    # Figure 5 — sparse P1 coefficient recurrence.
    top = coeff_out.sort_values(["nonzero_folds", "mean_abs_coefficient"], ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.8, 7.6))
    y = np.arange(len(top))
    bars = ax.barh(y, top.nonzero_folds.to_numpy(int))
    ax.set_yticks(y, top.feature.astype(str).tolist())
    ax.set_xlabel("Nonzero coefficient count across 25 outer folds")
    ax.set_title("P1 Sparse Meta-Representation Stability")
    ax.set_xlim(0, 26)
    ax.grid(True, axis="x", alpha=0.25)
    for bar, v in zip(bars, top.nonzero_folds.to_numpy(int)):
        ax.text(v + 0.25, bar.get_y() + bar.get_height()/2, str(v), va="center", fontweight="bold", fontsize=11)
    bold_ticks(ax)
    save_figure(fig, figures / "FIG_Q1_BIOVIEW_META_STABILITY")

    # Figure 6 — best individual probability channels.
    topc = channels.sort_values(["auroc_mean", "target_auprc_mean"], ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.8, 7.6))
    y = np.arange(len(topc))
    vals = topc.auroc_mean.to_numpy(float)
    bars = ax.barh(y, vals)
    ax.set_yticks(y, topc.channel.astype(str).tolist())
    ax.set_xlabel("Mean outer-fold AUROC")
    ax.set_title("Top Biological-View Probability Channels")
    lo = max(0.5, float(np.min(vals)) - 0.03)
    ax.set_xlim(lo, min(1.0, float(np.max(vals)) + 0.04))
    ax.grid(True, axis="x", alpha=0.25)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.003, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontweight="bold", fontsize=11)
    bold_ticks(ax)
    save_figure(fig, figures / "FIG_Q1_BIOVIEW_TOP_CHANNELS")

    report_text = f"""BioB3P-Trust — Attempt-5 Phase 2 Q1 Development Report\n\nStatus: PASS\nDecision: {summary['decision']}\nProtected benchmark: NOT ACCESSED\nTarget positive prior: {summary['target_prior']:.2f}\nOuter evaluations: {summary['fold_evaluations']}\nSeeds: {summary['seed_evaluations']}\n\nP2 versus P0\n----------------\nMean target-MCC delta: {summary['P2_vs_P0']['mean_delta_target_mcc']:+.6f}\nTarget-MCC fold wins: {summary['P2_vs_P0']['target_mcc_fold_wins']}/25\nTarget-MCC seed wins: {summary['P2_vs_P0'].get('target_mcc_seed_wins', 'NA')}/5\nMean AUROC delta: {summary['P2_vs_P0']['mean_delta_auroc']:+.6f}\nMean source-AUPRC delta: {summary['P2_vs_P0']['mean_delta_auprc']:+.6f}\nMean target-AUPRC delta: {summary['P2_vs_P0']['mean_delta_target_auprc']:+.6f}\n\nInterpretation guardrail\n------------------------\nThese are development-only repeated nested/cross-fitted estimates. The same 7,121 peptides are reused across repeated seeds; mean±SD across 25 folds is descriptive rather than an independent-sample inferential confidence interval. No result in this report is a protected 85+85 benchmark estimate.\n\nFigure standard\n---------------\nAll raster figures are 600 dpi and are accompanied by vector PDF and SVG versions. Typography, tick labels and direct numeric annotations are intentionally bold/large for manuscript readability.\n"""
    atomic_text(report / "ATTEMPT5_BIOVIEW_Q1_REPORT.txt", report_text)

    report_files = sorted([p for p in report.rglob("*") if p.is_file() and p.name != "Q1_REPORT_MANIFEST.json"])
    manifest = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "decision": summary["decision"],
        "protected_test_loaded": False,
        "raster_dpi": 600,
        "vector_formats": ["PDF", "SVG"],
        "files": [
            {"path": str(p.relative_to(root)), "bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
            for p in report_files
        ],
    }
    manifest["manifest_sha256"] = canonical_hash(manifest)
    atomic_json(report / "Q1_REPORT_MANIFEST.json", manifest)

    print("ATTEMPT5 BIOVIEW Q1 REPORT: PASS")
    print(f"Decision            : {summary['decision']}")
    print("PNG resolution      : 600 dpi")
    print("Vector figures      : PDF + SVG")
    print("Protected benchmark : NOT ACCESSED")
    print(f"Tables              : {tables}")
    print(f"Figures             : {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
