#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from stage5a_common_v1 import *
from stage5a_peft_runtime_v1_1 import (
    CONFIRMATION_LOCK,
    EXECUTION_LOCK,
    PEFT_OUTER_METRICS,
    PEFT_SUMMARY,
    PEFT_TASK_DIR,
    SCIENTIFIC_SPEC,
)

REPORT_REVISION = "1.1-factorial-depth"


def read_csv(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def savefig3(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight")


def setup_plot():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 11,
            "font.weight": "bold",
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.titlesize": 15,
            "figure.dpi": 120,
            "savefig.facecolor": "white",
            "axes.linewidth": 1.2,
        }
    )


def write_latex(path, rows, cols, caption, label):
    def esc(s):
        return (
            str(s)
            .replace("\\", "\\textbackslash{}")
            .replace("_", "\\_")
            .replace("%", "\\%")
            .replace("&", "\\&")
        )

    with Path(path).open("w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n")
        f.write("\\caption{" + esc(caption) + "}\n\\label{" + label + "}\n")
        f.write("\\begin{tabular}{" + "l" * len(cols) + "}\n\\toprule\n")
        f.write(" & ".join(esc(c) for c in cols) + " \\\\ \n\\midrule\n")
        for r in rows:
            f.write(" & ".join(esc(r.get(c, "")) for c in cols) + " \\\\ \n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def fmt_mean_sd(r, metric):
    return f"{float(r[f'{metric}_mean']):.3f} ± {float(r[f'{metric}_sd']):.3f}"


def main():
    ensure_dirs()
    setup_plot()
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    frozen_summary = RESULTS / "STAGE5A1_FROZEN_SUMMARY.csv"
    frozen_metrics = RESULTS / "STAGE5A1_FROZEN_OUTER_METRICS.csv"
    frozen_oof = RESULTS / "STAGE5A1_FROZEN_OOF_PREDICTIONS.csv"
    if not frozen_summary.exists() or not frozen_metrics.exists() or not frozen_oof.exists():
        raise RuntimeError("Stage 5A-1 frozen reporting inputs are incomplete")

    fs, fm, fo = read_csv(frozen_summary), read_csv(frozen_metrics), read_csv(frozen_oof)

    # Table 1: manuscript-facing precision is intentionally 3 decimals.
    t1 = []
    for r in sorted(fs, key=lambda z: -float(z["mcc_mean"])):
        t1.append(
            {
                "Backbone": r["backbone"],
                "N outer": r["outer_evaluations"],
                "MCC": fmt_mean_sd(r, "mcc"),
                "AUPRC": fmt_mean_sd(r, "auprc"),
                "AUROC": fmt_mean_sd(r, "auroc"),
                "Sensitivity": f"{float(r['sensitivity_mean']):.3f}",
                "Specificity": f"{float(r['specificity_mean']):.3f}",
                "Sparse channels": f"{float(r['gate_nonzero_channels_mean']):.1f}",
                "Peak CUDA MiB": f"{float(r['peak_cuda_allocated_mib_mean']):.0f}",
            }
        )
    write_csv(TABLES / "TABLE_STAGE5A_01_FROZEN_BACKBONE_SCREEN.csv", t1)
    write_latex(
        TABLES / "TABLE_STAGE5A_01_FROZEN_BACKBONE_SCREEN.tex",
        t1,
        list(t1[0]),
        "Frozen modern sequence representation screen.",
        "tab:stage5a_frozen",
    )

    labels = [r["backbone"] for r in sorted(fs, key=lambda z: float(z["mcc_mean"]))]
    vals = [float(next(x for x in fs if x["backbone"] == b)["mcc_mean"]) for b in labels]
    los = [float(next(x for x in fs if x["backbone"] == b)["mcc_ci_lo"]) for b in labels]
    his = [float(next(x for x in fs if x["backbone"] == b)["mcc_ci_hi"]) for b in labels]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    yy = np.arange(len(labels))
    ax.errorbar(vals, yy, xerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)], fmt="o", capsize=5, lw=1.8)
    ax.set_yticks(yy, labels=labels, fontweight="bold")
    ax.set_xlabel("Matthews Correlation Coefficient (MCC)", fontweight="bold")
    ax.set_title("Stage 5A-1 — Frozen Backbone MCC (descriptive 95% interval)", fontweight="bold")
    for yi, v in zip(yy, vals):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontweight="bold", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    savefig3(fig, "FIG_STAGE5A_01_FROZEN_MCC_FOREST")
    plt.close(fig)

    # Seed-averaged OOF curves for Stage 5A-1.
    by = {}
    for r in fo:
        by.setdefault((r["backbone"], int(r["row_index"])), []).append((int(r["label"]), float(r["prob"])))
    fig, ax = plt.subplots(figsize=(7, 6))
    figpr, axpr = plt.subplots(figsize=(7, 6))
    curve_rows = []
    for b in BACKBONES:
        ids = sorted(i for bb, i in by if bb == b)
        y_true, p_avg = [], []
        for i in ids:
            vals2 = by[(b, i)]
            y_true.append(vals2[0][0])
            p_avg.append(np.mean([x[1] for x in vals2]))
        y_true, p_avg = np.asarray(y_true), np.asarray(p_avg)
        fpr, tpr, _ = roc_curve(y_true, p_avg)
        pr, rc, _ = precision_recall_curve(y_true, p_avg)
        auc = roc_auc_score(y_true, p_avg)
        ap = average_precision_score(y_true, p_avg)
        ax.plot(fpr, tpr, lw=1.8, label=f"{b} (AUROC={auc:.3f})")
        axpr.plot(rc, pr, lw=1.8, label=f"{b} (AUPRC={ap:.3f})")
        curve_rows.append({"backbone": b, "seed_averaged_oof_auroc": auc, "seed_averaged_oof_auprc": ap})
    ax.plot([0, 1], [0, 1], "--", lw=1)
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title("Frozen Backbones — Seed-Averaged OOF ROC", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.2)
    savefig3(fig, "FIG_STAGE5A_03_FROZEN_OOF_ROC"); plt.close(fig)
    prev = np.mean([int(r["label"]) for r in fo])
    axpr.axhline(prev, ls="--", lw=1, label=f"Prevalence≈{prev:.3f}")
    axpr.set_xlabel("Recall", fontweight="bold")
    axpr.set_ylabel("Precision", fontweight="bold")
    axpr.set_title("Frozen Backbones — Seed-Averaged OOF Precision–Recall", fontweight="bold")
    axpr.legend(); axpr.grid(alpha=0.2)
    savefig3(figpr, "FIG_STAGE5A_04_FROZEN_OOF_PR"); plt.close(figpr)
    write_csv(TABLES / "TABLE_STAGE5A_02_FROZEN_SEED_AVERAGED_CURVES.csv", curve_rows)

    # Stage 5A-1 channel-selection stability.
    gate_rows = []
    for b in BACKBONES:
        br = [r for r in fm if r["backbone"] == b]
        counts = {}
        for r in br:
            for idx in json.loads(r["gate_top50_indices"]):
                counts[idx] = counts.get(idx, 0) + 1
        gate_rows.append(
            {
                "backbone": b,
                "features_in_top50_all_15": sum(v == 15 for v in counts.values()),
                "features_in_top50_at_least_12": sum(v >= 12 for v in counts.values()),
                "top50_union_size": len(counts),
                "mean_sparse_nonzero_channels": np.mean([float(r["gate_nonzero_channels"]) for r in br]),
            }
        )
    write_csv(TABLES / "TABLE_STAGE5A_03_CHANNEL_GATE_STABILITY.csv", gate_rows)

    # Stage 5A-2 full factorial output is optional until scientific runs complete.
    if PEFT_SUMMARY.exists():
        s = read_csv(PEFT_SUMMARY)
        t = []
        for r in sorted(s, key=lambda z: (z["mode"], -float(z["mcc_mean"]), z["configuration_key"])):
            t.append(
                {
                    "Mode": r["mode"],
                    "Backbone": r["backbone"],
                    "Rank": r["rank"],
                    "Depth": f"last{r['depth']}",
                    "N outer": r["outer_evaluations"],
                    "MCC": fmt_mean_sd(r, "mcc"),
                    "AUPRC": f"{float(r['auprc_mean']):.3f}",
                    "AUROC": f"{float(r['auroc_mean']):.3f}",
                    "Sensitivity": f"{float(r['sensitivity_mean']):.3f}",
                    "Specificity": f"{float(r['specificity_mean']):.3f}",
                    "Threshold": f"{float(r['threshold_mean']):.3f} ± {float(r['threshold_sd']):.3f}",
                    "Best epoch": f"{float(r['best_epoch_mean']):.2f}",
                    "Peak CUDA MiB": f"{float(r['peak_cuda_allocated_mib_mean']):.0f}",
                }
            )
        write_csv(TABLES / "TABLE_STAGE5A_04_PEFT_FACTORIAL_SCREEN_CONFIRMATION.csv", t)
        write_latex(
            TABLES / "TABLE_STAGE5A_04_PEFT_FACTORIAL_SCREEN_CONFIRMATION.tex",
            t,
            list(t[0]),
            "Stage 5A-2 full-factorial PEFT screen and confirmation results.",
            "tab:stage5a_peft_factorial",
        )

        screen = [r for r in s if r["mode"] == "screen"]
        if screen:
            order = sorted(screen, key=lambda z: -float(z["mcc_mean"]))
            fig, ax = plt.subplots(figsize=(11.5, 6.1))
            xx = np.arange(len(order))
            vv = [float(r["mcc_mean"]) for r in order]
            sd = [float(r["mcc_sd"]) for r in order]
            ax.bar(xx, vv, yerr=sd, capsize=5)
            for cont in ax.containers:
                if hasattr(cont, "patches"):
                    ax.bar_label(cont, fmt="%.3f", padding=3, fontweight="bold", fontsize=8)
            ax.set_xticks(
                xx,
                [f"{r['backbone']}\nr={r['rank']}, last{r['depth']}" for r in order],
                rotation=18,
                ha="right",
                fontweight="bold",
            )
            ax.set_ylabel("MCC", fontweight="bold")
            ax.set_title("Stage 5A-2 — Seed-101 Full-Factorial PEFT Screen", fontweight="bold")
            ax.grid(axis="y", alpha=0.2)
            savefig3(fig, "FIG_STAGE5A_06_PEFT_FACTORIAL_MCC_SCREEN")
            plt.close(fig)

        # Only outer-fit histories are plotted; inner-threshold fit histories are audit artifacts.
        hfiles = sorted(PEFT_TASK_DIR.glob("*_OUTER_TRAIN_HISTORY.json")) if PEFT_TASK_DIR.exists() else []
        if hfiles:
            fig, ax = plt.subplots(figsize=(10.5, 5.8))
            curves = {}
            for hp in hfiles:
                h = read_json(hp)
                mm = re.match(r"(screen|confirm)_seed\d+_fold\d+_(E2_\d+)_r(\d+)_d(\d+)_OUTER_TRAIN_HISTORY\.json$", hp.name)
                if not mm:
                    continue
                mode, backbone, rank, depth = mm.groups()
                key = f"{mode}:{backbone}:r{rank}:last{depth}"
                for rr in h:
                    curves.setdefault((key, int(rr["epoch"])), []).append(float(rr["cal_auprc"]))
            for key in sorted(set(k[0] for k in curves)):
                epochs = sorted(k[1] for k in curves if k[0] == key)
                vals = [np.mean(curves[(key, e)]) for e in epochs]
                ax.plot(epochs, vals, marker="o", lw=1.5, alpha=0.8, label=key)
            ax.set_xlabel("Epoch", fontweight="bold")
            ax.set_ylabel("Train-only calibration AUPRC", fontweight="bold")
            ax.set_title("PEFT Outer-Fit Training Curves", fontweight="bold")
            if len(set(k[0] for k in curves)) <= 12:
                ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
            savefig3(fig, "FIG_STAGE5A_07_PEFT_OUTER_TRAINING_CURVES")
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.5, 5.4))
        order = sorted(s, key=lambda z: (z["mode"], z["backbone"], int(z["rank"]), int(z["depth"])))
        xx = np.arange(len(order))
        mem = [
            (float(r.get("peak_nvidia_smi_mib_mean", 0)) or float(r["peak_cuda_allocated_mib_mean"])) / 1024
            for r in order
        ]
        ax.bar(xx, mem)
        ax.set_xticks(
            xx,
            [f"{r['mode']}\n{r['backbone']} r{r['rank']} d{r['depth']}" for r in order],
            rotation=25,
            ha="right",
            fontweight="bold",
        )
        ax.set_ylabel("Peak process GPU memory (GiB)", fontweight="bold")
        ax.set_title("Stage 5A-2 PEFT GPU Memory Profile", fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        savefig3(fig, "FIG_STAGE5A_08_PEFT_VRAM")
        plt.close(fig)

    note = TABLES / "REPORTING_NOTES_STAGE5A.txt"
    note.write_text(
        "Q1 reporting notes\n"
        "1. Manuscript-facing metric values are rounded to three decimals; audit CSV/JSON artifacts retain full precision.\n"
        "2. Repeated-CV intervals are descriptive, not independent-sample inferential confidence intervals.\n"
        "3. Stage 5A-1 seed-averaged OOF ROC/PR curves average each development peptide probability across seeds; that estimand differs from the mean outer-fold AUC/AP.\n"
        "4. Sparse channel selection is supervised model-internal feature selection trained separately inside each model-training partition.\n"
        "5. Stage 5A-2 threshold selection is three-fold inner OOF MCC within each outer-training partition; outer validation is untouched.\n"
        "6. Train-only calibration subsets are used only for PEFT early stopping, not for outer-validation selection.\n"
        "7. Protected 85+85 test remains sealed throughout Stage 5A.\n"
        "8. PDF/SVG are vector masters; PNG copies are 600 dpi.\n",
        encoding="utf-8",
    )

    manifest = []
    for p in sorted(list(TABLES.glob("*")) + list(FIGURES.glob("*"))):
        if p.is_file():
            manifest.append({"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "bytes": p.stat().st_size})
    write_csv(TABLES / "STAGE5A_REPORT_SHA256_MANIFEST.csv", manifest)
    print("=" * 116)
    print("STAGE 5A Q1 TABLES / FIGURES v1.1: PASS")
    print("=" * 116)
    print("Tables :", TABLES)
    print("Figures:", FIGURES)
    print("Figure masters: PDF + SVG; raster copies: 600-dpi PNG")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
