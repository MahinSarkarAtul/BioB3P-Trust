#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

STAGE = "attempt5_sequence_complementarity_v1"
BACKBONES = ["E2_150", "E2_650"]
LOCK_REL = "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json"


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(obj: dict) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def configure():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 11,
        "font.weight": "bold",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 120,
        "savefig.facecolor": "white",
        "axes.linewidth": 1.2,
    })


def save3(fig, stem: Path):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")


def write_tex(path: Path, df: pd.DataFrame, caption: str, label: str):
    def esc(x):
        return str(x).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    cols = list(df.columns)
    with path.open("w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n")
        f.write("\\caption{" + esc(caption) + "}\n")
        f.write("\\label{" + label + "}\n")
        f.write("\\begin{tabular}{" + "l" * len(cols) + "}\n\\toprule\n")
        f.write(" & ".join(esc(c) for c in cols) + " \\\\\n\\midrule\n")
        for r in df.itertuples(index=False, name=None):
            f.write(" & ".join(esc(x) for x in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    rr = root / "results/attempt5_sequence_complementarity_v1"
    aa = root / "audits/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json"
    lockp = root / LOCK_REL
    if not lockp.is_file():
        raise SystemExit("Complementarity scientific lock missing.")
    lock = json.loads(lockp.read_text(encoding="utf-8"))
    lh = lock.get("lock_payload_sha256")
    lb = dict(lock); lb.pop("lock_payload_sha256", None)
    if lh != canonical_hash(lb):
        raise SystemExit("Complementarity scientific lock self-integrity failed.")
    rel = "code/70_attempt5_seqcomp_q1_v1.py"
    if sha256_file(root / rel) != lock["code_sha256"][rel]:
        raise SystemExit("Q1 runner differs from locked code.")
    if not aa.is_file():
        raise SystemExit("Complementarity audit summary missing; run script 69 first.")
    aud = json.loads(aa.read_text(encoding="utf-8"))
    if aud.get("status") != "PASS" or aud.get("protected_benchmark_accessed") is not False:
        raise SystemExit("Complementarity audit is not clean PASS.")
    if aud.get("scientific_lock_payload_sha256") != lh:
        raise SystemExit("Audit summary is bound to a different scientific lock.")
    for relout, expected in aud.get("output_sha256", {}).items():
        op = rr / relout
        if not op.is_file() or sha256_file(op) != expected:
            raise SystemExit(f"Audit output drift: {op}")

    pair = pd.read_csv(rr / "TABLE_SEQCOMP_PAIR_SUMMARY.csv")
    seed = pd.read_csv(rr / "TABLE_SEQCOMP_BY_SEED.csv")
    fold = pd.read_csv(rr / "TABLE_SEQCOMP_BY_FOLD.csv")

    report = root / "reports/attempt5_sequence_complementarity_v1"
    figs = report / "figures"
    tabs = report / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)

    # Manuscript-facing table 1.
    t1 = pair[[
        "complementarity_rank", "backbone", "spearman_probability", "error_indicator_corr",
        "t4_error_rescue_rate", "t4_error_rescue_rate_ci_lo", "t4_error_rescue_rate_ci_hi",
        "t4_fn_rescue_rate", "t4_fp_rescue_rate", "sequence_only_correct_rate", "net_unique_correct_rate"
    ]].copy()
    for c in t1.columns:
        if c not in {"complementarity_rank", "backbone"}:
            t1[c] = t1[c].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    atomic_csv(tabs / "TABLE_Q1_SEQCOMP_PRIMARY.csv", t1)
    write_tex(
        tabs / "TABLE_Q1_SEQCOMP_PRIMARY.tex", t1,
        "Development-only complementarity between the frozen T4+D1 anchor and frozen residue-sequence experts. "
        "Hard-error rescue is policy-specific because sequence thresholds are not retuned to the target prior.",
        "tab:a5_seqcomp_primary"
    )

    # Full seed/fold source tables.
    atomic_csv(tabs / "TABLE_Q1_SEQCOMP_BY_SEED.csv", seed)
    atomic_csv(tabs / "TABLE_Q1_SEQCOMP_BY_FOLD.csv", fold)

    configure()
    import matplotlib.pyplot as plt

    # Figure 1: per-seed Spearman.
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    x = np.arange(len(BACKBONES))
    width = 0.23
    for j, sd in enumerate([101, 202, 303]):
        vals = [float(seed[(seed.backbone == b) & (seed.seed.astype(str) == str(sd))].iloc[0].spearman_probability) for b in BACKBONES]
        bars = ax.bar(x + (j - 1) * width, vals, width=width, label=f"Seed {sd}")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x, BACKBONES)
    ax.set_ylabel("Spearman probability correlation with T4")
    ax.set_title("T4–Sequence Probability Complementarity by Seed")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    save3(fig, figs / "FIG_Q1_SEQCOMP_PROBABILITY_CORRELATION")
    plt.close(fig)

    # Figure 2: pooled correctness decomposition.
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    labels = ["Both correct", "T4 only", "Sequence only", "Both wrong"]
    bottom = np.zeros(len(BACKBONES))
    for col, lab in [
        ("both_correct_rate", labels[0]),
        ("t4_only_correct_rate", labels[1]),
        ("sequence_only_correct_rate", labels[2]),
        ("both_wrong_rate", labels[3]),
    ]:
        vals = np.array([float(pair[pair.backbone == b].iloc[0][col]) for b in BACKBONES])
        bars = ax.bar(BACKBONES, vals, bottom=bottom, label=lab)
        for i, (bar, v, bot) in enumerate(zip(bars, vals, bottom)):
            if v >= .025:
                ax.text(bar.get_x()+bar.get_width()/2, bot+v/2, f"{v:.3f}", ha="center", va="center", fontsize=9, fontweight="bold")
        bottom += vals
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Fraction of matched seed-row predictions")
    ax.set_title("Correctness Overlap Between T4+D1 and Sequence Experts")
    ax.legend(frameon=False, loc="lower center", ncol=2)
    ax.grid(axis="y", alpha=.2)
    save3(fig, figs / "FIG_Q1_SEQCOMP_CORRECTNESS_OVERLAP")
    plt.close(fig)

    # Figure 3: rescue rates with unique-row cluster-bootstrap intervals.
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    vals = np.array([float(pair[pair.backbone == b].iloc[0].t4_error_rescue_rate) for b in BACKBONES])
    lo = np.array([float(pair[pair.backbone == b].iloc[0].t4_error_rescue_rate_ci_lo) for b in BACKBONES])
    hi = np.array([float(pair[pair.backbone == b].iloc[0].t4_error_rescue_rate_ci_hi) for b in BACKBONES])
    x = np.arange(len(BACKBONES))
    ax.errorbar(x, vals, yerr=[vals-lo, hi-vals], fmt="o", capsize=6, linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v + .02, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_xticks(x, BACKBONES)
    ax.set_ylabel("Fraction of T4 errors rescued")
    ax.set_title("Sequence Rescue of T4 Errors (95% Cluster-Bootstrap CI)")
    ax.set_ylim(0, min(1.0, max(.20, float(np.nanmax(hi)) + .10)))
    ax.grid(axis="y", alpha=.25)
    save3(fig, figs / "FIG_Q1_SEQCOMP_T4_ERROR_RESCUE")
    plt.close(fig)

    # Figure 4: fold-level T4 error rescue heatmaps, one figure per backbone.
    for b in BACKBONES:
        sub = fold[fold.backbone == b].copy()
        mat = np.full((3, 5), np.nan)
        for i, sd in enumerate([101, 202, 303]):
            for j, fd in enumerate([1, 2, 3, 4, 5]):
                r = sub[(sub.seed.astype(str) == str(sd)) & (sub.fold.astype(str) == str(fd))]
                if len(r) == 1:
                    mat[i, j] = float(r.iloc[0].t4_error_rescue_rate)
        fig, ax = plt.subplots(figsize=(8.4, 5.2))
        im = ax.imshow(mat, aspect="auto", vmin=0, vmax=max(.01, float(np.nanmax(mat))))
        ax.set_xticks(np.arange(5), [f"Fold {i}" for i in range(1,6)])
        ax.set_yticks(np.arange(3), ["Seed 101", "Seed 202", "Seed 303"])
        ax.set_title(f"{b}: T4 Error Rescue Across Matched Folds")
        for i in range(3):
            for j in range(5):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontweight="bold")
        fig.colorbar(im, ax=ax, label="T4 error rescue rate")
        save3(fig, figs / f"FIG_Q1_SEQCOMP_FOLD_RESCUE_{b}")
        plt.close(fig)

    report_text = f"""BioB3P-Trust — Attempt-5 Sequence Complementarity Audit

Status: {aud['status']}
Decision: {aud['decision']}
Protected benchmark: NOT ACCESSED
New model training: NONE
New threshold fitting: NONE
Matched seeds: {aud['matched_seeds']}
Matched records per T4–sequence pair: {aud['matched_records_per_pair']}
Highest descriptive complementarity candidate: {aud['highest_complementarity_candidate']}

Interpretation guardrail:
- Probability correlation is threshold-free and descriptive.
- Hard-error rescue is policy-specific: T4 uses the promoted D1 target-prior threshold,
  whereas E2_150/E2_650 retain their immutable Stage5A1 native thresholds.
- No fusion model is promoted by this audit.
- Any fusion experiment must receive a separate pre-result scientific lock.
"""
    (report / "ATTEMPT5_SEQUENCE_COMPLEMENTARITY_Q1_REPORT.txt").write_text(report_text, encoding="utf-8")

    manifest_rows = []
    for p in sorted(report.rglob("*")):
        if p.is_file():
            import hashlib
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest_rows.append({"relative_path": str(p.relative_to(report)), "bytes": p.stat().st_size, "sha256": h})
    atomic_csv(report / "Q1_ASSET_MANIFEST.csv", pd.DataFrame(manifest_rows))

    print("ATTEMPT5 SEQUENCE COMPLEMENTARITY Q1 ASSETS: PASS")
    print("PNG: 600 DPI | PDF/SVG: vector | typography: bold/readable")
    print("Decision:", aud["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
