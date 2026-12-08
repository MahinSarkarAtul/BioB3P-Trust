#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import attempt5_explanation_stability_common_v1 as c


def final_paths(root: Path, seed: int, fold: int):
    d = root / c.PERM_DIR / f"seed_{seed:04d}" / f"fold_{fold:02d}"
    return d / "FOLD_RELIANCE_FINAL.json", d / "FOLD_RELIANCE_FINAL.npz"


def percentile_ci(x):
    x = np.asarray(x, float)
    return float(np.quantile(x, .025)), float(np.quantile(x, .975))


def load_all(root: Path, lock: dict, y: np.ndarray):
    S, G, R, N = len(c.SEEDS), len(c.GROUP_NAMES), c.PERMUTATION_REPEATS, c.EXPECTED_ROWS
    baseline = np.full((S, N), np.nan, float)
    stored = np.full((S, N), np.nan, float)
    perm = np.full((S, G, R, N), np.nan, np.float64)
    coverage = np.zeros((S, N), np.uint8)
    fold_meta = []
    for si, seed in enumerate(c.SEEDS):
        for fold in c.FOLDS:
            js, npz = final_paths(root, seed, fold)
            jo = c.read_json(c.require(js))
            if jo.get("status") != "PASS" or jo.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
                raise c.StageError(f"Permutation fold not bound to current lock seed={seed} fold={fold}")
            if jo.get("final_npz_sha256") != c.sha256_file(c.require(npz)):
                raise c.StageError(f"Permutation fold hash drift seed={seed} fold={fold}")
            with np.load(npz, allow_pickle=False) as z:
                idx = np.asarray(z["row_index"], int)
                yy = np.asarray(z["label"], np.int8)
                bp = np.asarray(z["baseline_probability"], float)
                sp = np.asarray(z["stored_m0_probability"], float)
                pp = np.asarray(z["permuted_probability"], np.float64)
                gn = [str(x) for x in np.asarray(z["group_names"]).tolist()]
            if gn != c.GROUP_NAMES:
                raise c.StageError(f"Group order drift seed={seed} fold={fold}")
            if pp.shape != (G, R, len(idx)):
                raise c.StageError(f"Permutation array shape drift seed={seed} fold={fold}")
            if not np.array_equal(yy, y[idx]):
                raise c.StageError(f"Permutation label alignment drift seed={seed} fold={fold}")
            if np.any(coverage[si, idx] != 0):
                raise c.StageError(f"Duplicate OOF coverage seed={seed} fold={fold}")
            baseline[si, idx] = bp
            stored[si, idx] = sp
            perm[si, :, :, idx] = pp
            coverage[si, idx] = 1
            fold_meta.append(jo)
    if not np.all(coverage == 1) or not np.isfinite(baseline).all() or not np.isfinite(stored).all() or not np.isfinite(perm).all():
        raise c.StageError("Incomplete five-seed OOF permutation coverage")
    return baseline, stored, perm, fold_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_lock_artifacts(root, lock)
    mi_aud = c.read_json(c.require(root / c.MI_AUDIT_REL))
    perm_aud = c.read_json(c.require(root / c.PERM_AUDIT_REL))
    if mi_aud.get("status") != "PASS" or mi_aud.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.StageError("MI stability audit is not bound to current lock")
    if perm_aud.get("status") != "PASS" or perm_aud.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.StageError("Permutation audit is not bound to current lock")

    bio, _, _, bundle, _, _ = c.load_parent(root)
    y = np.asarray(bundle.y, np.int8)
    baseline, stored, perm, fold_meta = load_all(root, lock, y)

    baseline_ens = baseline.mean(axis=0)
    stored_ens = stored.mean(axis=0)
    ensemble_max_abs = float(np.max(np.abs(baseline_ens - stored_ens)))
    if ensemble_max_abs > c.BASELINE_MAX_ABS_TOL:
        raise c.StageError(f"Five-seed baseline ensemble reproduction drift: {ensemble_max_abs}")

    base_auc = float(roc_auc_score(y, baseline_ens))
    base_ap = float(average_precision_score(y, baseline_ens))

    # Five-seed aggregation first, then Monte-Carlo averaging across the 3 frozen permutations.
    perm_seed_ensemble = perm.mean(axis=0)  # [group, repeat, row]
    perm_mc = perm_seed_ensemble.mean(axis=1)  # [group, row]

    rows = []
    repeat_rows = []
    for gi, name in enumerate(c.GROUP_NAMES):
        rep_dauc, rep_dap = [], []
        for rep in range(c.PERMUTATION_REPEATS):
            p = np.asarray(perm_seed_ensemble[gi, rep], float)
            au = float(roc_auc_score(y, p))
            apv = float(average_precision_score(y, p))
            da = base_auc - au
            dp = base_ap - apv
            rep_dauc.append(da)
            rep_dap.append(dp)
            repeat_rows.append({
                "group": name,
                "repeat": rep + 1,
                "permuted_auroc": au,
                "delta_auroc": da,
                "permuted_auprc": apv,
                "delta_auprc": dp,
            })
        pm = np.asarray(perm_mc[gi], float)
        au = float(roc_auc_score(y, pm))
        apv = float(average_precision_score(y, pm))
        rows.append({
            "group": name,
            "baseline_auroc": base_auc,
            "permuted_mc_auroc": au,
            "delta_auroc": base_auc - au,
            "repeat_delta_auroc_mean": float(np.mean(rep_dauc)),
            "repeat_delta_auroc_sd": float(np.std(rep_dauc, ddof=1)),
            "repeat_delta_auroc_min": float(np.min(rep_dauc)),
            "repeat_delta_auroc_max": float(np.max(rep_dauc)),
            "baseline_auprc": base_ap,
            "permuted_mc_auprc": apv,
            "delta_auprc": base_ap - apv,
            "repeat_delta_auprc_mean": float(np.mean(rep_dap)),
            "repeat_delta_auprc_sd": float(np.std(rep_dap, ddof=1)),
            "repeat_delta_auprc_min": float(np.min(rep_dap)),
            "repeat_delta_auprc_max": float(np.max(rep_dap)),
        })
    res = pd.DataFrame(rows)
    rep_df = pd.DataFrame(repeat_rows)

    # Paired class-stratified peptide bootstrap; 25 folds are never treated as independent units.
    B = int(lock["uncertainty"]["replicates"])
    rng = np.random.default_rng(int(lock["uncertainty"]["bootstrap_seed"]))
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    boot_dauc = np.empty((B, len(c.GROUP_NAMES)), np.float64)
    boot_dap = np.empty((B, len(c.GROUP_NAMES)), np.float64)
    for b in range(B):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        yb = y[idx]
        bb = baseline_ens[idx]
        bau = float(roc_auc_score(yb, bb))
        bap = float(average_precision_score(yb, bb))
        for gi in range(len(c.GROUP_NAMES)):
            pg = perm_mc[gi, idx]
            boot_dauc[b, gi] = bau - float(roc_auc_score(yb, pg))
            boot_dap[b, gi] = bap - float(average_precision_score(yb, pg))
        if (b + 1) % 500 == 0:
            print(f"Bootstrap {b+1}/{B}", flush=True)

    for gi, name in enumerate(c.GROUP_NAMES):
        lo, hi = percentile_ci(boot_dauc[:, gi])
        alo, ahi = percentile_ci(boot_dap[:, gi])
        res.loc[res.group == name, "delta_auroc_ci_low"] = lo
        res.loc[res.group == name, "delta_auroc_ci_high"] = hi
        res.loc[res.group == name, "delta_auprc_ci_low"] = alo
        res.loc[res.group == name, "delta_auprc_ci_high"] = ahi
        if lo > 0:
            signal = "POSITIVE_RELIANCE_SIGNAL"
        elif hi < 0:
            signal = "NEGATIVE_DELTA_SIGNAL"
        else:
            signal = "CI_INCLUDES_ZERO"
        res.loc[res.group == name, "auroc_reliance_signal"] = signal

    mi_group = pd.read_csv(root / c.MI_DIR / "TABLE_MI700_GROUP_STABILITY.csv")
    res = res.merge(mi_group, on="group", how="left", validate="one_to_one")
    res = res.sort_values("delta_auroc", ascending=False).reset_index(drop=True)

    outdir = root / c.RESULT_DIR
    report = root / c.REPORT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    c.atomic_csv(outdir / "TABLE_EXPLANATION_GROUP_RELIANCE.csv", res)
    c.atomic_csv(outdir / "TABLE_EXPLANATION_GROUP_RELIANCE_REPEATS.csv", rep_df)
    c.atomic_npz(
        outdir / "EXPLANATION_OOF_AGGREGATE.npz",
        label=y,
        baseline_five_seed_mean=np.asarray(baseline_ens, np.float64),
        stored_m0_five_seed_mean=np.asarray(stored_ens, np.float64),
        group_permuted_five_seed_by_repeat=np.asarray(perm_seed_ensemble, np.float64),
        group_permuted_mc_mean=np.asarray(perm_mc, np.float64),
        group_names=np.asarray(c.GROUP_NAMES),
        bootstrap_delta_auroc=np.asarray(boot_dauc, np.float32),
        bootstrap_delta_auprc=np.asarray(boot_dap, np.float32),
    )

    # Paper-ready copies of key tables.
    c.atomic_csv(report / "TABLE_EXPLANATION_GROUP_RELIANCE.csv", res)
    c.atomic_csv(report / "TABLE_MI700_GROUP_STABILITY.csv", mi_group)
    top_rich = pd.read_csv(root / c.MI_DIR / "TABLE_MI700_TOP50_STABLE_RICHREP.csv").head(20)
    c.atomic_csv(report / "TABLE_TOP20_STABLE_RICHREP_FEATURES.csv", top_rich)

    c.configure_plot()
    import matplotlib.pyplot as plt

    # Figure 1: primary held-out group reliance (ΔAUROC).
    d = res.sort_values("delta_auroc", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    yloc = np.arange(len(d))
    x = d.delta_auroc.to_numpy(float)
    lo = d.delta_auroc_ci_low.to_numpy(float)
    hi = d.delta_auroc_ci_high.to_numpy(float)
    ax.hlines(yloc, lo, hi, linewidth=1.5)
    ax.plot(x, yloc, "o")
    ax.axvline(0.0, linewidth=1.2)
    ax.set_yticks(yloc, d.group.tolist())
    ax.set_xlabel("Held-out group reliance, ΔAUROC (baseline − permuted)")
    ax.set_title("Frozen Representation-Group Reliance")
    ax.grid(axis="x", alpha=.25)
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_EXPLANATION_GROUP_RELIANCE_AUROC")
    plt.close(fig)

    # Figure 2: secondary AUPRC reliance.
    d2 = res.sort_values("delta_auprc", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    yloc = np.arange(len(d2))
    x = d2.delta_auprc.to_numpy(float)
    lo = d2.delta_auprc_ci_low.to_numpy(float)
    hi = d2.delta_auprc_ci_high.to_numpy(float)
    ax.hlines(yloc, lo, hi, linewidth=1.5)
    ax.plot(x, yloc, "o")
    ax.axvline(0.0, linewidth=1.2)
    ax.set_yticks(yloc, d2.group.tolist())
    ax.set_xlabel("Held-out group reliance, ΔAUPRC (baseline − permuted)")
    ax.set_title("Frozen Representation-Group Reliance — AUPRC")
    ax.grid(axis="x", alpha=.25)
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_EXPLANATION_GROUP_RELIANCE_AUPRC")
    plt.close(fig)

    # Figure 3: variance-eligibility-adjusted family enrichment in the frozen MI700 sets.
    g = mi_group.copy()
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    xx = np.arange(len(g))
    ax.bar(xx, g.eligible_adjusted_selection_enrichment.to_numpy(float))
    ax.axhline(1.0, linewidth=1.2, linestyle="--", label="Overall variance-eligible selection rate")
    ax.set_xticks(xx, g.group.tolist(), rotation=45, ha="right")
    ax.set_ylabel("Selection enrichment among variance-eligible dimensions")
    ax.set_title("MI700 Representation-Family Selection Stability")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_MI700_GROUP_SELECTION_STABILITY")
    plt.close(fig)

    # Figure 4: top interpretable RichRep features by selection frequency.
    tr = top_rich.sort_values(["selection_frequency", "fusion_index"], ascending=[True, False]).copy()
    labels = [str(x) if len(str(x)) <= 52 else str(x)[:49] + "..." for x in tr.feature_name]
    fig, ax = plt.subplots(figsize=(11.5, 8.5))
    yy = np.arange(len(tr))
    ax.barh(yy, tr.selection_frequency.to_numpy(float))
    ax.set_yticks(yy, labels)
    ax.set_xlabel("Selection frequency across 25 outer folds")
    ax.set_title("Most Stable RichRep Features in Frozen MI700 Selection")
    ax.set_xlim(0, 1.02)
    ax.grid(axis="x", alpha=.25)
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_STABLE_RICHREP_FEATURES")
    plt.close(fig)

    # Figure 5: pairwise selected-set overlap distribution (descriptive only).
    jac = pd.read_csv(root / c.MI_DIR / "TABLE_MI700_PAIRWISE_JACCARD.csv")
    fig, ax = plt.subplots(figsize=(8.5, 6.3))
    ax.hist(jac.jaccard.to_numpy(float), bins=20)
    ax.axvline(float(jac.jaccard.mean()), linestyle="--", label=f"Mean = {jac.jaccard.mean():.3f}")
    ax.set_xlabel("Pairwise Jaccard overlap of MI700 selected sets")
    ax.set_ylabel("Fold-pair count")
    ax.set_title("Frozen MI700 Selection-Set Stability")
    ax.legend()
    c.bold_ticks(ax)
    c.save_fig(fig, report / "FIG_MI700_PAIRWISE_JACCARD")
    plt.close(fig)

    # Asset manifest.
    assets = {}
    for p in sorted(report.glob("*")):
        if p.is_file():
            assets[str(p.relative_to(root))] = {"sha256": c.sha256_file(p), "bytes": p.stat().st_size}
    asset_manifest = {
        "stage": c.STAGE,
        "status": "PASS",
        "primary_main_figure": "FIG_EXPLANATION_GROUP_RELIANCE_AUROC",
        "secondary_main_candidate": "FIG_MI700_GROUP_SELECTION_STABILITY",
        "supplement_candidates": [
            "FIG_EXPLANATION_GROUP_RELIANCE_AUPRC",
            "FIG_STABLE_RICHREP_FEATURES",
            "FIG_MI700_PAIRWISE_JACCARD",
        ],
        "assets": assets,
    }
    c.atomic_json(report / "Q1_ASSET_MANIFEST.json", asset_manifest)

    strongest = res.iloc[0]
    decision = "EXPLANATION_STABILITY_CHARACTERIZED_NO_MODEL_CHANGE"
    audit = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "scientific_decision": decision,
        "official_development_anchor_changed": False,
        "baseline_five_seed_auroc": base_auc,
        "baseline_five_seed_auprc": base_ap,
        "baseline_ensemble_reproduction_max_abs": ensemble_max_abs,
        "primary_metric": "delta_AUROC = baseline - 3-repeat Monte-Carlo group-permuted",
        "secondary_metric": "delta_AUPRC = baseline - 3-repeat Monte-Carlo group-permuted",
        "bootstrap": {
            "unit": "peptide row",
            "type": "paired class-stratified",
            "replicates": B,
            "seed": int(lock["uncertainty"]["bootstrap_seed"]),
        },
        "strongest_descriptive_group_by_delta_auroc": {
            "group": str(strongest.group),
            "delta_auroc": float(strongest.delta_auroc),
            "ci_low": float(strongest.delta_auroc_ci_low),
            "ci_high": float(strongest.delta_auroc_ci_high),
        },
        "claim_guardrails": [
            "Permutation reliance is predictive reliance, not causal biological importance.",
            "Correlated representation groups can share or redundantly encode information.",
            "The 25 outer folds are repeated partitions, not 25 independent datasets.",
            "This stage explains the current-environment matched M0 implementation, not exact historical TabPFN-7.1.1 internals.",
            "No representation group result changes the frozen model, threshold, or official development anchor.",
        ],
        "model_selection_performed": False,
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
        "artifact_sha256": {
            str(p.relative_to(root)): c.sha256_file(p)
            for p in sorted(list(outdir.glob("*")) + list(report.glob("*"))) if p.is_file()
        },
    }
    c.atomic_json(root / c.ANALYSIS_AUDIT_REL, audit)

    print("\nATTEMPT5 EXPLANATION/STABILITY ANALYSIS/Q1: PASS")
    print(f"Five-seed baseline AUROC   : {base_auc:.6f}")
    print(f"Five-seed baseline AUPRC   : {base_ap:.6f}")
    print(f"Baseline reproduction max  : {ensemble_max_abs:.3e}")
    print(f"Strongest ΔAUROC group     : {strongest.group} | Δ={float(strongest.delta_auroc):+.6f} [{float(strongest.delta_auroc_ci_low):+.6f}, {float(strongest.delta_auroc_ci_high):+.6f}]")
    print(f"Scientific decision        : {decision}")
    print("Deployment/development anchor changed: NO")
    print("Challenge predictions used : NO")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
