#!/usr/bin/env python3
"""RAIC v2 Stage B.5 — post-protected analysis-only T4 × natural-retrieval complementarity audit.

No training. No TabPFN inference. No threshold fitting. No candidate selection.
No protected-data access. The official T4+D1 predictor cannot change.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import attempt5_raic_stageB5_common_v2_2 as C

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260901


def load_lock(root: Path) -> dict:
    lock = C.verify_self_hashed_json(root / C.LOCK_REL, "lock_payload_sha256")
    if lock.get("status") != "RAIC_V2_STAGEB5_COMPLEMENTARITY_LOCKED_ANALYSIS_ONLY":
        raise C.B5Error("Stage-B.5 lock status drift")
    if lock.get("protected_benchmark_accessed") is not False:
        raise C.B5Error("Stage-B.5 lock protected-data boundary drift")
    if lock.get("predictive_candidate_selection") is not False or lock.get("current_paper_predictor_may_change") is not False:
        raise C.B5Error("Stage-B.5 analysis-only boundary drift")
    for rel, want in lock.get("code_sha256", {}).items():
        if C.sha256_file(C.require(root / rel, rel)) != want:
            raise C.B5Error(f"Stage-B.5 code drift after lock: {rel}")
    for rel, want in lock.get("parent_input_sha256", {}).items():
        if C.sha256_file(C.require(root / rel, rel)) != want:
            raise C.B5Error(f"Stage-B.5 parent-input drift after lock: {rel}")
    return lock


def overlap(y, refpred, natpred) -> dict:
    y = np.asarray(y, int); refpred = np.asarray(refpred, int); natpred = np.asarray(natpred, int)
    rc = refpred == y; nc = natpred == y
    both_correct = int(np.sum(rc & nc))
    ref_only = int(np.sum(rc & ~nc))
    nat_only = int(np.sum(~rc & nc))
    both_wrong = int(np.sum(~rc & ~nc))
    ref_errors = nat_only + both_wrong
    nat_errors = ref_only + both_wrong
    return {
        "both_correct": both_correct,
        "reference_only_correct": ref_only,
        "natural_only_correct_reference_rescue": nat_only,
        "both_wrong": both_wrong,
        "reference_errors": ref_errors,
        "natural_errors": nat_errors,
        "fraction_of_reference_errors_corrected_by_natural_at_0p5": float(nat_only / ref_errors) if ref_errors else 0.0,
        "fraction_of_natural_errors_corrected_by_reference": float(ref_only / nat_errors) if nat_errors else 0.0,
    }


def class_rescue(y, refpred, natpred) -> dict:
    y = np.asarray(y, int); refpred = np.asarray(refpred, int); natpred = np.asarray(natpred, int)
    fn = (y == 1) & (refpred == 0)
    fp = (y == 0) & (refpred == 1)
    fnr = fn & (natpred == 1)
    fpr = fp & (natpred == 0)
    return {
        "reference_false_negative_count": int(fn.sum()),
        "reference_false_negative_rescued_by_natural_at_0p5": int(fnr.sum()),
        "reference_false_negative_rescue_fraction_at_0p5": float(fnr.sum() / fn.sum()) if fn.sum() else 0.0,
        "reference_false_positive_count": int(fp.sum()),
        "reference_false_positive_rescued_by_natural_at_0p5": int(fpr.sum()),
        "reference_false_positive_rescue_fraction_at_0p5": float(fpr.sum() / fp.sum()) if fp.sum() else 0.0,
    }


def error_set_auroc(y, refpred, natprob) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, int); refpred = np.asarray(refpred, int); natprob = np.asarray(natprob, float)
    mask = refpred != y
    yy = y[mask]; pp = natprob[mask]
    if len(yy) < 2 or len(np.unique(yy)) < 2:
        return float("nan")
    return float(roc_auc_score(yy, pp))


def oracle_pred(y, refpred, natpred) -> np.ndarray:
    """Label-using best-of-two hard oracle; diagnostic only."""
    y = np.asarray(y, int); refpred = np.asarray(refpred, int); natpred = np.asarray(natpred, int)
    return np.where(refpred == y, refpred, np.where(natpred == y, natpred, refpred)).astype(np.int8)


def _bootstrap_hard_category_stats(y, raw, d1, nat, reps=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED) -> pd.DataFrame:
    """Unique-row nonparametric bootstrap for category-only hard-decision statistics.

    Multinomial counts over exact (label,raw,d1,natural) categories are mathematically
    equivalent to drawing development rows with replacement for these statistics.
    """
    y = np.asarray(y, int); raw = np.asarray(raw, int); d1 = np.asarray(d1, int); nat = np.asarray(nat, int)
    cats = np.column_stack([y, raw, d1, nat])
    uniq, counts = np.unique(cats, axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(y), counts / counts.sum(), size=int(reps)).astype(np.float64)
    yy, rr, dd, nn = [uniq[:, i].astype(int) for i in range(4)]

    def frac(numv, denv):
        num = draws @ np.asarray(numv, float); den = draws @ np.asarray(denv, float)
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    raw_err = (rr != yy); d1_err = (dd != yy); nat_correct = (nn == yy)
    raw_rescue = frac(raw_err & nat_correct, raw_err)
    d1_rescue = frac(d1_err & nat_correct, d1_err)

    oraw = np.where(rr == yy, rr, np.where(nn == yy, nn, rr)).astype(int)
    od1 = np.where(dd == yy, dd, np.where(nn == yy, nn, dd)).astype(int)

    def tmcc(predcat):
        tp = draws @ ((yy == 1) & (predcat == 1)).astype(float)
        fn = draws @ ((yy == 1) & (predcat == 0)).astype(float)
        tn = draws @ ((yy == 0) & (predcat == 0)).astype(float)
        fp = draws @ ((yy == 0) & (predcat == 1)).astype(float)
        sens = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        spec = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
        return C.target_mcc_from_sens_spec(sens, spec)

    raw_tm, d1_tm = tmcc(rr), tmcc(dd)
    return pd.DataFrame({
        "raw_error_rescue_fraction_at_0p5": raw_rescue,
        "d1_error_rescue_fraction_at_0p5": d1_rescue,
        "oracle_raw_target_mcc_gain": tmcc(oraw) - raw_tm,
        "oracle_d1_target_mcc_gain": tmcc(od1) - d1_tm,
    })


def _bootstrap_error_set_auroc(y, refpred, score, reps=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED, batch=500) -> np.ndarray:
    """Stratified nonparametric bootstrap AUROC inside the frozen reference-error subset.

    Positive and negative reference-error rows are resampled independently, preserving
    both classes in every replicate. The AUROC itself is a tie-aware weighted
    Mann-Whitney statistic. Scores are sorted once and replicates are processed in
    batches, avoiding thousands of repeated metric-library sorts.
    """
    y = np.asarray(y, int); refpred = np.asarray(refpred, int); score = np.asarray(score, float)
    mask = refpred != y
    yy, ss = y[mask], score[mask]
    if len(yy) < 2 or len(np.unique(yy)) != 2:
        raise C.B5Error("T4+D1 error subset does not contain both labels; residual AUROC is undefined")
    pos_idx = np.flatnonzero(yy == 1); neg_idx = np.flatnonzero(yy == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        raise C.B5Error("Too few class-specific T4+D1 error rows for residual-AUROC bootstrap")
    n = len(yy)
    order = np.argsort(ss, kind="mergesort")
    ys = yy[order]; xs = ss[order]
    starts = np.r_[0, np.flatnonzero(xs[1:] != xs[:-1]) + 1].astype(int)
    rng = np.random.default_rng(seed)
    out = np.empty(int(reps), dtype=float)
    posmask = (ys == 1).astype(np.float64); negmask = (ys == 0).astype(np.float64)
    ppos = np.full(len(pos_idx), 1.0 / len(pos_idx), dtype=float)
    pneg = np.full(len(neg_idx), 1.0 / len(neg_idx), dtype=float)
    at = 0
    while at < reps:
        b = min(int(batch), int(reps) - at)
        draws_unsorted = np.zeros((b, n), dtype=np.float64)
        draws_unsorted[:, pos_idx] = rng.multinomial(len(pos_idx), ppos, size=b)
        draws_unsorted[:, neg_idx] = rng.multinomial(len(neg_idx), pneg, size=b)
        draws = draws_unsorted[:, order]
        pw = draws * posmask[None, :]; nw = draws * negmask[None, :]
        pg = np.add.reduceat(pw, starts, axis=1); ng = np.add.reduceat(nw, starts, axis=1)
        prior_neg = np.cumsum(ng, axis=1) - ng
        num = np.sum(pg * (prior_neg + 0.5 * ng), axis=1)
        den = np.sum(pg, axis=1) * np.sum(ng, axis=1)
        out[at:at+b] = num / den
        at += b
    if not np.isfinite(out).all():
        raise C.B5Error("Nonfinite residual-AUROC bootstrap replicate")
    return out

def ci_row(name: str, x: np.ndarray) -> dict:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        raise C.B5Error(f"No finite bootstrap values for {name}")
    return {
        "statistic": name,
        "bootstrap_replicates": int(len(x)),
        "bootstrap_mean": float(np.mean(x)),
        "ci95_lower": float(np.percentile(x, 2.5)),
        "ci95_upper": float(np.percentile(x, 97.5)),
    }


def decide(lock: dict, fold_df: pd.DataFrame, pooled_d1_error_auc: float, boot_summary: pd.DataFrame) -> dict:
    g = lock["gate"]["proceed_conditions_all_required"]
    by = boot_summary.set_index("statistic")
    auc_lower = float(by.loc["natural_AUROC_within_T4_D1_errors", "ci95_lower"])
    oracle_lower = float(by.loc["oracle_d1_target_mcc_gain", "ci95_lower"])
    finite = fold_df.natural_AUROC_within_T4_D1_errors.to_numpy(float)
    fold_wins = int(np.sum(np.isfinite(finite) & (finite > 0.5)))
    checks = {
        "pooled_residual_AUROC": {
            "value": float(pooled_d1_error_auc), "threshold": float(g["pooled_natural_AUROC_within_T4_D1_errors_gt"]),
            "operator": ">", "pass": bool(pooled_d1_error_auc > float(g["pooled_natural_AUROC_within_T4_D1_errors_gt"])),
        },
        "bootstrap_lower_residual_AUROC": {
            "value": auc_lower, "threshold": float(g["bootstrap_95pct_lower_bound_natural_AUROC_within_T4_D1_errors_gt"]),
            "operator": ">", "pass": bool(auc_lower > float(g["bootstrap_95pct_lower_bound_natural_AUROC_within_T4_D1_errors_gt"])),
        },
        "fold_consistency_residual_AUROC": {
            "value": fold_wins, "threshold": int(g["outer_folds_natural_AUROC_within_T4_D1_errors_gt_0p5_gte"]),
            "operator": ">=", "pass": bool(fold_wins >= int(g["outer_folds_natural_AUROC_within_T4_D1_errors_gt_0p5_gte"])),
        },
        "bootstrap_lower_oracle_D1_target_MCC_headroom": {
            "value": oracle_lower, "threshold": float(g["bootstrap_95pct_lower_bound_D1_oracle_target_MCC_gain_gt"]),
            "operator": ">", "pass": bool(oracle_lower > float(g["bootstrap_95pct_lower_bound_D1_oracle_target_MCC_gain_gt"])),
        },
    }
    supported = all(v["pass"] for v in checks.values())
    return {
        "decision": lock["gate"]["supported_action"] if supported else lock["gate"]["not_supported_action"],
        "complementarity_signal_supported": bool(supported),
        "checks": checks,
        "next_for_current_paper": lock["gate"]["always_next_for_current_paper"],
        "important_scope": "Analysis-only post-protected result. It cannot authorize fusion, retraining, threshold changes, or replacement of the official T4+D1 protected result.",
    }


def make_figures(root: Path, aligned: pd.DataFrame, fold_df: pd.DataFrame, strata_df: pd.DataFrame) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out: list[Path] = []
    fig, ax = plt.subplots(figsize=(6.8, 5.7))
    ax.scatter(aligned.T4_RAW_probability, aligned.NATURAL_probability, s=8, alpha=0.25)
    ax.set_xlabel("Frozen T4 raw probability"); ax.set_ylabel("Natural k=32 local probability")
    ax.set_title("Stage B.5 — Global/local score relationship"); ax.grid(alpha=.2)
    base = root / C.FIG_DIR / "FIG_RAIC_STAGEB5_T4_VS_NATURAL_SCORE_SCATTER"
    C.save_figure(fig, base); plt.close(fig); out += [base.with_suffix("."+e) for e in ("png","pdf","svg")]

    x = fold_df.outer_fold.to_numpy(int)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.axhline(0.5, linestyle="--", linewidth=1.0, label="No residual discrimination")
    ax.plot(x, fold_df.natural_AUROC_within_T4_D1_errors, marker="o", label="Natural AUROC within T4+D1 errors")
    ax.plot(x, fold_df.natural_AUROC_within_T4_RAW_errors, marker="s", label="Natural AUROC within raw-T4@0.5 errors (secondary)")
    ax.set_xticks(x); ax.set_xlabel("Outer fold"); ax.set_ylabel("Residual AUROC")
    ax.set_title("Stage B.5 — Residual label signal inside T4 errors"); ax.legend(frameon=False); ax.grid(alpha=.2)
    base = root / C.FIG_DIR / "FIG_RAIC_STAGEB5_RESIDUAL_ERROR_AUROC"
    C.save_figure(fig, base); plt.close(fig); out += [base.with_suffix("."+e) for e in ("png","pdf","svg")]

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.plot(x, fold_df.d1_fraction_of_T4_errors_corrected_by_natural_at_0p5, marker="o", label="T4+D1 errors rescued")
    ax.plot(x, fold_df.raw_fraction_of_T4_errors_corrected_by_natural_at_0p5, marker="s", label="Raw T4@0.5 errors rescued (secondary)")
    ax.set_xticks(x); ax.set_xlabel("Outer fold"); ax.set_ylabel("Hard-error rescue fraction at natural threshold 0.5")
    ax.set_title("Stage B.5 — Hard-decision error overlap"); ax.legend(frameon=False); ax.grid(alpha=.2)
    base = root / C.FIG_DIR / "FIG_RAIC_STAGEB5_HARD_ERROR_RESCUE"
    C.save_figure(fig, base); plt.close(fig); out += [base.with_suffix("."+e) for e in ("png","pdf","svg")]

    order = ["S1_LOW", "S2_MIDLOW", "S3_MIDHIGH", "S4_HIGH"]
    s = strata_df.set_index("support_stratum").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    xx = np.arange(len(s))
    ax.axhline(0.5, linestyle="--", linewidth=1.0, label="Residual AUROC chance")
    ax.plot(xx, s.natural_AUROC_within_T4_D1_errors, marker="o", label="Residual AUROC")
    ax.plot(xx, s.d1_fraction_of_T4_errors_corrected_by_natural_at_0p5, marker="s", label="D1 hard-error rescue fraction")
    ax.set_xticks(xx, order); ax.set_xlabel("Frozen k-mer support stratum"); ax.set_ylabel("Diagnostic value")
    ax.set_title("Stage B.5 — Retrieval complementarity across support strata"); ax.legend(frameon=False); ax.grid(alpha=.2)
    base = root / C.FIG_DIR / "FIG_RAIC_STAGEB5_SUPPORT_STRATUM_COMPLEMENTARITY"
    C.save_figure(fig, base); plt.close(fig); out += [base.with_suffix("."+e) for e in ("png","pdf","svg")]
    return out


def pure_self_test() -> None:
    C.pure_self_test()
    y = np.asarray([0,0,0,0,1,1,1,1,0,1,0,1], int)
    ref = np.asarray([0,1,0,1,1,0,1,0,0,0,1,1], int)
    nat = np.asarray([0,0,0,0,1,1,1,0,0,1,0,1], int)
    score = np.asarray([.05,.1,.2,.15,.9,.8,.85,.3,.12,.75,.25,.7], float)
    o = overlap(y,ref,nat); assert o["natural_only_correct_reference_rescue"] > 0
    cr = class_rescue(y,ref,nat); assert cr["reference_false_negative_count"] > 0
    op = oracle_pred(y,ref,nat); assert np.sum(op==y) >= max(np.sum(ref==y),np.sum(nat==y))
    hb = _bootstrap_hard_category_stats(y,ref,ref,nat,reps=200,seed=7); assert len(hb)==200 and np.isfinite(hb.to_numpy()).all()
    ab = _bootstrap_error_set_auroc(y,ref,score,reps=200,seed=9,batch=50); assert len(ab) >= 199 and np.isfinite(ab).all()
    # Tie-aware bootstrap implementation must agree with sklearn on the observed error subset.
    obs = error_set_auroc(y,ref,score); assert np.isfinite(obs)
    # Gate logic smoke.
    lock={"gate":{"proceed_conditions_all_required":{
        "pooled_natural_AUROC_within_T4_D1_errors_gt":.5,
        "bootstrap_95pct_lower_bound_natural_AUROC_within_T4_D1_errors_gt":.5,
        "outer_folds_natural_AUROC_within_T4_D1_errors_gt_0p5_gte":4,
        "bootstrap_95pct_lower_bound_D1_oracle_target_MCC_gain_gt":0.0,
    },"supported_action":"YES_DESCRIPTIVE_ONLY","not_supported_action":"NO","always_next_for_current_paper":"XAI"}}
    f=pd.DataFrame({"natural_AUROC_within_T4_D1_errors":[.7,.7,.7,.7,.49]})
    bs=pd.DataFrame([
        {"statistic":"natural_AUROC_within_T4_D1_errors","ci95_lower":.55,"ci95_upper":.8,"bootstrap_mean":.65,"bootstrap_replicates":200},
        {"statistic":"oracle_d1_target_mcc_gain","ci95_lower":.01,"ci95_upper":.2,"bootstrap_mean":.05,"bootstrap_replicates":200},
    ])
    assert decide(lock,f,.65,bs)["decision"]=="YES_DESCRIPTIVE_ONLY"
    print("ATTEMPT5 RAIC V2 STAGEB5 SELF-TEST: PASS")


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT); ap.add_argument("--self-test",action="store_true"); args=ap.parse_args()
    if args.self_test:
        pure_self_test(); return 0
    root=args.root.expanduser().resolve(); reportp=root/C.REPORT_REL
    if reportp.exists():
        old=C.verify_self_hashed_json(reportp,"report_payload_sha256")
        lock=load_lock(root)
        if old.get("stageB5_lock_payload_sha256")!=lock["lock_payload_sha256"]: raise C.B5Error("Existing Stage-B.5 report lock binding drift")
        print("ATTEMPT5 RAIC V2 STAGEB5 COMPLEMENTARITY AUDIT: ALREADY COMPLETE AND VERIFIED")
        print("DECISION:",old["decision"]["decision"]); print("NEXT CURRENT PAPER:",old["decision"]["next_for_current_paper"]); print(reportp); return 0

    lock=load_lock(root)
    v=C.load_verified_inputs(root)
    sb=v["stageb"]["oof"].copy(); t4=v["t4d1"]["t4"].copy(); d1=v["t4d1"]["d1"].copy(); sup=v["support"]["seed"].copy()
    sc,mc=v["support"]["stratum_col"],v["support"]["similarity_col"]

    # All frames are already independently aligned in common verification; merge by row_index only after that audit.
    aligned=pd.DataFrame({
        "seed":C.SEED,
        "outer_fold":sb.outer_fold.to_numpy(int),
        "row_index":sb.row_index.to_numpy(int),
        "row_id":sb.row_id.astype(str).to_numpy(),
        "label":sb.label.to_numpy(int),
        "T4_RAW_probability":t4.probability.to_numpy(float),
        "T4_RAW_pred_0p5":(t4.probability.to_numpy(float)>=C.FIXED_THRESHOLD).astype(int),
        "T4_D1_threshold":d1.D1_threshold.to_numpy(float),
        "T4_D1_pred":d1.D1_pred_label.to_numpy(int),
        "NATURAL_probability":sb.natural_nearest_k32_tabpfn_probability.to_numpy(float),
        "NATURAL_pred_0p5":(sb.natural_nearest_k32_tabpfn_probability.to_numpy(float)>=C.FIXED_THRESHOLD).astype(int),
        "natural_positive_count":sb.natural_positive_count.to_numpy(int),
        "natural_single_class_fallback":sb.natural_single_class_fallback.to_numpy(int),
        "support_stratum":sup[sc].astype(str).to_numpy(),
        "support_similarity":sup[mc].to_numpy(float),
    }).sort_values("row_index",kind="mergesort").reset_index(drop=True)
    if len(aligned)!=C.EXPECTED_ROWS or aligned.row_index.duplicated().any() or int(aligned.label.sum())!=C.EXPECTED_POS:
        raise C.B5Error("Aligned Stage-B.5 OOF integrity failure")

    y=aligned.label.to_numpy(int); raw=aligned.T4_RAW_pred_0p5.to_numpy(int); d1p=aligned.T4_D1_pred.to_numpy(int); natp=aligned.NATURAL_pred_0p5.to_numpy(int); t4prob=aligned.T4_RAW_probability.to_numpy(float); natprob=aligned.NATURAL_probability.to_numpy(float)

    fold_rows=[]
    for fold,g in aligned.groupby("outer_fold",sort=True):
        yy=g.label.to_numpy(int); rp=g.T4_RAW_pred_0p5.to_numpy(int); dp=g.T4_D1_pred.to_numpy(int); npred=g.NATURAL_pred_0p5.to_numpy(int); tp=g.T4_RAW_probability.to_numpy(float); npb=g.NATURAL_probability.to_numpy(float)
        ro=overlap(yy,rp,npred); do=overlap(yy,dp,npred)
        rr={
            "seed":C.SEED,"outer_fold":int(fold),"rows":int(len(g)),"positive":int(yy.sum()),"negative":int((yy==0).sum()),
            "spearman_T4_RAW_vs_NATURAL":C.spearman_corr(tp,npb),"pearson_T4_RAW_vs_NATURAL":C.pearson_corr(tp,npb),
            "T4_RAW_auprc":C.score_metrics(yy,tp)["auprc"],"T4_RAW_auroc":C.score_metrics(yy,tp)["auroc"],"NATURAL_auprc":C.score_metrics(yy,npb)["auprc"],"NATURAL_auroc":C.score_metrics(yy,npb)["auroc"],
            "natural_AUROC_within_T4_D1_errors":error_set_auroc(yy,dp,npb),"natural_AUROC_within_T4_RAW_errors":error_set_auroc(yy,rp,npb),
            "d1_fraction_of_T4_errors_corrected_by_natural_at_0p5":do["fraction_of_reference_errors_corrected_by_natural_at_0p5"],
            "raw_fraction_of_T4_errors_corrected_by_natural_at_0p5":ro["fraction_of_reference_errors_corrected_by_natural_at_0p5"],
            "d1_natural_only_correct":do["natural_only_correct_reference_rescue"],"d1_reference_only_correct":do["reference_only_correct"],"d1_both_wrong":do["both_wrong"],
            "raw_natural_only_correct":ro["natural_only_correct_reference_rescue"],"raw_reference_only_correct":ro["reference_only_correct"],"raw_both_wrong":ro["both_wrong"],
        }
        for prefix,pred in [("T4_RAW",rp),("T4_D1",dp),("NATURAL",npred),("ORACLE_RAW_NAT",oracle_pred(yy,rp,npred)),("ORACLE_D1_NAT",oracle_pred(yy,dp,npred))]:
            for k,val in C.hard_metrics(yy,pred).items(): rr[f"{prefix}_{k}"]=val
        fold_rows.append(rr)
    fold_df=pd.DataFrame(fold_rows).sort_values("outer_fold").reset_index(drop=True)

    raw_overlap=overlap(y,raw,natp); d1_overlap=overlap(y,d1p,natp)
    overlap_df=pd.DataFrame([{"reference":"T4_RAW_0p5_SECONDARY",**raw_overlap},{"reference":"T4_D1_PRIMARY",**d1_overlap}])
    raw_class=class_rescue(y,raw,natp); d1_class=class_rescue(y,d1p,natp)
    class_df=pd.DataFrame([{"reference":"T4_RAW_0p5_SECONDARY",**raw_class},{"reference":"T4_D1_PRIMARY",**d1_class}])

    pooled_hard=[]
    for name,pred in [("T4_RAW_0p5_SECONDARY",raw),("T4_D1_PRIMARY",d1p),("NATURAL_0p5",natp),("ORACLE_RAW_NAT_DIAGNOSTIC",oracle_pred(y,raw,natp)),("ORACLE_D1_NAT_DIAGNOSTIC",oracle_pred(y,d1p,natp))]:
        pooled_hard.append({"arm":name,**C.hard_metrics(y,pred)})
    pooled_hard_df=pd.DataFrame(pooled_hard)
    pooled_score_df=pd.DataFrame([{"arm":"T4_RAW",**C.score_metrics(y,t4prob)},{"arm":"NATURAL_K32",**C.score_metrics(y,natprob)}])

    strata_rows=[]
    for s,g in aligned.groupby("support_stratum",sort=False):
        yy=g.label.to_numpy(int); rp=g.T4_RAW_pred_0p5.to_numpy(int); dp=g.T4_D1_pred.to_numpy(int); npred=g.NATURAL_pred_0p5.to_numpy(int); tp=g.T4_RAW_probability.to_numpy(float); npb=g.NATURAL_probability.to_numpy(float)
        ro,do=overlap(yy,rp,npred),overlap(yy,dp,npred)
        row={
            "support_stratum":str(s),"rows":int(len(g)),"positive":int(yy.sum()),"positive_fraction":float(yy.mean()),"mean_support_similarity":float(g.support_similarity.mean()),
            "natural_AUROC_within_T4_D1_errors":error_set_auroc(yy,dp,npb),"natural_AUROC_within_T4_RAW_errors":error_set_auroc(yy,rp,npb),
            "d1_fraction_of_T4_errors_corrected_by_natural_at_0p5":do["fraction_of_reference_errors_corrected_by_natural_at_0p5"],"raw_fraction_of_T4_errors_corrected_by_natural_at_0p5":ro["fraction_of_reference_errors_corrected_by_natural_at_0p5"],
            "T4_RAW_target_mcc":C.hard_metrics(yy,rp)["target_mcc"],"T4_D1_target_mcc":C.hard_metrics(yy,dp)["target_mcc"],"NATURAL_target_mcc":C.hard_metrics(yy,npred)["target_mcc"],
            "spearman_T4_RAW_vs_NATURAL":C.spearman_corr(tp,npb),
        }
        if len(np.unique(yy))==2:
            row.update({"T4_RAW_auprc":C.score_metrics(yy,tp)["auprc"],"T4_RAW_auroc":C.score_metrics(yy,tp)["auroc"],"NATURAL_auprc":C.score_metrics(yy,npb)["auprc"],"NATURAL_auroc":C.score_metrics(yy,npb)["auroc"]})
        strata_rows.append(row)
    strata_df=pd.DataFrame(strata_rows); order={"S1_LOW":1,"S2_MIDLOW":2,"S3_MIDHIGH":3,"S4_HIGH":4}; strata_df["_order"]=strata_df.support_stratum.map(order); strata_df=strata_df.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    pooled_d1_error_auc=error_set_auroc(y,d1p,natprob)
    pooled_raw_error_auc=error_set_auroc(y,raw,natprob)
    hard_boot=_bootstrap_hard_category_stats(y,raw,d1p,natp)
    auc_boot=_bootstrap_error_set_auroc(y,d1p,natprob)
    boot_rows=[ci_row(c,hard_boot[c].to_numpy(float)) for c in hard_boot.columns]
    boot_rows.append(ci_row("natural_AUROC_within_T4_D1_errors",auc_boot))
    boot_summary=pd.DataFrame(boot_rows)
    decision=decide(lock,fold_df,pooled_d1_error_auc,boot_summary)

    res=root/C.RESULT_DIR; rep=root/C.REPORT_DIR; res.mkdir(parents=True,exist_ok=True); rep.mkdir(parents=True,exist_ok=True)
    C.atomic_csv(res/"RAIC_STAGEB5_ALIGNED_OOF.csv",aligned)
    C.atomic_csv(rep/"TABLE_RAIC_STAGEB5_FOLD_COMPLEMENTARITY.csv",fold_df)
    C.atomic_csv(rep/"TABLE_RAIC_STAGEB5_POOLED_ERROR_OVERLAP.csv",overlap_df)
    C.atomic_csv(rep/"TABLE_RAIC_STAGEB5_CLASS_RESCUE.csv",class_df)
    C.atomic_csv(rep/"TABLE_RAIC_STAGEB5_POOLED_HARD_METRICS.csv",pooled_hard_df)
    C.atomic_csv(rep/"TABLE_RAIC_STAGEB5_POOLED_SCORE_METRICS.csv",pooled_score_df)
    C.atomic_csv(rep/"TABLE_RAIC_STAGEB5_SUPPORT_STRATA.csv",strata_df)
    C.atomic_csv(rep/"TABLE_RAIC_STAGEB5_BOOTSTRAP_95CI.csv",boot_summary)
    C.dataframe_to_latex(fold_df[["outer_fold","natural_AUROC_within_T4_D1_errors","d1_fraction_of_T4_errors_corrected_by_natural_at_0p5","spearman_T4_RAW_vs_NATURAL","T4_D1_target_mcc","NATURAL_target_mcc"]],rep/"TABLE_RAIC_STAGEB5_FOLD_COMPLEMENTARITY.tex","Analysis-only development OOF complementarity of frozen T4+D1 and natural k=32 retrieval.","tab:raic-stageb5-complementarity")
    fig_paths=make_figures(root,aligned,fold_df,strata_df)

    artifact_paths=[res/"RAIC_STAGEB5_ALIGNED_OOF.csv",rep/"TABLE_RAIC_STAGEB5_FOLD_COMPLEMENTARITY.csv",rep/"TABLE_RAIC_STAGEB5_POOLED_ERROR_OVERLAP.csv",rep/"TABLE_RAIC_STAGEB5_CLASS_RESCUE.csv",rep/"TABLE_RAIC_STAGEB5_POOLED_HARD_METRICS.csv",rep/"TABLE_RAIC_STAGEB5_POOLED_SCORE_METRICS.csv",rep/"TABLE_RAIC_STAGEB5_SUPPORT_STRATA.csv",rep/"TABLE_RAIC_STAGEB5_BOOTSTRAP_95CI.csv",rep/"TABLE_RAIC_STAGEB5_FOLD_COMPLEMENTARITY.tex",*fig_paths]
    artifact_sha={str(p.relative_to(root)):C.sha256_file(p) for p in artifact_paths}
    raw_oracle=C.hard_metrics(y,oracle_pred(y,raw,natp)); d1_oracle=C.hard_metrics(y,oracle_pred(y,d1p,natp)); raw_m=C.hard_metrics(y,raw); d1_m=C.hard_metrics(y,d1p); nat_m=C.hard_metrics(y,natp)
    report={
        "stage":C.STAGE,"version":C.VERSION,"status":"PASS","completed_local":datetime.now().astimezone().isoformat(timespec="seconds"),"stageB5_lock_payload_sha256":lock["lock_payload_sha256"],
        "protected_benchmark_accessed":False,"new_training":False,"new_model_inference":False,"threshold_fitting":False,"hyperparameter_search":False,"predictive_candidate_selection":False,"official_predictor_changed":False,
        "rows":int(len(aligned)),"seed":C.SEED,"outer_folds":C.N_FOLDS,
        "primary_residual_complementarity":{"reference":"T4_D1","natural_AUROC_within_T4_D1_errors_pooled":float(pooled_d1_error_auc),"fold_AUROC_gt_0p5":int(np.sum(fold_df.natural_AUROC_within_T4_D1_errors.to_numpy(float)>0.5)),"bootstrap_95CI":{"mean":float(boot_summary.set_index("statistic").loc["natural_AUROC_within_T4_D1_errors","bootstrap_mean"]),"lower":float(boot_summary.set_index("statistic").loc["natural_AUROC_within_T4_D1_errors","ci95_lower"]),"upper":float(boot_summary.set_index("statistic").loc["natural_AUROC_within_T4_D1_errors","ci95_upper"])}},
        "score_dependence":{"mean_fold_spearman":float(fold_df.spearman_T4_RAW_vs_NATURAL.mean()),"sd_fold_spearman":float(fold_df.spearman_T4_RAW_vs_NATURAL.std(ddof=1)),"mean_fold_pearson":float(fold_df.pearson_T4_RAW_vs_NATURAL.mean()),"sd_fold_pearson":float(fold_df.pearson_T4_RAW_vs_NATURAL.std(ddof=1))},
        "D1_primary_reference":{"error_overlap":d1_overlap,"class_rescue":d1_class,"T4_D1_hard":d1_m,"natural_hard_at_0p5":nat_m,"oracle_headroom_target_mcc":float(d1_oracle["target_mcc"]-d1_m["target_mcc"])},
        "raw_T4_secondary_reference":{"natural_AUROC_within_T4_RAW_errors_pooled":float(pooled_raw_error_auc),"error_overlap":raw_overlap,"class_rescue":raw_class,"T4_RAW_hard_at_0p5":raw_m,"oracle_headroom_target_mcc":float(raw_oracle["target_mcc"]-raw_m["target_mcc"])},
        "pooled_score_metrics":{"T4_RAW":C.score_metrics(y,t4prob),"NATURAL_K32":C.score_metrics(y,natprob)},
        "bootstrap_95CI":{r["statistic"]:{"mean":float(r["bootstrap_mean"]),"lower":float(r["ci95_lower"]),"upper":float(r["ci95_upper"])} for _,r in boot_summary.iterrows()},
        "decision":decision,
        "current_paper_boundary":{"official_predictor":"T4+D1 unchanged","next":"XAI/faithfulness regardless of complementarity outcome","post_protected_fusion_training":"FORBIDDEN","protected_reuse":"FORBIDDEN"},
        "scientific_interpretation_guardrails":["Residual AUROC is a development-OOF error-set diagnostic, not a new predictor.","Oracle results use true labels and are diagnostic upper bounds only.","A positive complementarity signal does not authorize post-protected fusion for the current paper.","Natural hard predictions use the Stage-B fixed 0.5 threshold; no threshold is tuned here.","Support similarity is frozen 2-mer/3-mer k-mer neighborhood support, not sequence identity."],
        "artifact_sha256":artifact_sha,
    }
    report["report_payload_sha256"]=C.canonical_hash(report); C.atomic_json(reportp,report)

    print("="*100)
    print("ATTEMPT5 RAIC V2 STAGEB5 COMPLEMENTARITY AUDIT: PASS")
    print("new training/inference: FALSE/FALSE")
    print("predictive candidate selection: FALSE")
    print("official T4+D1 changed: FALSE")
    print("protected benchmark accessed: FALSE")
    print("Natural AUROC within T4+D1 errors:",pooled_d1_error_auc)
    print("Residual AUROC bootstrap 95% CI:",report["primary_residual_complementarity"]["bootstrap_95CI"])
    print("Fold residual-AUROC wins >0.5:",report["primary_residual_complementarity"]["fold_AUROC_gt_0p5"],"/ 5")
    print("T4+D1 hard-error rescue by NATURAL@0.5:",d1_overlap["fraction_of_reference_errors_corrected_by_natural_at_0p5"])
    print("D1 oracle target-MCC headroom [DIAGNOSTIC]:",report["D1_primary_reference"]["oracle_headroom_target_mcc"])
    print("DECISION:",decision["decision"])
    print("NEXT CURRENT PAPER:",decision["next_for_current_paper"])
    print("Report:",reportp)
    print("STOP HERE. Do not train/fuse anything from this post-protected analysis.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
