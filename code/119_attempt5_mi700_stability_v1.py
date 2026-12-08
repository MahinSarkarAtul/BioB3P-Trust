#!/usr/bin/env python3
from __future__ import annotations
import argparse, itertools
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedKFold

import attempt5_explanation_stability_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_lock_artifacts(root, lock)
    pre = c.read_json(c.require(root / c.PREFLIGHT_AUDIT_REL))
    if pre.get("status") != "PASS" or pre.get("lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.StageError("Explanation preflight is not bound to current lock")
    bio, _, _, bundle, _, _ = c.load_parent(root)

    fold_rows = []
    selected_sets = []
    matrix = np.zeros((25, c.EXPECTED_FUSION_DIM), dtype=np.uint8)
    r = 0
    for seed in c.SEEDS:
        splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(c.EXPECTED_ROWS), bundle.y))
        for fold in c.FOLDS:
            tr, va = splits[fold - 1]
            jo, js, npz, sel, idx, yy, pp = c.load_fold_evidence(root, seed, fold)
            if not np.array_equal(idx, va):
                raise c.StageError(f"Outer split alignment drift seed={seed} fold={fold}")
            # Reconstruct only the frozen constant-zero + variance eligibility gate.
            # No mutual-information refit and no model fitting are performed here.
            A = np.asarray(bundle.X_fusion[tr], float).copy()
            A[np.isnan(A)] = 0.0
            if np.isinf(A).any():
                raise c.StageError("Inf encountered in development Fusion2121")
            var = VarianceThreshold(0.0).fit(A)
            kept = np.flatnonzero(var.get_support())
            kept_set = set(map(int, kept.tolist()))
            if any(int(i) not in kept_set for i in sel):
                raise c.StageError(f"Frozen selected feature outside variance-eligible set seed={seed} fold={fold}")

            selected_sets.append(set(map(int, sel.tolist())))
            matrix[r, sel] = 1
            counts = {name: 0 for name in c.GROUP_NAMES}
            eligible = {name: 0 for name in c.GROUP_NAMES}
            for i in sel:
                counts[c.group_for_index(int(i))] += 1
            for i in kept:
                eligible[c.group_for_index(int(i))] += 1
            row = {"seed": seed, "outer_fold": fold, "selected_k": len(sel), "variance_eligible": len(kept)}
            row.update({f"selected_{name}": counts[name] for name in c.GROUP_NAMES})
            row.update({f"eligible_{name}": eligible[name] for name in c.GROUP_NAMES})
            fold_rows.append(row)
            r += 1

    if not np.all(matrix.sum(axis=1) == c.SELECTED_K):
        raise c.StageError("MI700 selection matrix row cardinality drift")

    freq = matrix.sum(axis=0).astype(int)
    feat = pd.DataFrame({
        "fusion_index": np.arange(c.EXPECTED_FUSION_DIM, dtype=int),
        "feature_name": [str(x) for x in bundle.fusion_names],
        "group": [c.group_for_index(i) for i in range(c.EXPECTED_FUSION_DIM)],
        "selected_folds": freq,
        "selection_frequency": freq / 25.0,
    })
    feat["block"] = np.where(feat.fusion_index < 841, "RichRep841", "ESM2_1280")

    fold_df = pd.DataFrame(fold_rows)
    group_rows = []
    total_selected = 25 * c.SELECTED_K
    total_eligible = int(fold_df["variance_eligible"].sum())
    overall_eligible_selection_rate = float(total_selected / total_eligible)
    for name, lo, hi in c.GROUPS:
        vals = fold_df[f"selected_{name}"].to_numpy(int)
        elig = fold_df[f"eligible_{name}"].to_numpy(int)
        size = hi - lo
        observed_share = float(vals.sum() / total_selected)
        expected_share = float(size / c.EXPECTED_FUSION_DIM)
        within_eligible = float(vals.sum() / elig.sum()) if int(elig.sum()) else float("nan")
        group_rows.append({
            "group": name,
            "dimension": size,
            "mean_variance_eligible_per_fold": float(elig.mean()),
            "min_variance_eligible_per_fold": int(elig.min()),
            "max_variance_eligible_per_fold": int(elig.max()),
            "total_variance_eligible_occurrences": int(elig.sum()),
            "mean_selected_per_fold": float(vals.mean()),
            "sd_selected_per_fold": float(vals.std(ddof=1)),
            "min_selected_per_fold": int(vals.min()),
            "max_selected_per_fold": int(vals.max()),
            "total_selected_occurrences": int(vals.sum()),
            "selection_rate_within_variance_eligible": within_eligible,
            "overall_selection_rate_within_variance_eligible": overall_eligible_selection_rate,
            "eligible_adjusted_selection_enrichment": float(within_eligible / overall_eligible_selection_rate),
            "selection_rate_per_raw_dimension_fold": float(vals.sum() / (25 * size)),
            "share_of_all_selected_occurrences": observed_share,
            "share_of_fusion_dimensions": expected_share,
            "dimension_share_enrichment": float(observed_share / expected_share),
        })
    group_df = pd.DataFrame(group_rows)

    pairs = []
    for i, j in itertools.combinations(range(25), 2):
        a_set, b_set = selected_sets[i], selected_sets[j]
        inter = len(a_set & b_set)
        union = len(a_set | b_set)
        jacc = inter / union
        si, fi = int(fold_df.iloc[i].seed), int(fold_df.iloc[i].outer_fold)
        sj, fj = int(fold_df.iloc[j].seed), int(fold_df.iloc[j].outer_fold)
        pairs.append({
            "i": i, "j": j,
            "seed_i": si, "fold_i": fi,
            "seed_j": sj, "fold_j": fj,
            "same_seed": si == sj,
            "intersection": inter,
            "union": union,
            "jaccard": float(jacc),
        })
    pair_df = pd.DataFrame(pairs)

    rich = feat[feat.fusion_index < 841].copy()
    rich = rich.sort_values(["selected_folds", "fusion_index"], ascending=[False, True]).head(50)

    outdir = root / c.MI_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    c.atomic_npz(outdir / "MI700_SELECTION_MATRIX.npz",
                 selected_matrix=matrix,
                 selection_frequency=freq,
                 seeds=np.asarray([r["seed"] for r in fold_rows], int),
                 folds=np.asarray([r["outer_fold"] for r in fold_rows], int))
    c.atomic_csv(outdir / "TABLE_MI700_FOLD_GROUP_COUNTS.csv", fold_df)
    c.atomic_csv(outdir / "TABLE_MI700_FEATURE_FREQUENCY.csv", feat)
    c.atomic_csv(outdir / "TABLE_MI700_GROUP_STABILITY.csv", group_df)
    c.atomic_csv(outdir / "TABLE_MI700_PAIRWISE_JACCARD.csv", pair_df)
    c.atomic_csv(outdir / "TABLE_MI700_TOP50_STABLE_RICHREP.csv", rich)

    summary = {
        "pair_count": int(len(pair_df)),
        "jaccard_mean": float(pair_df.jaccard.mean()),
        "jaccard_sd": float(pair_df.jaccard.std(ddof=1)),
        "jaccard_median": float(pair_df.jaccard.median()),
        "jaccard_min": float(pair_df.jaccard.min()),
        "jaccard_max": float(pair_df.jaccard.max()),
        "same_seed_jaccard_mean": float(pair_df.loc[pair_df.same_seed, "jaccard"].mean()),
        "cross_seed_jaccard_mean": float(pair_df.loc[~pair_df.same_seed, "jaccard"].mean()),
        "features_selected_all_25_folds": int((freq == 25).sum()),
        "features_selected_at_least_20_folds": int((freq >= 20).sum()),
        "features_never_selected": int((freq == 0).sum()),
        "richrep_selected_occurrence_share": float(matrix[:, :841].sum() / total_selected),
        "esm2_selected_occurrence_share": float(matrix[:, 841:].sum() / total_selected),
    }
    audit = {
        "stage": c.STAGE,
        "version": c.VERSION,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "source": "frozen hash-bound BioFusion M0 outer selected-index lists; variance eligibility reconstructed from outer-training data; no MI selector refit",
        "outer_selected_sets": 25,
        "selected_k": c.SELECTED_K,
        "summary": {**summary, "mean_variance_eligible_features_per_fold": float(fold_df.variance_eligible.mean()), "overall_selection_rate_within_variance_eligible": overall_eligible_selection_rate},
        "artifact_sha256": {
            str(p.relative_to(root)): c.sha256_file(p)
            for p in sorted(outdir.glob("*")) if p.is_file()
        },
        "model_fitting_performed": False,
        "challenge_predictions_used": False,
        "protected_benchmark_accessed": False,
    }
    c.atomic_json(root / c.MI_AUDIT_REL, audit)

    print("ATTEMPT5 MI700 FEATURE-SELECTION STABILITY: PASS")
    print("Frozen selected sets       : 25 x 700")
    print(f"Pairwise Jaccard mean      : {summary['jaccard_mean']:.6f}")
    print(f"Pairwise Jaccard median    : {summary['jaccard_median']:.6f}")
    print(f"RichRep selection share    : {summary['richrep_selected_occurrence_share']:.4f}")
    print(f"ESM2 selection share       : {summary['esm2_selected_occurrence_share']:.4f}")
    print(f"Features selected 25/25    : {summary['features_selected_all_25_folds']}")
    print("Model fitting              : NONE")
    print("Challenge predictions used : NO")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
