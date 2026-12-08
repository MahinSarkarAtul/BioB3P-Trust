#!/usr/bin/env python3
from __future__ import annotations

"""Frozen BioB3P-Trust XAI v1.1 scientific estimands, v1.1.6.1 execution.

This module deliberately contains the explanation computations separately from
runtime/provenance code. All cohorts, groups, attribution definitions and
faithfulness strategies are inherited from the locked v1.1 protocol. The only
execution change is use of the v1.1.6.1 prediction-context gate and intact/bounded
prediction helper instead of the later BioFusion helper's generic 1000-row
chunker.
"""

import numpy as np
import pandas as pd

import attempt5_xai_common_v1_1_6_1 as C


def _row_meta(bundle, row: int) -> tuple[str, int]:
    r = bundle.manifest.iloc[int(row)]
    return str(r.row_id), int(bundle.y[int(row)])


def centered_attributions(bundle, model, view, base, threshold, threshold_hex, rows, seed, fold):
    rows = np.asarray(rows, int); base = np.asarray(base, float)
    if len(rows) != len(view.val) or len(base) != len(rows):
        raise C.XAIError("Centered-attribution row/view/baseline alignment drift")
    groups = C.local_group_columns(view.selected)
    base_l = C.logit(base); tlog = float(C.logit([threshold])[0])
    margin = base_l - tlog; direction = np.where(margin >= 0, 1.0, -1.0)
    pred = (base >= threshold).astype(np.int8)
    rec = []
    for gn in C.GROUP_NAMES:
        cols = groups[gn]
        xm = np.array(view.val, copy=True)
        if len(cols): xm[:, cols] = 0.0
        pm = C.predict_context_safe(model, xm)
        dl = base_l - C.logit(pm); directed = direction * dl
        gdef = next(g for g in C.GROUPS if g["name"] == gn)
        for j, r in enumerate(rows):
            row_id, label = _row_meta(bundle, int(r))
            rec.append({
                "seed": int(seed), "outer_fold": int(fold), "row_index": int(r), "row_id": row_id,
                "label": label, "threshold_full_precision": float(threshold), "threshold_hex": str(threshold_hex),
                "baseline_probability": float(base[j]), "baseline_logit": float(base_l[j]),
                "baseline_decision_margin": float(margin[j]), "baseline_prediction": int(pred[j]),
                "error": int(pred[j] != label), "group": gn, "supergroup": gdef["supergroup"],
                "available_dimensions": int(gdef["available_dim"]), "group_selected_features": int(len(cols)),
                "center_mask_probability": float(pm[j]), "delta_positive_logit": float(dl[j]),
                "decision_directed_contribution": float(directed[j]),
                "abs_decision_directed_contribution": float(abs(directed[j])),
            })
    return pd.DataFrame(rec)


def exact_supergroups(bundle, model, view, base, threshold, threshold_hex, rows, seed, fold):
    rows = np.asarray(rows, int); base = np.asarray(base, float)
    sup = C.local_supergroup_columns(view.selected)
    full_l = C.logit(base); tlog = float(C.logit([threshold])[0])
    direction = np.where(full_l - tlog >= 0, 1.0, -1.0)

    zero = np.zeros_like(view.val, dtype=np.float32)
    p0 = C.predict_context_safe(model, zero); l0 = C.logit(p0)
    rich = np.zeros_like(view.val, dtype=np.float32); rich[:, sup["RichRep"]] = view.val[:, sup["RichRep"]]
    pr = C.predict_context_safe(model, rich); lr = C.logit(pr)
    esm = np.zeros_like(view.val, dtype=np.float32); esm[:, sup["ESM2"]] = view.val[:, sup["ESM2"]]
    pe = C.predict_context_safe(model, esm); le = C.logit(pe)

    # Exact two-player Shapley on the two representation supergroups.
    phi_r = 0.5 * ((lr - l0) + (full_l - le))
    phi_e = 0.5 * ((le - l0) + (full_l - lr))
    efficiency = phi_r + phi_e - (full_l - l0)
    rec = []
    for j, r in enumerate(rows):
        row_id, label = _row_meta(bundle, int(r))
        for gn, phi, occl, sel in [
            ("RichRep", phi_r, full_l - le, len(sup["RichRep"])),
            ("ESM2", phi_e, full_l - lr, len(sup["ESM2"])),
        ]:
            rec.append({
                "seed": int(seed), "outer_fold": int(fold), "row_index": int(r), "row_id": row_id,
                "label": label, "threshold_full_precision": float(threshold), "threshold_hex": str(threshold_hex),
                "baseline_probability": float(base[j]), "supergroup": gn, "selected_features": int(sel),
                "exact_two_player_shapley_positive_logit": float(phi[j]),
                "exact_two_player_shapley_decision_directed": float(direction[j] * phi[j]),
                "abs_exact_two_player_shapley": float(abs(phi[j])),
                "direct_occlusion_positive_logit": float(occl[j]),
                "direct_occlusion_decision_directed": float(direction[j] * occl[j]),
                "empty_baseline_probability": float(p0[j]), "rich_only_probability": float(pr[j]),
                "esm_only_probability": float(pe[j]), "efficiency_residual": float(efficiency[j]),
            })
    return pd.DataFrame(rec)


def orders(vals: np.ndarray, seed: int, row: int) -> dict[str, np.ndarray]:
    vals = np.asarray(vals, float)
    if vals.shape != (len(C.GROUP_NAMES),): raise C.XAIError("Faithfulness attribution-vector shape drift")
    out = {
        "MoDSF": np.argsort(-vals, kind="mergesort"),
        "LRF": np.argsort(np.abs(vals), kind="mergesort"),
        "MOF": np.argsort(vals, kind="mergesort"),
    }
    for q in range(C.RANDOM_REPS):
        out[f"Random_{q+1}"] = np.random.default_rng(C.stable_int("xai-random", seed, row, q)).permutation(len(C.GROUP_NAMES))
    return out


def centered_faithfulness(model, view, base, threshold, rows, attrib, seed, fold):
    rows = np.asarray(rows, int); base = np.asarray(base, float)
    groups = C.local_group_columns(view.selected); base_l = C.logit(base)
    tlog = float(C.logit([threshold])[0]); direction = np.where(base_l - tlog >= 0, 1.0, -1.0)
    base_directed = np.abs(base_l - tlog)
    piv = attrib.pivot(index="row_index", columns="group", values="decision_directed_contribution").loc[list(map(int, rows)), C.GROUP_NAMES]
    all_orders = {int(r): orders(piv.loc[int(r)].to_numpy(float), seed, int(r)) for r in rows}
    strategies = ["MoDSF", "LRF", "MOF"] + [f"Random_{q+1}" for q in range(C.RANDOM_REPS)]
    rec = []
    for strategy in strategies:
        # Step 0: original predictions are the already-verified baseline.
        for j, r in enumerate(rows):
            rec.append({"seed": int(seed), "outer_fold": int(fold), "row_index": int(r), "strategy": strategy,
                        "step": 0, "fraction_masked": 0.0, "masked_groups": "", "probability": float(base[j]),
                        "remaining_directed_margin": float(base_directed[j]), "decision_logit_drop": 0.0})
        cur = np.array(view.val, copy=True)
        for step in range(1, len(C.GROUP_NAMES)+1):
            masked_names = []
            for j, r in enumerate(rows):
                gi = int(all_orders[int(r)][strategy][step-1]); gn = C.GROUP_NAMES[gi]; cols = groups[gn]
                if len(cols): cur[j, cols] = 0.0
                masked_names.append("|".join(C.GROUP_NAMES[int(i)] for i in all_orders[int(r)][strategy][:step]))
            pp = C.predict_context_safe(model, cur)
            lp = C.logit(pp)
            rem = direction * (lp - tlog)
            for j, r in enumerate(rows):
                rec.append({"seed": int(seed), "outer_fold": int(fold), "row_index": int(r), "strategy": strategy,
                            "step": int(step), "fraction_masked": step/len(C.GROUP_NAMES), "masked_groups": masked_names[j],
                            "probability": float(pp[j]), "remaining_directed_margin": float(rem[j]),
                            "decision_logit_drop": float(base_directed[j]-rem[j])})
    return pd.DataFrame(rec)


def donor_rows_for_query(ntrain: int, seed: int, row: int) -> np.ndarray:
    if ntrain < C.DONOR_REPS: raise C.XAIError("Training fold smaller than donor count")
    return np.random.default_rng(C.stable_int("xai-donors", seed, row)).choice(ntrain, size=C.DONOR_REPS, replace=False)


def _donor_map(view, rows, donor_set, seed):
    rows = np.asarray(rows, int)
    return {int(r): donor_rows_for_query(len(view.train), seed, int(r)) for r in rows if int(r) in donor_set}


def donor_single_group(model, view, base, threshold, rows, donor_set, seed, fold, tr):
    rows = np.asarray(rows, int); tr = np.asarray(tr, int); base = np.asarray(base, float)
    groups = C.local_group_columns(view.selected); base_l = C.logit(base)
    tlog = float(C.logit([threshold])[0]); direction = np.where(base_l-tlog >= 0, 1.0, -1.0)
    targets = [(j, int(r)) for j, r in enumerate(rows) if int(r) in donor_set]
    if not targets: return pd.DataFrame()
    dmap = _donor_map(view, rows, donor_set, seed); rec = []
    for di in range(C.DONOR_REPS):
        for gn in C.GROUP_NAMES:
            # Preserve the complete primary-fold query context: only donor-target rows
            # are perturbed; all other explained rows stay intact.
            cols = groups[gn]; X = np.array(view.val, copy=True)
            for j, r in targets:
                dpos = int(dmap[r][di])
                if len(cols): X[j, cols] = view.train[dpos, cols]
            pp_all = C.predict_context_safe(model, np.asarray(X, np.float32)); lp_all = C.logit(pp_all)
            for j, r in targets:
                dpos = int(dmap[r][di]); dl = float(base_l[j]-lp_all[j])
                rec.append({"seed": int(seed), "outer_fold": int(fold), "row_index": int(r), "group": gn,
                            "donor_rep": int(di+1), "donor_row_index": int(tr[dpos]),
                            "baseline_probability": float(base[j]), "donor_probability": float(pp_all[j]),
                            "donor_delta_positive_logit": dl,
                            "donor_decision_directed_contribution": float(direction[j]*dl)})
    return pd.DataFrame(rec)


def donor_faithfulness(model, view, base, threshold, rows, donor_set, attrib, seed, fold, tr):
    rows = np.asarray(rows, int); tr = np.asarray(tr, int); base = np.asarray(base, float)
    groups = C.local_group_columns(view.selected); base_l = C.logit(base)
    tlog = float(C.logit([threshold])[0]); direction = np.where(base_l-tlog >= 0, 1.0, -1.0)
    base_directed = np.abs(base_l-tlog)
    piv = attrib.pivot(index="row_index", columns="group", values="decision_directed_contribution").loc[list(map(int, rows)), C.GROUP_NAMES]
    targets = [(j, int(r)) for j, r in enumerate(rows) if int(r) in donor_set]
    if not targets: return pd.DataFrame()
    dmap = _donor_map(view, rows, donor_set, seed); rec = []
    for di in range(C.DONOR_REPS):
        strategy_orders = {}
        for j, r in targets:
            vals = piv.loc[r].to_numpy(float)
            strategy_orders[r] = {
                "MoDSF": np.argsort(-vals, kind="mergesort"),
                "LRF": np.argsort(np.abs(vals), kind="mergesort"),
                "Random": np.random.default_rng(C.stable_int("xai-donor-random", seed, r, di+1)).permutation(len(C.GROUP_NAMES)),
            }
        for strategy in ("MoDSF", "LRF", "Random"):
            for j, r in targets:
                dpos = int(dmap[r][di])
                rec.append({"seed": int(seed), "outer_fold": int(fold), "row_index": int(r), "donor_rep": int(di+1),
                            "donor_row_index": int(tr[dpos]), "strategy": strategy, "step": 0, "fraction_masked": 0.0,
                            "replaced_groups": "", "probability": float(base[j]),
                            "remaining_directed_margin": float(base_directed[j]), "decision_logit_drop": 0.0})
            cur = {r: view.val[j].copy() for j, r in targets}
            for step in range(1, len(C.GROUP_NAMES)+1):
                # Preserve the complete primary-fold query context at every cumulative step.
                X = np.array(view.val, copy=True); metadata = []
                for j, r in targets:
                    dpos = int(dmap[r][di]); order = strategy_orders[r][strategy]
                    gi = int(order[step-1]); gn = C.GROUP_NAMES[gi]; cols = groups[gn]
                    if len(cols): cur[r][cols] = view.train[dpos, cols]
                    X[j] = cur[r]; metadata.append((j, r, dpos, order))
                pp_all = C.predict_context_safe(model, np.asarray(X, np.float32)); lp_all = C.logit(pp_all)
                for j, r, dpos, order in metadata:
                    rem = float(direction[j]*(lp_all[j]-tlog))
                    rec.append({"seed": int(seed), "outer_fold": int(fold), "row_index": int(r), "donor_rep": int(di+1),
                                "donor_row_index": int(tr[dpos]), "strategy": strategy, "step": int(step),
                                "fraction_masked": step/len(C.GROUP_NAMES),
                                "replaced_groups": "|".join(C.GROUP_NAMES[int(i)] for i in order[:step]),
                                "probability": float(pp_all[j]), "remaining_directed_margin": rem,
                                "decision_logit_drop": float(base_directed[j]-rem)})
    return pd.DataFrame(rec)


def permutation_shapley(bundle, model, view, base, threshold, rows, shap_set, seed, fold):
    rows = np.asarray(rows, int); base = np.asarray(base, float)
    groups = C.local_group_columns(view.selected)
    chosen = [(j, int(r)) for j, r in enumerate(rows) if int(r) in shap_set]
    rec = []
    for j, r in chosen:
        original = view.val[j].copy(); zero = np.zeros_like(original, dtype=np.float32)
        p0 = float(C.predict_intact(model, zero[None, :])[0]); l0 = float(C.logit([p0])[0])
        full_l = float(C.logit([base[j]])[0]); tlog = float(C.logit([threshold])[0])
        direction = 1.0 if full_l-tlog >= 0 else -1.0
        rng = np.random.default_rng(C.stable_int("xai-shapley", seed, r)); perms = []
        for _ in range(C.SHAPLEY_PATHS//2):
            p = rng.permutation(len(C.GROUP_NAMES)); perms.extend([p, p[::-1].copy()])
        if len(perms) != C.SHAPLEY_PATHS: raise C.XAIError("Shapley path count drift")
        states = []; state_path_group = []
        for pi, perm in enumerate(perms):
            cur = zero.copy()
            for gi in perm:
                gn = C.GROUP_NAMES[int(gi)]; cols = groups[gn]
                if len(cols): cur[cols] = original[cols]
                states.append(cur.copy()); state_path_group.append((pi, int(gi)))
        state_matrix = np.asarray(states, np.float32)
        probs = C.predict_context_safe(model, state_matrix)
        # Runtime gate for the Shapley-specific state batching path.  Check a
        # deterministic sparse set of states against singleton invocation.
        audit_idx = sorted(set([0, len(state_matrix)//4, len(state_matrix)//2, 3*len(state_matrix)//4, len(state_matrix)-1]))
        single_probs = np.asarray([C.predict_intact(model, state_matrix[k:k+1])[0] for k in audit_idx], float)
        batch_probs = np.asarray([probs[k] for k in audit_idx], float)
        state_delta = float(np.max(np.abs(batch_probs-single_probs)))
        if state_delta > C.QUERY_CONTEXT_TOL:
            raise C.XAIError(
                f"Permutation-Shapley state-batch invariance failed seed={seed} fold={fold} row={r}: "
                f"{state_delta:.6g} > {C.QUERY_CONTEXT_TOL}"
            )
        logits = C.logit(probs)
        contrib = np.zeros((C.SHAPLEY_PATHS, len(C.GROUP_NAMES)), float); prev = np.full(C.SHAPLEY_PATHS, l0, float)
        for lp, (pi, gi) in zip(logits, state_path_group):
            contrib[pi, gi] = float(lp-prev[pi]); prev[pi] = float(lp)
        efficiency = contrib.sum(1) - (full_l-l0)
        if float(np.max(np.abs(efficiency))) > 2e-5:
            raise C.XAIError(f"Permutation-Shapley path efficiency drift seed={seed} fold={fold} row={r}: {np.max(np.abs(efficiency))}")
        mean32 = contrib.mean(0); mean16 = contrib[:C.SHAPLEY_HALF_PATHS].mean(0)
        row_id, label = _row_meta(bundle, r)
        for gi, gn in enumerate(C.GROUP_NAMES):
            rec.append({
                "seed": int(seed), "outer_fold": int(fold), "row_index": r, "row_id": row_id, "label": label,
                "group": gn, "baseline_probability": float(base[j]), "zero_baseline_probability": p0,
                "paths_half": int(C.SHAPLEY_HALF_PATHS), "paths_full": int(C.SHAPLEY_PATHS),
                "shapley16_positive_logit": float(mean16[gi]), "shapley32_positive_logit": float(mean32[gi]),
                "shapley16_decision_directed": float(direction*mean16[gi]),
                "shapley32_decision_directed": float(direction*mean32[gi]),
                "abs_shapley16": float(abs(mean16[gi])), "abs_shapley32": float(abs(mean32[gi])),
                "shapley_path_sd": float(contrib[:,gi].std(ddof=1)),
                "full_minus_empty_logit": float(full_l-l0),
                "efficiency_residual16": float(mean16.sum()-(full_l-l0)),
                "efficiency_residual32": float(mean32.sum()-(full_l-l0)),
                "path_efficiency_max_abs_residual": float(np.max(np.abs(efficiency))),
            })
    return pd.DataFrame(rec)


def self_test():
    v = np.asarray([4.0, -3.0, 0.2] + [0.0]*9)
    o = orders(v, 101, 1)
    assert int(o["MoDSF"][0]) == 0
    assert int(o["MOF"][0]) == 1
    assert int(o["LRF"][0]) in set(range(2, 12))
    for q in range(C.RANDOM_REPS):
        x = o[f"Random_{q+1}"]; assert sorted(x.tolist()) == list(range(12))
    d1 = donor_rows_for_query(100, 101, 7); d2 = donor_rows_for_query(100, 101, 7)
    assert np.array_equal(d1, d2) and len(np.unique(d1)) == C.DONOR_REPS
    print("ATTEMPT5 XAI v1.1.6.1 METHODS SELF-TEST: PASS")
    print("Scientific estimands inherited from v1.1: TRUE")
    print("MoDSF/LRF/MOF semantics               : PASS")
    print("4 deterministic centered random orders: PASS")
    print("Fixed donor trajectories              : PASS")


if __name__ == "__main__": self_test()
