#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_final_protected_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.load_final_lock(root)
    dep, bio, bundle, env, ck, prep_aud_path, prep_paths = c.deployment_contract(root)

    fa = c.read_json(c.require(root / c.PROTECTED_FEATURE_AUDIT_REL))
    if fa.get("status") != "PASS" or fa.get("final_lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.FinalError("Protected feature audit not bound to final lock")
    if c.sha256_file(c.require(root / c.PROTECTED_FUSION_REL)) != fa["feature_matrix_sha256"]:
        raise c.FinalError("Protected feature matrix hash drift")

    final = root / c.PROTECTED_PRED_REL
    if final.exists():
        aud = c.read_json(c.require(root / c.PROTECTED_PRED_AUDIT_REL))
        if (
            aud.get("status") == "PASS"
            and aud.get("final_lock_payload_sha256") == lock["lock_payload_sha256"]
            and aud.get("prediction_csv_sha256") == c.sha256_file(final)
        ):
            print("ATTEMPT5 PROTECTED 85+85 PREDICTION: EXISTING ONE-TIME RESULT VERIFIED")
            print("No prediction rerun performed.")
            return
        raise c.FinalError("Existing protected prediction artifact is not bound to final lock")

    m = pd.read_csv(c.require(root / c.PROTECTED_MANIFEST_REL))
    Xp = np.asarray(np.load(root / c.PROTECTED_FUSION_REL, mmap_mode="r"), float)
    if Xp.shape != (170, 2121):
        raise c.FinalError("Protected feature shape drift")

    probs = []
    seed_artifacts = {}
    for seed in c.SEEDS:
        prep_path = c.d.preprocessor_path(root, seed)
        prep = c.d.load_preprocessor(prep_path)
        Xtr = c.d.transform_preprocessor(np.asarray(bundle.X_fusion), prep)
        Xt = c.d.transform_preprocessor(Xp, prep)

        model_seed = c.d.stable_seed(seed, 0, 9901)
        mix_seed = c.d.stable_seed(seed, 0, 9902)
        bio.seed_all(model_seed)
        perm = np.random.default_rng(mix_seed).permutation(len(bundle.y))

        model, _ = bio.build_tabpfn(ck, model_seed)
        model.fit(Xtr[perm], bundle.y[perm])
        bio.verify_fitted_tabpfn(model)
        pp = bio.predict_pos(model, Xt)
        probs.append(pp)
        seed_artifacts[str(seed)] = {
            "preprocessor_sha256": c.sha256_file(prep_path),
            "model_seed": int(model_seed),
            "mix_seed": int(mix_seed),
            "train_permutation_sha256": bio.index_hash(perm),
        }
        print(f"PASS seed={seed} protected probabilities={len(pp)}")

        del model, Xtr, Xt
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    P = np.column_stack(probs)
    mean = P.mean(axis=1)
    t = c.EXPECTED_THRESHOLD
    pred = (mean >= t).astype(np.int8)
    margin = np.abs(c.d.logit(mean) - float(c.d.logit([t])[0]))

    out = m.copy()
    for j, seed in enumerate(c.SEEDS):
        out[f"prob_seed_{seed}"] = P[:, j]
    out["ensemble_probability"] = mean
    out["ensemble_probability_hex"] = [float(x).hex() for x in mean]
    out["deployment_threshold"] = t
    out["deployment_threshold_hex"] = float(t).hex()
    out["predicted_positive"] = pred
    out["d1_logit_margin"] = margin
    out["d1_logit_margin_hex"] = [float(x).hex() for x in margin]

    c.atomic_csv(final, out)

    aud = {
        "stage": "attempt5_protected_85x85_once_v1",
        "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "final_lock_payload_sha256": lock["lock_payload_sha256"],
        "deployment_lock_payload_sha256": dep["lock_payload_sha256"],
        "feature_matrix_sha256": fa["feature_matrix_sha256"],
        "rows": 170,
        "seed_models": 5,
        "seeds": c.SEEDS,
        "probability_aggregation": "arithmetic mean",
        "threshold": t,
        "threshold_hex": float(t).hex(),
        "seed_artifacts": seed_artifacts,
        "prediction_csv_sha256": c.sha256_file(final),
        "protected_prediction_event": "ONE_TIME_FROZEN_EVENT",
        "protected_tuning_performed": False,
        "post_result_model_change_allowed": False,
    }
    c.atomic_json(root / c.PROTECTED_PRED_AUDIT_REL, aud)

    print()
    print("ATTEMPT5 PROTECTED 85+85 FROZEN PREDICTION: PASS")
    print(f"Rows                       : {len(out)}")
    print(f"Predicted positive         : {int(pred.sum())}")
    print("Seed models                : 5")
    print(f"Frozen threshold           : {t:.17g}")
    print("Protected tuning           : NONE")
    print("Post-result model change   : FORBIDDEN")

if __name__ == "__main__":
    main()
