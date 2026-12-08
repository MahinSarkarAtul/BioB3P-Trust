#!/usr/bin/env python3
from __future__ import annotations

import argparse, gc, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_external_validation_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_self_hash(lock, "lock_payload_sha256")
    dep = c.load_deployment_lock(root)

    fa = c.read_json(c.require(root / c.FEATURE_AUDIT_REL))
    if fa.get("status") != "PASS" or fa.get("external_lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.StageError("External feature audit not bound to current lock")

    final = root / c.PRED_REL
    if final.exists():
        aud = c.read_json(c.require(root / c.PRED_AUDIT_REL))
        if (
            aud.get("external_lock_payload_sha256") == lock["lock_payload_sha256"]
            and aud.get("deployment_lock_payload_sha256") == dep["lock_payload_sha256"]
            and aud.get("prediction_csv_sha256") == c.sha256_file(final)
        ):
            print("ATTEMPT5 EXTERNAL PREDICTION: REUSE VERIFIED")
            print(f"Rows: {len(pd.read_csv(final))}")
            print("No prediction rerun performed.")
            return
        raise c.StageError("Existing external predictions are not bound to current locks")

    bio, _, _, bundle = c.load_project(root)
    ck = bio.find_v26_checkpoint()
    m = pd.read_csv(root / c.ANALYSIS_REL)
    Xext = np.asarray(np.load(root / c.FUSION_REL, mmap_mode="r"), float)

    (root / c.PRED_DIR).mkdir(parents=True, exist_ok=True)
    probs = []

    for seed in c.d.SEEDS:
        sp = root / c.PRED_DIR / f"SEED_{seed:04d}_PREDICTIONS.npz"
        if sp.exists():
            with np.load(sp, allow_pickle=False) as z:
                if str(z["external_lock"].item()) != lock["lock_payload_sha256"]:
                    raise c.StageError(f"Seed {seed} external resume-lock mismatch")
                if str(z["deployment_lock"].item()) != dep["lock_payload_sha256"]:
                    raise c.StageError(f"Seed {seed} deployment resume-lock mismatch")
                pp = np.asarray(z["probability"], float)
            if len(pp) != len(m):
                raise c.StageError(f"Seed {seed} resume shape mismatch")
            print(f"REUSE seed={seed} predictions")
        else:
            prep = c.d.load_preprocessor(c.d.preprocessor_path(root, seed))
            Xtr = c.d.transform_preprocessor(np.asarray(bundle.X_fusion), prep)
            Xv = c.d.transform_preprocessor(Xext, prep)
            model_seed = c.d.stable_seed(seed, 0, 9901)
            mix_seed = c.d.stable_seed(seed, 0, 9902)
            bio.seed_all(model_seed)
            perm = np.random.default_rng(mix_seed).permutation(len(bundle.y))
            model, _ = bio.build_tabpfn(ck, model_seed)
            model.fit(Xtr[perm], bundle.y[perm])
            bio.verify_fitted_tabpfn(model)
            pp = bio.predict_pos(model, Xv)

            tmp = sp.with_name(sp.name + f".tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp,
                probability=pp,
                external_lock=np.asarray(lock["lock_payload_sha256"]),
                deployment_lock=np.asarray(dep["lock_payload_sha256"]),
                model_seed=np.asarray(model_seed),
                mix_seed=np.asarray(mix_seed),
                permutation_sha256=np.asarray(bio.index_hash(perm)),
            )
            os.replace(tmp, sp)
            del model, Xtr, Xv
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            print(f"PASS seed={seed} external probabilities={len(pp)}")
        probs.append(pp)

    P = np.column_stack(probs)
    mean = P.mean(axis=1)
    t = float(dep["deployment_decision_policy"]["threshold"])
    pred = (mean >= t).astype(np.int8)
    margin = np.abs(c.d.logit(mean) - float(c.d.logit([t])[0]))

    out = m.copy()
    for j, seed in enumerate(c.d.SEEDS):
        out[f"prob_seed_{seed}"] = P[:, j]
    out["ensemble_probability"] = mean
    out["ensemble_probability_hex"] = [float(x).hex() for x in mean]
    out["deployment_threshold"] = t
    out["deployment_threshold_hex"] = float(t).hex()
    out["predicted_positive"] = pred
    out["d1_logit_margin"] = margin
    out["d1_logit_margin_hex"] = [float(x).hex() for x in margin]
    c.atomic_csv(final, out)

    audit = {
        "stage": c.STAGE,
        "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "external_lock_payload_sha256": lock["lock_payload_sha256"],
        "deployment_lock_payload_sha256": dep["lock_payload_sha256"],
        "feature_matrix_sha256": fa["feature_matrix_sha256"],
        "rows": int(len(out)),
        "seed_models": 5,
        "probability_aggregation": "arithmetic mean",
        "threshold": t,
        "threshold_hex": float(t).hex(),
        "prediction_csv_sha256": c.sha256_file(final),
        "external_tuning_performed": False,
        "protected_benchmark_accessed": False,
    }
    c.atomic_json(root / c.PRED_AUDIT_REL, audit)

    print("\nATTEMPT5 EXTERNAL FROZEN PREDICTION: PASS")
    print(f"Rows                      : {len(out)}")
    print(f"Predicted positive        : {int(pred.sum())}")
    print("Deployment models         : 5 full-development current-env matched T4/M0 refits")
    print("External tuning           : NONE")
    print("Protected benchmark       : NOT ACCESSED")

if __name__ == "__main__":
    main()
