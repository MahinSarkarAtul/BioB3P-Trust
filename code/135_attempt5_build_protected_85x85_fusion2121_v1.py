#!/usr/bin/env python3
from __future__ import annotations

import argparse, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_final_protected_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    ap.add_argument("--esm-batch-size", type=int, default=8)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.load_final_lock(root)
    ia = c.read_json(c.require(root / c.PROTECTED_INTEGRITY_REL))
    if ia.get("status") != "PASS" or ia.get("final_lock_payload_sha256") != lock["lock_payload_sha256"]:
        raise c.FinalError("Protected integrity audit not bound to final lock")

    bio, _, _, bundle = c.d.load_parent(root)
    canary = c.d.feature_parity_canary(root, bundle)

    m = pd.read_csv(c.require(root / c.PROTECTED_MANIFEST_REL))
    ids = [f"PROT_{i:03d}" for i in m.protected_row_index.astype(int)]
    seqs = m.canonical_sequence.astype(str).tolist()

    rich, _ = c.d.richrep_extract(root, ids, seqs, bundle.fusion_names[:841])
    esm = c.d.esm650_sum_extract(seqs, a.esm_batch_size)
    X = np.hstack([rich.astype(np.float32), esm]).astype(np.float32)
    if X.shape != (170, c.d.EXPECTED_FUSION_DIM):
        raise c.FinalError(f"Protected Fusion2121 shape drift: {X.shape}")

    out = root / c.PROTECTED_FUSION_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp.{os.getpid()}.npy")
    np.save(tmp, X)
    if out.exists():
        if c.sha256_file(out) == c.sha256_file(tmp):
            tmp.unlink()
        else:
            tmp.unlink()
            raise c.FinalError("Refusing to overwrite non-identical protected feature matrix")
    else:
        os.replace(tmp, out)

    aud = {
        "stage": "attempt5_protected_85x85_once_v1",
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "final_lock_payload_sha256": lock["lock_payload_sha256"],
        "protected_manifest_sha256": ia["protected_manifest_sha256"],
        "shape": [170, 2121],
        "nan_values": int(np.isnan(X).sum()),
        "inf_values": int(np.isinf(X).sum()),
        "feature_matrix_sha256": c.sha256_file(out),
        "feature_parity_canary": canary,
        "model_prediction_performed": False,
        "model_or_threshold_change_allowed": False,
    }
    c.atomic_json(root / c.PROTECTED_FEATURE_AUDIT_REL, aud)

    print("ATTEMPT5 PROTECTED 85+85 FUSION2121: PASS")
    print(f"Shape                      : {X.shape}")
    print(f"RichRep canary max abs     : {canary['richrep_max_abs']:.3e}")
    print(f"ESM canary max abs         : {canary['esm_max_abs']:.3e}")
    print(f"ESM canary min cosine      : {canary['esm_min_cosine']:.9f}")
    print("Model prediction           : NOT YET PERFORMED")
    print("Model/threshold changes    : FORBIDDEN")

if __name__ == "__main__":
    main()
