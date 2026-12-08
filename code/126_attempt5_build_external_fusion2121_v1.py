#!/usr/bin/env python3
from __future__ import annotations

import argparse, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import attempt5_external_validation_common_v1 as c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    ap.add_argument("--esm-batch-size", type=int, default=8)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.read_json(c.require(root / c.LOCK_REL))
    c.verify_self_hash(lock, "lock_payload_sha256")
    for rel, h in lock["artifact_sha256"].items():
        if c.sha256_file(c.require(root / rel, rel)) != h:
            raise c.StageError(f"External lock artifact drift: {rel}")

    bio, _, _, bundle = c.load_project(root)
    canary = c.d.feature_parity_canary(root, bundle)

    m = pd.read_csv(root / c.ANALYSIS_REL)
    ids = m.external_id.astype(str).tolist()
    seqs = m.canonical_sequence.astype(str).tolist()

    rich, _ = c.d.richrep_extract(root, ids, seqs, bundle.fusion_names[:841])
    esm = c.d.esm650_sum_extract(seqs, a.esm_batch_size)
    X = np.hstack([rich.astype(np.float32), esm]).astype(np.float32)
    if X.shape != (len(m), c.d.EXPECTED_FUSION_DIM):
        raise c.StageError(f"External Fusion2121 shape drift: {X.shape}")

    out = root / c.FUSION_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp.{os.getpid()}.npy")
    np.save(tmp, X)
    if out.exists():
        if c.sha256_file(out) == c.sha256_file(tmp):
            tmp.unlink()
        else:
            tmp.unlink()
            raise c.StageError("Refusing to overwrite non-identical external Fusion2121")
    else:
        os.replace(tmp, out)

    aud = {
        "stage": c.STAGE,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "external_lock_payload_sha256": lock["lock_payload_sha256"],
        "rows": int(len(m)),
        "shape": [int(x) for x in X.shape],
        "nan_values": int(np.isnan(X).sum()),
        "inf_values": int(np.isinf(X).sum()),
        "feature_matrix_sha256": c.sha256_file(out),
        "feature_parity_canary": canary,
        "esm_model": "facebook/esm2_t33_650M_UR50D",
        "esm_pooling": "masked SUM including all attention_mask==1 tokens (special tokens included)",
        "protected_benchmark_accessed": False,
    }
    c.atomic_json(root / c.FEATURE_AUDIT_REL, aud)

    print("ATTEMPT5 EXTERNAL FUSION2121: PASS")
    print(f"Rows / shape               : {len(m)} / {X.shape}")
    print(f"RichRep canary max abs     : {canary['richrep_max_abs']:.3e}")
    print(f"ESM canary max abs         : {canary['esm_max_abs']:.3e}")
    print(f"ESM canary min cosine      : {canary['esm_min_cosine']:.9f}")
    print("Model predictions          : NOT ACCESSED")
    print("Protected benchmark        : NOT ACCESSED")

if __name__ == "__main__":
    main()
