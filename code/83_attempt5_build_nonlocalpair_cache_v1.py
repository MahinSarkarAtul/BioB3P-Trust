#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from attempt5_nonlocalpair_common_v1 import *


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    descriptor_self_test()
    if args.self_test:
        print("ATTEMPT5 NONLOCALPAIR CACHE SELF-TEST: PASS")
        print("CKSAAP k=1,2,3 definition : PASS")
        print("ASDC definition           : PASS")
        print("Scientific search         : NONE")
        print("Protected benchmark       : NOT ACCESSED")
        return 0

    root = args.root.expanduser().resolve()
    verify_parent_sources(root)
    base = bio.load_data(root, True)

    seqs = base.manifest.canonical_sequence.astype(str).tolist()
    if len(seqs) != EXPECTED_ROWS:
        raise GateError("Development manifest row count drift")

    ck_path = root / CKSAAP_REL
    ad_path = root / ASDC_REL
    ckn_path = root / CKSAAP_NAMES_REL
    adn_path = root / ASDC_NAMES_REL
    audit_path = root / CACHE_AUDIT_REL

    if audit_path.exists():
        # Fail closed: only accept an already-complete cache if it verifies exactly.
        load_cache(root, base)
        print("ATTEMPT5 NONLOCALPAIR CACHE: REUSE VERIFIED")
        print(f"CKSAAP : {ck_path}")
        print(f"ASDC   : {ad_path}")
        print("Protected benchmark: NOT ACCESSED")
        return 0

    ck = np.empty((EXPECTED_ROWS, CKSAAP_DIM), dtype=np.float64)
    ad = np.empty((EXPECTED_ROWS, ASDC_DIM), dtype=np.float64)

    for i, seq in enumerate(seqs):
        ck[i] = encode_cksaap(seq)
        ad[i] = encode_asdc(seq)
        if (i + 1) % 500 == 0 or i + 1 == EXPECTED_ROWS:
            print(f"[CACHE] {i+1:4d}/{EXPECTED_ROWS} sequences encoded", flush=True)

    if not np.isfinite(ck).all() or not np.isfinite(ad).all():
        raise GateError("Descriptor cache generation produced non-finite values")
    if not np.allclose(ck.reshape(EXPECTED_ROWS, 3, 400).sum(axis=2), 1.0, atol=1e-12):
        raise GateError("CKSAAP per-gap normalization failure")
    if not np.allclose(ad.sum(axis=1), 1.0, atol=1e-12):
        raise GateError("ASDC normalization failure")

    atomic_npy(ck_path, ck)
    atomic_npy(ad_path, ad)
    atomic_json(ckn_path, {
        "descriptor": "CKSAAP",
        "gaps": list(CKSAAP_GAPS),
        "dimension": CKSAAP_DIM,
        "feature_names": cksaap_feature_names(),
    })
    atomic_json(adn_path, {
        "descriptor": "ASDC",
        "dimension": ASDC_DIM,
        "feature_names": asdc_feature_names(),
    })

    artifact_sha = {
        str(CKSAAP_REL): sha256_file(ck_path),
        str(ASDC_REL): sha256_file(ad_path),
        str(CKSAAP_NAMES_REL): sha256_file(ckn_path),
        str(ASDC_NAMES_REL): sha256_file(adn_path),
    }
    audit = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": "B-PRIMARY development",
        "rows": EXPECTED_ROWS,
        "positive": EXPECTED_POS,
        "negative": EXPECTED_NEG,
        "dataset_signature_sha256": EXPECTED_DATASET_SIGNATURE,
        "descriptors": {
            "CKSAAP": {
                "gaps": list(CKSAAP_GAPS),
                "dimension": CKSAAP_DIM,
                "k0_excluded": True,
                "reason": "adjacent pair information already represented by DPC400 in RichRep841",
            },
            "ASDC": {
                "dimension": ASDC_DIM,
                "normalization": "all ordered-by-sequence i<j residue pairs divided by L*(L-1)/2",
            },
        },
        "label_used_for_feature_generation": False,
        "model_training_performed": False,
        "feature_selection_performed": False,
        "protected_benchmark_accessed": False,
        "artifact_sha256": artifact_sha,
    }
    atomic_json(audit_path, audit)

    # Reload from disk and verify every contract after atomic persistence.
    load_cache(root, base)

    print("\nATTEMPT5 NONLOCALPAIR CACHE: PASS")
    print(f"Rows        : {EXPECTED_ROWS}")
    print(f"CKSAAP shape: {ck.shape}")
    print(f"ASDC shape  : {ad.shape}")
    print("Label used for descriptors : NO")
    print("Scientific model search    : NONE")
    print("Protected benchmark        : NOT ACCESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
