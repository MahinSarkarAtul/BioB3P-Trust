#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import pandas as pd
import attempt5_final_protected_common_v1 as c

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    lock = c.load_final_lock(root)

    # From this line onward the protected benchmark is deliberately OPENED.
    pos = c.parse_fasta(c.require(root / c.TEST_POS_REL, "protected positive FASTA"), 1, "test")
    neg = c.parse_fasta(c.require(root / c.TEST_NEG_REL, "protected negative FASTA"), 0, "test")
    trp = c.parse_fasta(c.require(root / c.TRAIN_POS_REL, "train positive FASTA"), 1, "train")
    trn = c.parse_fasta(c.require(root / c.TRAIN_NEG_REL, "train negative FASTA"), 0, "train")

    if len(pos) != c.EXPECTED_TEST_POS or len(neg) != c.EXPECTED_TEST_NEG:
        raise c.FinalError(f"Protected count drift: pos={len(pos)} neg={len(neg)}")
    if len(trp) != c.EXPECTED_TRAIN_POS or len(trn) != c.EXPECTED_TRAIN_NEG:
        raise c.FinalError(f"Train count drift: pos={len(trp)} neg={len(trn)}")

    test = pd.concat([pos, neg], ignore_index=True)
    train = pd.concat([trp, trn], ignore_index=True)

    if test.canonical_sequence.nunique() != len(test):
        raise c.FinalError("Protected sequences are not unique")
    if train.canonical_sequence.nunique() != len(train):
        raise c.FinalError("Development sequences are not unique")
    if not set(test.canonical_sequence).isdisjoint(set(train.canonical_sequence)):
        raise c.FinalError("Protected/development exact overlap detected")

    bad = test[
        ~test.canonical_sequence.map(lambda s: set(s).issubset(AA20) and 5 <= len(s) <= 50)
    ]
    if len(bad):
        raise c.FinalError(f"Invalid protected sequence representation rows={len(bad)}")

    sm = pd.read_csv(c.require(root / c.SPLIT_MANIFEST_REL, "released split manifest"))
    if "sequence" not in sm.columns or "split" not in sm.columns or "label" not in sm.columns:
        raise c.FinalError("Released split manifest missing sequence/split/label fields")
    sm["canonical_sequence"] = sm["sequence"].astype(str).map(lambda s: "".join(s.split()).upper())
    test_sm = sm[sm["split"].astype(str).str.lower().eq("test")].copy()
    if len(test_sm) != 170 or test_sm.canonical_sequence.nunique() != 170:
        raise c.FinalError("Released split manifest test membership drift")

    if set(test.canonical_sequence) != set(test_sm.canonical_sequence):
        raise c.FinalError("Protected FASTAs disagree with split_manifest test membership")

    # Label agreement by sequence.
    def norm_label(v):
        z = str(v).strip().lower()
        if z in {"1","1.0","positive","pos","bbbp+","bbb+","p"}:
            return 1
        if z in {"0","0.0","negative","neg","bbbp-","bbb-","np"}:
            return 0
        raise c.FinalError(f"Cannot parse split-manifest label: {v!r}")

    map_test = dict(zip(test.canonical_sequence, test.label.astype(int)))
    for _, r in test_sm.iterrows():
        lab = norm_label(r["label"])
        if map_test[r.canonical_sequence] != lab:
            raise c.FinalError(f"Protected label mismatch for {r.canonical_sequence}")

    out = test.copy()
    out.insert(0, "protected_row_index", range(len(out)))
    c.atomic_csv(root / c.PROTECTED_MANIFEST_REL, out)

    aud = {
        "stage": "attempt5_protected_85x85_once_v1",
        "status": "PASS",
        "opened_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "final_lock_payload_sha256": lock["lock_payload_sha256"],
        "positive_records": int((out.label == 1).sum()),
        "negative_records": int((out.label == 0).sum()),
        "total_records": int(len(out)),
        "unique_sequences": int(out.canonical_sequence.nunique()),
        "exact_development_overlap": 0,
        "split_manifest_membership_agreement": True,
        "split_manifest_label_agreement": True,
        "protected_manifest_sha256": c.sha256_file(root / c.PROTECTED_MANIFEST_REL),
        "protected_benchmark_opened": True,
        "model_prediction_performed": False,
        "threshold_or_model_change_allowed": False,
    }
    c.atomic_json(root / c.PROTECTED_INTEGRITY_REL, aud)

    print("ATTEMPT5 PROTECTED 85+85 INTEGRITY OPEN: PASS")
    print("IMPORTANT: PROTECTED BENCHMARK IS NOW OPEN")
    print(f"Positive / negative         : {aud['positive_records']} / {aud['negative_records']}")
    print(f"Unique sequences            : {aud['unique_sequences']}")
    print("Exact development overlap   : 0")
    print("Split-manifest agreement    : PASS")
    print("Model prediction            : NOT YET PERFORMED")
    print("Model/threshold changes     : FORBIDDEN")

if __name__ == "__main__":
    main()
