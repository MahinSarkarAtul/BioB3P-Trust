#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

from Bio import SeqIO

PROJECT = Path.home() / "BioB3P_Trust"
DEEP = PROJECT / "external_repos" / "deepB3P" / "data"
B3 = PROJECT / "external_repos" / "B3BPFN" / "data"
B3S = B3 / "final_model_split"
OUT = PROJECT / "audits" / "phase0"
OUT.mkdir(parents=True, exist_ok=True)

def canon(seq):
    return "".join(str(seq).split()).upper()

def sha(seq):
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()

def read_fasta(path):
    rows = []
    for i, rec in enumerate(SeqIO.parse(str(path), "fasta")):
        s = canon(rec.seq)
        rows.append({
            "index": i,
            "id": rec.id,
            "header": rec.description,
            "sequence": s,
            "sha256": sha(s),
            "length": len(s),
        })
    return rows

def seqset(rows):
    return set(r["sequence"] for r in rows)

def counter(rows):
    return Counter(r["sequence"] for r in rows)

def rows_by_seq(rows):
    d = {}
    for r in rows:
        d.setdefault(r["sequence"], []).append(r)
    return d

def write_fasta_unique(path, seqs, prefix):
    with open(path, "w") as f:
        for i, s in enumerate(sorted(seqs), start=1):
            f.write(f">{prefix}_{i:04d}|sha256={sha(s)}|len={len(s)}\n{s}\n")

def pct(n, d):
    return (100.0 * n / d) if d else 0.0

def main():
    deep_train_pos = read_fasta(DEEP / "train_pos_org.fasta")
    deep_train_neg = read_fasta(DEEP / "neg_train.fasta")
    deep_test_pos = read_fasta(DEEP / "pos_test.fasta")
    deep_test_neg = read_fasta(DEEP / "neg_test.fasta")
    deep_pos_all = read_fasta(DEEP / "pos.fasta")

    b3_all_pos = read_fasta(B3 / "all_positive.fasta")
    b3_all_neg = read_fasta(B3 / "all_negative.fasta")
    b3_train_pos = read_fasta(B3S / "train_pos.fasta")
    b3_train_neg = read_fasta(B3S / "train_neg_pool.fasta")
    b3_test_pos = read_fasta(B3S / "test_pos.fasta")
    b3_test_neg = read_fasta(B3S / "test_neg.fasta")

    dtp, dtn = seqset(deep_train_pos), seqset(deep_train_neg)
    dep, den = seqset(deep_test_pos), seqset(deep_test_neg)
    bap, ban = seqset(b3_all_pos), seqset(b3_all_neg)
    btp, btn = seqset(b3_train_pos), seqset(b3_train_neg)
    bep, ben = seqset(b3_test_pos), seqset(b3_test_neg)

    deep_pos_union = dtp | dep
    deep_neg_union = dtn | den

    pos_equal = deep_pos_union == bap
    neg_equal = deep_neg_union == ban

    deep_pos_overlap = dtp & dep
    deep_neg_overlap = dtn & den
    deep_pos_unique_unseen = dep - dtp
    deep_neg_unique_unseen = den - dtn

    test_pos_dups = {s: n for s, n in counter(deep_test_pos).items() if n > 1}
    pos_all_dups = {s: n for s, n in counter(deep_pos_all).items() if n > 1}

    b3_internal_disjoint = (
        len(btp & bep) == 0
        and len(btn & ben) == 0
        and len(btp & btn) == 0
        and len(btp & ben) == 0
        and len(bep & btn) == 0
        and len(bep & ben) == 0
    )

    # Rows affected by exact train/test overlap
    dep_map = rows_by_seq(deep_test_pos)
    den_map = rows_by_seq(deep_test_neg)
    overlap_rows_pos = sum(len(dep_map[s]) for s in deep_pos_overlap)
    overlap_rows_neg = sum(len(den_map[s]) for s in deep_neg_overlap)

    # Diagnostic records
    problematic = []
    for s, n in test_pos_dups.items():
        problematic.append({
            "issue": "DEEP_TEST_POS_WITHIN_FILE_DUPLICATE",
            "sequence": s,
            "sha256": sha(s),
            "length": len(s),
            "multiplicity_in_test_pos": n,
            "present_in_deep_train_pos": s in dtp,
        })
    for s in sorted(deep_pos_overlap):
        problematic.append({
            "issue": "DEEP_POS_EXACT_TRAIN_TEST_OVERLAP",
            "sequence": s,
            "sha256": sha(s),
            "length": len(s),
            "multiplicity_in_test_pos": len(dep_map[s]),
            "present_in_deep_train_pos": True,
        })
    for s in sorted(deep_neg_overlap):
        problematic.append({
            "issue": "DEEP_NEG_EXACT_TRAIN_TEST_OVERLAP",
            "sequence": s,
            "sha256": sha(s),
            "length": len(s),
            "multiplicity_in_test_pos": "",
            "present_in_deep_train_pos": "",
        })

    prob_csv = OUT / "deepb3p_problematic_exact_sequences.csv"
    with open(prob_csv, "w", newline="") as f:
        fieldnames = [
            "issue", "sequence", "sha256", "length",
            "multiplicity_in_test_pos", "present_in_deep_train_pos"
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(problematic)

    # Audit-only exact-unseen unique subsets. These do not modify the released benchmark.
    write_fasta_unique(
        OUT / "deepb3p_test_pos_exact_unseen_unique.fasta",
        deep_pos_unique_unseen,
        "DEEP_POS_EXACT_UNSEEN"
    )
    write_fasta_unique(
        OUT / "deepb3p_test_neg_exact_unseen_unique.fasta",
        deep_neg_unique_unseen,
        "DEEP_NEG_EXACT_UNSEEN"
    )

    summary = {
        "deepb3p_release": {
            "train_positive_rows": len(deep_train_pos),
            "train_positive_unique": len(dtp),
            "train_negative_rows": len(deep_train_neg),
            "train_negative_unique": len(dtn),
            "test_positive_rows": len(deep_test_pos),
            "test_positive_unique": len(dep),
            "test_negative_rows": len(deep_test_neg),
            "test_negative_unique": len(den),
            "test_positive_within_file_duplicate_groups": len(test_pos_dups),
            "positive_exact_train_test_overlap_unique": len(deep_pos_overlap),
            "positive_test_rows_affected_by_train_overlap": overlap_rows_pos,
            "negative_exact_train_test_overlap_unique": len(deep_neg_overlap),
            "negative_test_rows_affected_by_train_overlap": overlap_rows_neg,
            "negative_test_overlap_percent_rows": pct(overlap_rows_neg, len(deep_test_neg)),
            "positive_exact_unseen_unique": len(deep_pos_unique_unseen),
            "negative_exact_unseen_unique": len(deep_neg_unique_unseen),
            "pos_fasta_rows": len(deep_pos_all),
            "pos_fasta_unique": len(seqset(deep_pos_all)),
            "pos_fasta_duplicate_groups": len(pos_all_dups),
        },
        "b3bpfn_release": {
            "all_positive_unique": len(bap),
            "all_negative_unique": len(ban),
            "train_positive_unique": len(btp),
            "train_negative_unique": len(btn),
            "test_positive_unique": len(bep),
            "test_negative_unique": len(ben),
            "fixed_split_exact_disjoint": b3_internal_disjoint,
        },
        "relationship": {
            "b3bpfn_all_positive_equals_unique_union_of_deepb3p_train_and_test_positive": pos_equal,
            "b3bpfn_all_negative_equals_unique_union_of_deepb3p_train_and_test_negative": neg_equal,
            "deepb3p_positive_unique_union_count": len(deep_pos_union),
            "deepb3p_negative_unique_union_count": len(deep_neg_union),
            "b3bpfn_positive_count": len(bap),
            "b3bpfn_negative_count": len(ban),
            "interpretation_if_both_equal": (
                "B3BPFN uses the same unique sequence universe as the released DeepB3P "
                "benchmark, after exact deduplication and a new fixed split. It is not an "
                "independent external dataset relative to DeepB3P."
            ) if pos_equal and neg_equal else (
                "The sequence universes are not exactly equal; inspect the set-difference outputs."
            )
        },
        "track_status_recommendation": {
            "track_A_release": (
                "Literature-comparable DeepB3P released benchmark. Preserve unchanged for "
                "historical reproduction, but do not describe the released split as exact-sequence-disjoint."
            ),
            "track_B_primary": (
                "B3BPFN fixed split. Internally exact-sequence-disjoint and recommended as the "
                "primary development/evaluation split if set-equivalence is confirmed. It is a "
                "cleaner re-split of the same sequence universe, not an external dataset."
            ),
            "track_C": "Robustness suite: similarity, matched random negatives, CPP, length/source analyses.",
            "track_D": "Strict external experimental data after overlap/provenance decontamination."
        }
    }

    # Set differences, should be empty if equivalence is true
    diffs = {
        "deep_pos_not_b3": sorted(deep_pos_union - bap),
        "b3_pos_not_deep": sorted(bap - deep_pos_union),
        "deep_neg_not_b3": sorted(deep_neg_union - ban),
        "b3_neg_not_deep": sorted(ban - deep_neg_union),
    }
    diff_json = OUT / "dataset_universe_set_differences.json"
    diff_json.write_text(json.dumps(diffs, indent=2))

    summary_json = OUT / "dataset_relationship_lock_audit.json"
    summary_json.write_text(json.dumps(summary, indent=2))

    md = OUT / "dataset_relationship_lock_audit.md"
    md.write_text(f"""# BioB3P-Trust Phase 0D — Dataset Relationship Lock Audit

## DeepB3P released split

- Train positives: {len(deep_train_pos)} rows / {len(dtp)} unique.
- Train negatives: {len(deep_train_neg)} rows / {len(dtn)} unique.
- Test positives: {len(deep_test_pos)} rows / {len(dep)} unique.
- Test negatives: {len(deep_test_neg)} rows / {len(den)} unique.
- Test-positive within-file duplicate groups: {len(test_pos_dups)}.
- Exact positive train↔test overlap: {len(deep_pos_overlap)} unique sequence(s).
- Exact negative train↔test overlap: {len(deep_neg_overlap)} unique sequence(s), affecting {overlap_rows_neg}/{len(deep_test_neg)} test-negative rows ({pct(overlap_rows_neg, len(deep_test_neg)):.2f}%).
- Exact-unseen unique test positives: {len(deep_pos_unique_unseen)}.
- Exact-unseen unique test negatives: {len(deep_neg_unique_unseen)}.

## B3BPFN fixed split

- Full positives: {len(bap)} unique.
- Full negatives: {len(ban)} unique.
- Fixed split exact-disjoint: {b3_internal_disjoint}.

## Dataset-universe relationship

- B3BPFN positives == unique union of DeepB3P released train+test positives: **{pos_equal}**
- B3BPFN negatives == unique union of DeepB3P released train+test negatives: **{neg_equal}**

{"**Verified interpretation:** B3BPFN is an exact-deduplicated re-split of the same unique sequence universe represented by the released DeepB3P train/test files. Therefore B3BPFN is not an independent external dataset relative to DeepB3P." if pos_equal and neg_equal else "**Interpretation pending:** the two sequence universes are not exactly equal; inspect set differences."}

## Track status

1. **Track A-LIT:** preserve the released DeepB3P files unchanged for literature reproduction. Do not call the released split exact-sequence-disjoint.
2. **Track B-PRIMARY:** use the released B3BPFN fixed split as the primary exact-disjoint development/evaluation split if universe equivalence is confirmed.
3. **Track C:** robustness suite (similarity, length, source, matched random negatives, evidence-aware CPP challenge).
4. **Track D:** strict external experimental evaluation after decontamination.

No raw dataset file was modified by this audit.
""")

    print("=" * 92)
    print("BioB3P-Trust — Phase 0D Dataset Relationship Lock Audit")
    print("=" * 92)
    print(f"DeepB3P positive exact train/test overlap : {len(deep_pos_overlap)}")
    print(f"DeepB3P negative exact train/test overlap : {len(deep_neg_overlap)} / {len(deep_test_neg)} test negatives ({pct(len(deep_neg_overlap), len(deep_test_neg)):.2f}%)")
    print(f"DeepB3P test positive unique/unseen       : {len(deep_pos_unique_unseen)}")
    print(f"DeepB3P test negative unique/unseen       : {len(deep_neg_unique_unseen)}")
    print()
    print(f"B3BPFN fixed split exact-disjoint         : {b3_internal_disjoint}")
    print(f"B3 positives == Deep unique union         : {pos_equal}")
    print(f"B3 negatives == Deep unique union         : {neg_equal}")
    print()
    print("WROTE:")
    print(summary_json)
    print(md)
    print(prob_csv)
    print(diff_json)
    print(OUT / "deepb3p_test_pos_exact_unseen_unique.fasta")
    print(OUT / "deepb3p_test_neg_exact_unseen_unique.fasta")
    print()
    print("NO RAW DATA WERE MODIFIED.")

if __name__ == "__main__":
    main()
