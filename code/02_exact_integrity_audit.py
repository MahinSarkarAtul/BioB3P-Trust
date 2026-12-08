#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

import pandas as pd
from Bio import SeqIO


PROJECT = Path.home() / "BioB3P_Trust"

DEEP = PROJECT / "external_repos" / "deepB3P" / "data"
B3 = PROJECT / "external_repos" / "B3BPFN" / "data"
B3S = B3 / "final_model_split"

OUT = PROJECT / "audits" / "phase0"
OUT.mkdir(parents=True, exist_ok=True)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def canon(seq):
    return "".join(str(seq).split()).upper()


def seq_hash(seq):
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def read_fasta(path):
    rows = []

    for index, record in enumerate(SeqIO.parse(str(path), "fasta")):
        sequence = canon(record.seq)

        rows.append(
            {
                "index": index,
                "id": record.id,
                "header": record.description,
                "sequence": sequence,
                "sha256": seq_hash(sequence),
                "length": len(sequence),
                "valid_standard_aa": set(sequence).issubset(VALID_AA),
            }
        )

    return rows


def counter(rows):
    return Counter(r["sequence"] for r in rows)


def seqset(rows):
    return set(r["sequence"] for r in rows)


def duplicate_sequences(rows):
    c = counter(rows)
    return {s: n for s, n in c.items() if n > 1}


def add_overlap(report_rows, name, rows_a, rows_b):
    overlap = sorted(seqset(rows_a) & seqset(rows_b))

    for seq in overlap:
        report_rows.append(
            {
                "comparison": name,
                "sequence": seq,
                "sha256": seq_hash(seq),
                "length": len(seq),
            }
        )

    return len(overlap)


def multiset_equal(rows_a, rows_b):
    return counter(rows_a) == counter(rows_b)


def multiset_subset(rows_small, rows_large):
    small = counter(rows_small)
    large = counter(rows_large)

    return all(large[s] >= n for s, n in small.items())


def concat_rows(*groups):
    result = []
    for group in groups:
        result.extend(group)
    return result


def inspect_pseudo_csv(path, deep_train_pos, deep_test_pos):
    """
    Inspect DeepB3P pseudo-positive CSV without assuming the
    peptide-sequence column name.

    Candidate columns must contain mostly canonical AA strings.
    """

    df = pd.read_csv(path)

    result = {
        "file": str(path.relative_to(PROJECT)),
        "rows": int(len(df)),
        "columns": list(map(str, df.columns)),
        "sequence_candidate_columns": [],
    }

    for col in df.columns:
        values = df[col].dropna().astype(str).map(canon)

        if len(values) == 0:
            continue

        plausible = values.map(
            lambda x:
                5 <= len(x) <= 50
                and set(x).issubset(VALID_AA)
        )

        ratio = float(plausible.mean())

        if ratio >= 0.95:
            seqs = values[plausible].tolist()
            seq_set = set(seqs)

            result["sequence_candidate_columns"].append(
                {
                    "column": str(col),
                    "plausible_fraction": ratio,
                    "rows_plausible": len(seqs),
                    "unique_sequences": len(seq_set),
                    "duplicates_extra":
                        len(seqs) - len(seq_set),
                    "overlap_real_train_pos":
                        len(seq_set & seqset(deep_train_pos)),
                    "overlap_test_pos":
                        len(seq_set & seqset(deep_test_pos)),
                }
            )

    return result


def main():

    print("=" * 100)
    print("BioB3P-Trust — Phase 0C Exact Integrity Audit")
    print("=" * 100)

    # ------------------------------------------------------------------
    # DeepB3P
    # ------------------------------------------------------------------

    deep = {
        "train_pos": read_fasta(DEEP / "train_pos_org.fasta"),
        "train_neg": read_fasta(DEEP / "neg_train.fasta"),
        "test_pos": read_fasta(DEEP / "pos_test.fasta"),
        "test_neg": read_fasta(DEEP / "neg_test.fasta"),
        "pos_all_file": read_fasta(DEEP / "pos.fasta"),
        "legacy_neg_file": read_fasta(DEEP / "train_neg_org.fasta"),
        "demo_test_file": read_fasta(DEEP / "test.fasta"),
    }

    # ------------------------------------------------------------------
    # B3BPFN
    # ------------------------------------------------------------------

    b3 = {
        "all_pos": read_fasta(B3 / "all_positive.fasta"),
        "all_neg": read_fasta(B3 / "all_negative.fasta"),

        "train_pos": read_fasta(B3S / "train_pos.fasta"),
        "train_neg": read_fasta(B3S / "train_neg_pool.fasta"),

        "test_pos": read_fasta(B3S / "test_pos.fasta"),
        "test_neg": read_fasta(B3S / "test_neg.fasta"),

        "fit_pos": read_fasta(B3S / "fit_train_pos.fasta"),
        "fit_neg": read_fasta(
            B3S / "fit_train_neg_undersampled.fasta"
        ),
        "fit_mixed": read_fasta(
            B3S / "fit_train_mixed_order.fasta"
        ),
    }

    overlap_rows = []

    # ================================================================
    # DeepB3P exact duplicate audit
    # ================================================================

    print()
    print("=== DEEPB3P: WITHIN-FILE DUPLICATES ===")

    deep_dups = {}

    for name, rows in deep.items():
        dups = duplicate_sequences(rows)
        deep_dups[name] = dups

        print(
            f"{name:20s} "
            f"rows={len(rows):5d} "
            f"unique={len(seqset(rows)):5d} "
            f"duplicate_groups={len(dups):3d} "
            f"duplicate_extra={sum(dups.values()) - len(dups):3d}"
        )

        for seq, multiplicity in dups.items():
            overlap_rows.append(
                {
                    "comparison": f"DEEP_WITHIN_DUPLICATE::{name}::x{multiplicity}",
                    "sequence": seq,
                    "sha256": seq_hash(seq),
                    "length": len(seq),
                }
            )

    print()
    print("=== DEEPB3P: SPLIT OVERLAPS ===")

    checks = {}

    checks["deep_trainpos_vs_testpos"] = add_overlap(
        overlap_rows,
        "DEEP train_pos <-> test_pos",
        deep["train_pos"],
        deep["test_pos"],
    )

    checks["deep_trainneg_vs_testneg"] = add_overlap(
        overlap_rows,
        "DEEP train_neg <-> test_neg",
        deep["train_neg"],
        deep["test_neg"],
    )

    checks["deep_trainpos_vs_trainneg"] = add_overlap(
        overlap_rows,
        "DEEP train_pos <-> train_neg LABEL_CONFLICT",
        deep["train_pos"],
        deep["train_neg"],
    )

    checks["deep_trainpos_vs_testneg"] = add_overlap(
        overlap_rows,
        "DEEP train_pos <-> test_neg LABEL_CONFLICT",
        deep["train_pos"],
        deep["test_neg"],
    )

    checks["deep_testpos_vs_trainneg"] = add_overlap(
        overlap_rows,
        "DEEP test_pos <-> train_neg LABEL_CONFLICT",
        deep["test_pos"],
        deep["train_neg"],
    )

    checks["deep_testpos_vs_testneg"] = add_overlap(
        overlap_rows,
        "DEEP test_pos <-> test_neg LABEL_CONFLICT",
        deep["test_pos"],
        deep["test_neg"],
    )

    for k, v in checks.items():
        print(f"{k:38s}: {v}")

    # Is pos.fasta exactly the row-level union?
    expected_pos_rows = concat_rows(
        deep["train_pos"],
        deep["test_pos"],
    )

    pos_union_exact = multiset_equal(
        deep["pos_all_file"],
        expected_pos_rows,
    )

    print()
    print(
        "pos.fasta multiset == "
        "train_pos_org + pos_test :",
        pos_union_exact
    )

    # ================================================================
    # DeepB3P pseudo-positive CSV
    # ================================================================

    pseudo_info = inspect_pseudo_csv(
        DEEP / "df_all_final_1000.csv",
        deep["train_pos"],
        deep["test_pos"],
    )

    print()
    print("=== DEEPB3P PSEUDO-POSITIVE CSV ===")
    print("Rows    :", pseudo_info["rows"])
    print("Columns :", pseudo_info["columns"])

    if pseudo_info["sequence_candidate_columns"]:
        for x in pseudo_info["sequence_candidate_columns"]:
            print("Candidate peptide column:", x)
    else:
        print(
            "No sequence column identified automatically. "
            "No assumptions made."
        )

    # ================================================================
    # B3BPFN integrity
    # ================================================================

    print()
    print("=== B3BPFN SPLIT INTEGRITY ===")

    b3_checks = {}

    b3_checks["all_positive_equals_train_plus_test"] = (
        multiset_equal(
            b3["all_pos"],
            concat_rows(b3["train_pos"], b3["test_pos"])
        )
    )

    b3_checks["all_negative_equals_train_plus_test"] = (
        multiset_equal(
            b3["all_neg"],
            concat_rows(b3["train_neg"], b3["test_neg"])
        )
    )

    b3_checks["fit_pos_equals_train_pos"] = multiset_equal(
        b3["fit_pos"],
        b3["train_pos"],
    )

    b3_checks["fit_neg_subset_train_neg"] = multiset_subset(
        b3["fit_neg"],
        b3["train_neg"],
    )

    b3_checks["fit_mixed_equals_fitpos_plus_fitneg"] = (
        multiset_equal(
            b3["fit_mixed"],
            concat_rows(b3["fit_pos"], b3["fit_neg"])
        )
    )

    for k, v in b3_checks.items():
        print(f"{k:44s}: {v}")

    b3_overlap_counts = {}

    b3_overlap_counts["trainpos_vs_testpos"] = add_overlap(
        overlap_rows,
        "B3BPFN train_pos <-> test_pos",
        b3["train_pos"],
        b3["test_pos"],
    )

    b3_overlap_counts["trainneg_vs_testneg"] = add_overlap(
        overlap_rows,
        "B3BPFN train_neg <-> test_neg",
        b3["train_neg"],
        b3["test_neg"],
    )

    b3_overlap_counts["trainpos_vs_trainneg"] = add_overlap(
        overlap_rows,
        "B3BPFN train_pos <-> train_neg LABEL_CONFLICT",
        b3["train_pos"],
        b3["train_neg"],
    )

    b3_overlap_counts["trainpos_vs_testneg"] = add_overlap(
        overlap_rows,
        "B3BPFN train_pos <-> test_neg LABEL_CONFLICT",
        b3["train_pos"],
        b3["test_neg"],
    )

    b3_overlap_counts["testpos_vs_trainneg"] = add_overlap(
        overlap_rows,
        "B3BPFN test_pos <-> train_neg LABEL_CONFLICT",
        b3["test_pos"],
        b3["train_neg"],
    )

    b3_overlap_counts["testpos_vs_testneg"] = add_overlap(
        overlap_rows,
        "B3BPFN test_pos <-> test_neg LABEL_CONFLICT",
        b3["test_pos"],
        b3["test_neg"],
    )

    for k, v in b3_overlap_counts.items():
        print(f"B3BPFN {k:35s}: {v}")

    # ================================================================
    # Cross-dataset overlap
    # ================================================================

    print()
    print("=== DEEPB3P <-> B3BPFN EXACT CROSS-DATASET OVERLAP ===")

    cross = {}

    pairs = [
        (
            "deep_train_pos__b3_train_pos",
            deep["train_pos"],
            b3["train_pos"],
        ),
        (
            "deep_train_pos__b3_test_pos",
            deep["train_pos"],
            b3["test_pos"],
        ),
        (
            "deep_test_pos__b3_train_pos",
            deep["test_pos"],
            b3["train_pos"],
        ),
        (
            "deep_test_pos__b3_test_pos",
            deep["test_pos"],
            b3["test_pos"],
        ),
        (
            "deep_train_neg__b3_train_neg",
            deep["train_neg"],
            b3["train_neg"],
        ),
        (
            "deep_train_neg__b3_test_neg",
            deep["train_neg"],
            b3["test_neg"],
        ),
        (
            "deep_test_neg__b3_train_neg",
            deep["test_neg"],
            b3["train_neg"],
        ),
        (
            "deep_test_neg__b3_test_neg",
            deep["test_neg"],
            b3["test_neg"],
        ),
    ]

    for name, left, right in pairs:
        n = add_overlap(
            overlap_rows,
            f"CROSS::{name}",
            left,
            right,
        )
        cross[name] = n
        print(f"{name:38s}: {n}")

    # Cross-dataset opposite-label conflicts
    cross_label_conflicts = {}

    conflict_pairs = [
        (
            "deep_pos__b3_neg",
            concat_rows(deep["train_pos"], deep["test_pos"]),
            concat_rows(b3["train_neg"], b3["test_neg"]),
        ),
        (
            "deep_neg__b3_pos",
            concat_rows(deep["train_neg"], deep["test_neg"]),
            concat_rows(b3["train_pos"], b3["test_pos"]),
        ),
    ]

    for name, left, right in conflict_pairs:
        n = add_overlap(
            overlap_rows,
            f"CROSS_LABEL_CONFLICT::{name}",
            left,
            right,
        )
        cross_label_conflicts[name] = n
        print(f"{name:38s}: {n}")

    # ================================================================
    # B3BPFN metadata files
    # ================================================================

    split_summary_path = B3S / "split_summary.json"
    split_manifest_path = B3S / "split_manifest.csv"

    split_summary = None

    if split_summary_path.exists():
        with split_summary_path.open() as f:
            split_summary = json.load(f)

        print()
        print("=== B3BPFN RELEASED SPLIT SUMMARY ===")
        print(json.dumps(split_summary, indent=2))

    manifest_info = None

    if split_manifest_path.exists():
        manifest_df = pd.read_csv(split_manifest_path)

        manifest_info = {
            "rows": int(len(manifest_df)),
            "columns": list(map(str, manifest_df.columns)),
        }

        print()
        print("=== B3BPFN SPLIT MANIFEST ===")
        print("Rows   :", manifest_info["rows"])
        print("Columns:", manifest_info["columns"])

    # ================================================================
    # Write outputs
    # ================================================================

    exact_csv = OUT / "exact_overlap_sequences.csv"

    with exact_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "comparison",
                "sequence",
                "sha256",
                "length",
            ],
        )

        writer.writeheader()
        writer.writerows(overlap_rows)

    summary = {
        "deepb3p": {
            "counts": {
                name: {
                    "rows": len(rows),
                    "unique": len(seqset(rows)),
                }
                for name, rows in deep.items()
            },
            "split_overlap_counts": checks,
            "pos_fasta_equals_trainpos_plus_testpos":
                pos_union_exact,
            "pseudo_positive_csv": pseudo_info,
        },

        "b3bpfn": {
            "counts": {
                name: {
                    "rows": len(rows),
                    "unique": len(seqset(rows)),
                }
                for name, rows in b3.items()
            },
            "split_integrity": b3_checks,
            "overlap_counts": b3_overlap_counts,
            "released_split_summary": split_summary,
            "released_manifest": manifest_info,
        },

        "cross_dataset": {
            "same_label_exact_overlap_counts": cross,
            "opposite_label_exact_conflicts":
                cross_label_conflicts,
        },
    }

    summary_path = OUT / "exact_integrity_audit.json"
    summary_path.write_text(
        json.dumps(summary, indent=2)
    )

    print()
    print("=" * 100)
    print("AUDIT COMPLETE")
    print("=" * 100)
    print("Written:", exact_csv)
    print("Written:", summary_path)
    print()
    print("NO DATA WERE MODIFIED.")
    print("NO SEQUENCES WERE REMOVED.")
    print("NO LABELS WERE CHANGED.")


if __name__ == "__main__":
    main()
