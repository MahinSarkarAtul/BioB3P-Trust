#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import hashlib
import json
import csv

from Bio import SeqIO


PROJECT = Path.home() / "BioB3P_Trust"

DEEPB3P = PROJECT / "external_repos" / "deepB3P" / "data"
B3BPFN = PROJECT / "external_repos" / "B3BPFN" / "data"

OUTDIR = PROJECT / "audits" / "phase0"
OUTDIR.mkdir(parents=True, exist_ok=True)


VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def canonicalize(seq: str) -> str:
    # Representation normalization ONLY.
    # We do not mutate biological content.
    return "".join(seq.split()).upper()


def sha256_sequence(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def read_fasta(path: Path):
    records = []

    for rec in SeqIO.parse(str(path), "fasta"):
        original = str(rec.seq)
        seq = canonicalize(original)

        records.append(
            {
                "header": rec.description,
                "sequence_original": original,
                "sequence": seq,
                "sha256": sha256_sequence(seq),
                "length": len(seq),
                "valid_standard_aa": set(seq).issubset(VALID_AA),
            }
        )

    return records


def summarize_fasta(path: Path):
    records = read_fasta(path)
    sequences = [r["sequence"] for r in records]

    counter = Counter(sequences)
    duplicate_groups = {
        seq: count
        for seq, count in counter.items()
        if count > 1
    }

    lengths = [len(s) for s in sequences]

    invalid_records = [
        r for r in records if not r["valid_standard_aa"]
    ]

    return {
        "file": str(path.relative_to(PROJECT)),
        "records": len(records),
        "unique_exact_sequences": len(counter),
        "duplicate_sequence_groups": len(duplicate_groups),
        "duplicate_extra_rows": (
            sum(duplicate_groups.values()) - len(duplicate_groups)
        ),
        "min_length": min(lengths) if lengths else None,
        "max_length": max(lengths) if lengths else None,
        "mean_length": (
            sum(lengths) / len(lengths)
            if lengths else None
        ),
        "invalid_standard_aa_records": len(invalid_records),
    }, records


def main():

    fasta_files = sorted(
        list(DEEPB3P.rglob("*.fasta"))
        + list(B3BPFN.rglob("*.fasta"))
    )

    summaries = []
    all_rows = []

    print("=" * 90)
    print("BioB3P-Trust — Phase 0 Dataset Census")
    print("=" * 90)

    for path in fasta_files:
        summary, records = summarize_fasta(path)
        summaries.append(summary)

        print(
            f"{summary['file']:<75} "
            f"N={summary['records']:<6} "
            f"unique={summary['unique_exact_sequences']:<6} "
            f"dup_extra={summary['duplicate_extra_rows']:<5} "
            f"L={summary['min_length']}-{summary['max_length']}"
        )

        for idx, rec in enumerate(records):
            all_rows.append(
                {
                    "source_file": summary["file"],
                    "record_index": idx,
                    **rec,
                }
            )

    # CSV census
    csv_path = OUTDIR / "dataset_census.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "records",
                "unique_exact_sequences",
                "duplicate_sequence_groups",
                "duplicate_extra_rows",
                "min_length",
                "max_length",
                "mean_length",
                "invalid_standard_aa_records",
            ],
        )
        writer.writeheader()
        writer.writerows(summaries)

    # Full sequence manifest
    manifest_path = OUTDIR / "sequence_manifest.csv"

    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_file",
                "record_index",
                "header",
                "sequence_original",
                "sequence",
                "sha256",
                "length",
                "valid_standard_aa",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    # JSON
    json_path = OUTDIR / "dataset_census.json"
    json_path.write_text(
        json.dumps(summaries, indent=2)
    )

    print()
    print("=" * 90)
    print("FILES WRITTEN")
    print("=" * 90)
    print(csv_path)
    print(manifest_path)
    print(json_path)

    print()
    print("IMPORTANT:")
    print("No sequences were deleted, filtered, relabeled, or resplit.")
    print("This is an audit-only census.")


if __name__ == "__main__":
    main()
