#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib

HERE = Path(__file__).resolve().parent
FASTA = HERE / "cppsite2_natural_pep.fa"
OUT = HERE / "challenge_raw.csv"

CPP_SOURCE_NAME = "CPPsite 2.0"
CPP_SOURCE_REFERENCE = "10.1093/nar/gkv1266"

# Explicit experimental BBB-negative controls.
# These override CPPsite classification if the same exact sequence occurs there.
HARD_NEGATIVES = [
    {
        "challenge_id": "HN_CAVACO_001",
        "sequence": "KKKKQPPKPKKPKTQEKKKKQPPKPKR",
        "source_name": "Cavaco et al. 2024 Fluids and Barriers of the CNS",
        "source_record_id": "non-BBBpS_1",
        "source_reference": "10.1186/s12987-024-00545-5",
        "evidence_category": "HARD_NEGATIVE_CONFIRMED",
        "evidence_basis":
            "Experimentally tested non-BBBpS negative control; reported poor "
            "translocation across the HBEC-5i BBB model (20.0 +/- 3.5%).",
        "bbbp_evidence_status": "NEGATIVE_CONFIRMED",
        "cpp_evidence_status": "CPP_REPORTED",
        "exclude_reason": "",
    },
    {
        "challenge_id": "HN_CAVACO_002",
        "sequence": "KWCFRVCYRGICYRRCR",
        "source_name": "Cavaco et al. 2024 Fluids and Barriers of the CNS",
        "source_record_id": "non-BBBpS_2",
        "source_reference": "10.1186/s12987-024-00545-5",
        "evidence_category": "HARD_NEGATIVE_CONFIRMED",
        "evidence_basis":
            "Experimentally tested non-BBBpS negative control; reported poor "
            "translocation across the HBEC-5i BBB model (2.6 +/- 1.2%).",
        "bbbp_evidence_status": "NEGATIVE_CONFIRMED",
        "cpp_evidence_status": "CPP_REPORTED",
        "exclude_reason": "",
    },
    {
        "challenge_id": "HN_CAVACO_003",
        "sequence": "YDEEGGGE",
        "source_name": "Cavaco et al. 2024 Fluids and Barriers of the CNS",
        "source_record_id": "non-BBBpS_3",
        "source_reference": "10.1186/s12987-024-00545-5",
        "evidence_category": "HARD_NEGATIVE_CONFIRMED",
        "evidence_basis":
            "Experimentally tested non-BBBpS negative control; reported poor "
            "translocation across the HBEC-5i BBB model (11.1 +/- 2.6%).",
        "bbbp_evidence_status": "NEGATIVE_CONFIRMED",
        "cpp_evidence_status": "CPP_REPORTED",
        "exclude_reason": "",
    },
    {
        "challenge_id": "HN_ANGIOPEP7_001",
        "sequence": "TFFYGGSRGRRNNFRTEEY",
        "source_name": "Bertrand et al. 2010 Journal of Cellular and Molecular Medicine",
        "source_record_id": "Angiopep-7",
        "source_reference": "10.1111/j.1582-4934.2009.00930.x",
        "evidence_category": "HARD_NEGATIVE_CONFIRMED",
        "evidence_basis":
            "Angiopep-7 did not exhibit in-vitro BBB transcytosis and was used "
            "as the negative-control Angiopep sequence.",
        "bbbp_evidence_status": "NEGATIVE_CONFIRMED",
        "cpp_evidence_status": "UNKNOWN",
        "exclude_reason": "",
    },
]

FIELDS = [
    "challenge_id",
    "sequence",
    "source_name",
    "source_record_id",
    "source_reference",
    "evidence_category",
    "evidence_basis",
    "bbbp_evidence_status",
    "cpp_evidence_status",
    "exclude_reason",
]


def canonical(seq):
    return "".join(str(seq).split()).upper()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_fasta(path):
    records = []
    header = None
    seq = []

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    records.append((header, canonical("".join(seq))))
                header = line[1:].strip()
                seq = []
            else:
                if header is None:
                    raise RuntimeError("FASTA sequence found before first header")
                seq.append(line)

    if header is not None:
        records.append((header, canonical("".join(seq))))

    return records


if not FASTA.is_file():
    raise FileNotFoundError(FASTA)

fasta_records = read_fasta(FASTA)

if len(fasta_records) != 1564:
    raise RuntimeError(
        f"Expected 1564 CPPsite natural-residue FASTA records, found {len(fasta_records)}"
    )

hard_negative_sequences = {
    canonical(row["sequence"]) for row in HARD_NEGATIVES
}

rows = []

# Put the strongest endpoint-qualified evidence first.
for row in HARD_NEGATIVES:
    row = dict(row)
    row["sequence"] = canonical(row["sequence"])
    rows.append(row)

skipped_cpp_due_to_hard_negative_override = 0

for i, (header, seq) in enumerate(fasta_records, start=1):

    # If CPPsite contains one of our endpoint-qualified BBB-negative controls,
    # do not create a conflicting CPP_CHALLENGE_ONLY duplicate.
    if seq in hard_negative_sequences:
        skipped_cpp_due_to_hard_negative_override += 1
        continue

    rows.append(
        {
            "challenge_id": f"CPPSITE2_{i:04d}",
            "sequence": seq,
            "source_name": CPP_SOURCE_NAME,
            "source_record_id": header,
            "source_reference": CPP_SOURCE_REFERENCE,
            "evidence_category": "CPP_CHALLENGE_ONLY",
            "evidence_basis":
                "CPPsite 2.0 natural-residue FASTA entry from a manually curated "
                "database of experimentally validated cell-penetrating peptides; "
                "BBB-negative status is not assumed.",
            "bbbp_evidence_status": "UNKNOWN",
            "cpp_evidence_status": "CPP_CONFIRMED",
            "exclude_reason": "",
        }
    )

if OUT.exists():
    backup = OUT.with_suffix(".csv.prebuild_backup")
    if OUT.read_text(encoding="utf-8").strip():
        backup.write_bytes(OUT.read_bytes())
        print(f"Existing CSV backup: {backup}")

with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)

print()
print("BIOB3P CHALLENGE RAW CORPUS BUILD: PASS")
print(f"CPPsite FASTA SHA256             : {sha256(FASTA)}")
print(f"CPPsite FASTA records            : {len(fasta_records)}")
print(f"Hard-negative controls added     : {len(HARD_NEGATIVES)}")
print(
    "CPPsite rows overridden by "
    f"hard-negative evidence       : {skipped_cpp_due_to_hard_negative_override}"
)
print(f"Raw challenge rows written       : {len(rows)}")
print(f"challenge_raw.csv SHA256         : {sha256(OUT)}")
print(f"Output                            : {OUT}")
print()
print("IMPORTANT: model predictions have NOT been generated.")
