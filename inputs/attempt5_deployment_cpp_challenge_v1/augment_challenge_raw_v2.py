#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib
import pandas as pd

HERE = Path(__file__).resolve().parent
IN = HERE / "challenge_raw.csv"

ADDITIONS = [
    {
        "challenge_id": "HN_OBESTATIN_001",
        "sequence": "FNAPFDVGIKLSGAQYQQHGRAL",
        "source_name":
            "Pan et al. 2006 Peptides",
        "source_record_id":
            "Obestatin",
        "source_reference":
            "10.1016/j.peptides.2005.12.014",
        "evidence_category":
            "HARD_NEGATIVE_CONFIRMED",
        "evidence_basis":
            "Experimental in-vivo/in-vitro BBB analysis reported absence of "
            "BBB permeation; an apparent rapid influx signal was shown by HPLC "
            "to reflect rapid peptide degradation rather than intact peptide "
            "entry. Sequence-only representation does not encode the native "
            "C-terminal amidation.",
        "bbbp_evidence_status":
            "NEGATIVE_CONFIRMED",
        "cpp_evidence_status":
            "UNKNOWN",
        "exclude_reason":
            "",
    },

    {
        "challenge_id": "HN_MCH_001",
        "sequence": "DFDMLRCMLGRVFRPCWQY",
        "source_name":
            "Kastin et al. 2000 Journal of Neurochemistry",
        "source_record_id":
            "[Phe13,Tyr19]-MCH",
        "source_reference":
            "10.1046/j.1471-4159.2000.0740385.x",
        "evidence_category":
            "HARD_NEGATIVE_CONFIRMED",
        "evidence_basis":
            "Experimentally evaluated blood-borne [Phe13,Tyr19]-MCH did not "
            "significantly cross the BBB; the study attributed its negligible "
            "blood-to-brain entry primarily to serum-protein binding. The "
            "experimental peptide is cyclic through a disulfide bond, whereas "
            "the present predictor receives primary sequence only.",
        "bbbp_evidence_status":
            "NEGATIVE_CONFIRMED",
        "cpp_evidence_status":
            "UNKNOWN",
        "exclude_reason":
            "",
    },

    {
        "challenge_id": "HN_TLQP21_001",
        "sequence": "TLQPPASSRRRHFHHALPPAR",
        "source_name":
            "Guo et al. 2018 Neuropeptides",
        "source_record_id":
            "TLQP-21",
        "source_reference":
            "10.1016/j.npep.2018.06.003",
        "evidence_category":
            "HARD_NEGATIVE_CONFIRMED",
        "evidence_basis":
            "Following intravenous administration of radiolabeled TLQP-21 "
            "in rats, uptake by brain regions was negligible; the authors "
            "reported that this suggested the intravenously injected peptide "
            "does not cross the BBB.",
        "bbbp_evidence_status":
            "NEGATIVE_CONFIRMED",
        "cpp_evidence_status":
            "UNKNOWN",
        "exclude_reason":
            "",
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


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if not IN.is_file():
    raise FileNotFoundError(IN)

df = pd.read_csv(IN, dtype=str).fillna("")

if list(df.columns) != FIELDS:
    raise RuntimeError(
        f"Unexpected challenge_raw.csv columns:\n{list(df.columns)}"
    )

existing_ids = set(df["challenge_id"])
existing_sequences = set(df["sequence"].str.strip().str.upper())

for row in ADDITIONS:
    if row["challenge_id"] in existing_ids:
        raise RuntimeError(
            f"challenge_id already exists: {row['challenge_id']}"
        )

    seq = row["sequence"].strip().upper()

    if seq in existing_sequences:
        print(
            "NOTE: proposed sequence already exists in raw challenge corpus:",
            row["challenge_id"],
            seq,
        )

backup = HERE / "challenge_raw_pre_endpoint_expansion_v1.csv"

if not backup.exists():
    backup.write_bytes(IN.read_bytes())

rows = df.to_dict("records")
rows.extend(ADDITIONS)

with IN.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)

print()
print("BIOB3P ENDPOINT-QUALIFIED NEGATIVE EXPANSION v2: PASS")
print("Previous rows             :", len(df))
print("New endpoint probes       :", len(ADDITIONS))
print("New raw rows              :", len(rows))
print("Confirmed-negative raw    :", sum(
    r["evidence_category"] == "HARD_NEGATIVE_CONFIRMED"
    for r in rows
))
print("Backup                    :", backup)
print("challenge_raw.csv SHA256  :", sha256(IN))
print()
print("NO model probabilities were accessed or generated.")
