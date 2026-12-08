#!/usr/bin/env python3
"""
BioB3P-Trust — Phase 0E v2
Validated global-alignment similarity annotation.

Why v2 exists:
The first Phase 0E implementation used parasail's stats-returning `length`
field to compute identity. Its output contained "1.00" nearest identities
inside B3BPFN even though the prior exact-string audit had already proven
that B3BPFN train/test sets were exactly disjoint. That contradiction makes
the v1 similarity output unsuitable for scientific interpretation.

v2 computes identity directly from the full Needleman-Wunsch traceback
strings, including gaps, and contains fail-fast consistency checks against
the exact-string audit.

NO RAW DATA ARE MODIFIED.
NO SEQUENCES ARE REMOVED, MOVED, OR RELABELED.
"""

from pathlib import Path
import csv
import json
import math
import sys
import time
from collections import defaultdict

from Bio import SeqIO

try:
    import parasail
except ImportError:
    print(
        "ERROR: parasail is not installed.\n"
        "Expected dependency: parasail==1.3.4",
        file=sys.stderr,
    )
    raise

PROJECT = Path.home() / "BioB3P_Trust"
DEEP = PROJECT / "external_repos" / "deepB3P" / "data"
B3S = PROJECT / "external_repos" / "B3BPFN" / "data" / "final_model_split"
OUT = PROJECT / "audits" / "phase0" / "similarity_v2"
OUT.mkdir(parents=True, exist_ok=True)

GAP_OPEN = 10
GAP_EXTEND = 1
MATRIX = parasail.blosum62

# Prefer scan implementation for global alignment; fall back to striped.
TRACE_FN = getattr(parasail, "nw_trace_scan_16", None)
TRACE_FN_NAME = "nw_trace_scan_16"
if TRACE_FN is None:
    TRACE_FN = getattr(parasail, "nw_trace_striped_16", None)
    TRACE_FN_NAME = "nw_trace_striped_16"
if TRACE_FN is None:
    raise RuntimeError(
        "Neither parasail.nw_trace_scan_16 nor "
        "parasail.nw_trace_striped_16 is available."
    )


def canon(seq):
    return "".join(str(seq).split()).upper()


def read_fasta(path, label):
    rows = []
    for idx, rec in enumerate(SeqIO.parse(str(path), "fasta")):
        s = canon(rec.seq)
        rows.append(
            {
                "index": idx,
                "id": rec.id,
                "header": rec.description,
                "sequence": s,
                "length": len(s),
                "label": int(label),
                "source_file": str(path.relative_to(PROJECT)),
            }
        )
    return rows


def to_text(x):
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return str(x)


def global_trace_stats(a, b):
    """
    Needleman-Wunsch global alignment under BLOSUM62 with affine gaps.

    Identity is recomputed from the actual traceback strings:
        exact non-gap matches / full traceback alignment length

    This intentionally does NOT use Result.length for identity.
    """
    r = TRACE_FN(a, b, GAP_OPEN, GAP_EXTEND, MATRIX)

    # Length <= 50 makes 16-bit saturation practically implausible, but
    # fail explicitly if the binding reports saturation.
    saturated = bool(getattr(r, "saturated", False))
    if saturated:
        raise RuntimeError(f"Parasail alignment saturated for {a!r} vs {b!r}")

    tb = r.traceback
    q = to_text(tb.query)
    ref = to_text(tb.ref)

    if len(q) != len(ref):
        raise RuntimeError("Traceback query/ref lengths differ.")

    aln_len = len(q)
    if aln_len == 0:
        raise RuntimeError("Unexpected zero-length global alignment.")

    matches = sum(
        1
        for qa, rb in zip(q, ref)
        if qa != "-" and rb != "-" and qa == rb
    )
    gaps = sum(
        1
        for qa, rb in zip(q, ref)
        if qa == "-" or rb == "-"
    )
    mismatches = aln_len - matches - gaps

    identity = matches / aln_len
    shorter = min(len(a), len(b))
    longer = max(len(a), len(b))

    return {
        "score": int(r.score),
        "matches": int(matches),
        "mismatches": int(mismatches),
        "gaps": int(gaps),
        "alignment_length": int(aln_len),
        "global_identity": float(identity),
        "matched_fraction_shorter": float(matches / shorter) if shorter else 0.0,
        "length_ratio": float(shorter / longer) if longer else 0.0,
        "trace_query": q,
        "trace_ref": ref,
    }


def better(candidate, current):
    if current is None:
        return True
    ckey = (
        candidate["global_identity"],
        candidate["score"],
        candidate["length_ratio"],
        candidate["matches"],
    )
    okey = (
        current["global_identity"],
        current["score"],
        current["length_ratio"],
        current["matches"],
    )
    return ckey > okey


def nearest_for_query(query, train_rows):
    best_any = None
    best_same = None
    best_opp = None

    for t in train_rows:
        st = global_trace_stats(query["sequence"], t["sequence"])
        st.update(
            {
                "train_index": t["index"],
                "train_id": t["id"],
                "train_sequence": t["sequence"],
                "train_length": t["length"],
                "train_label": t["label"],
                "train_source_file": t["source_file"],
                "direct_exact_string_equal": query["sequence"] == t["sequence"],
            }
        )

        if better(st, best_any):
            best_any = st
        if t["label"] == query["label"]:
            if better(st, best_same):
                best_same = st
        else:
            if better(st, best_opp):
                best_opp = st

    return best_any, best_same, best_opp


def flatten_result(dataset_name, query, any_, same_, opp_):
    row = {
        "dataset": dataset_name,
        "test_index": query["index"],
        "test_id": query["id"],
        "test_sequence": query["sequence"],
        "test_length": query["length"],
        "test_label": query["label"],
        "test_source_file": query["source_file"],
    }

    keys = [
        "train_index",
        "train_id",
        "train_sequence",
        "train_length",
        "train_label",
        "train_source_file",
        "score",
        "matches",
        "mismatches",
        "gaps",
        "alignment_length",
        "global_identity",
        "matched_fraction_shorter",
        "length_ratio",
        "direct_exact_string_equal",
        "trace_query",
        "trace_ref",
    ]

    for prefix, obj in [
        ("nearest_any", any_),
        ("nearest_same", same_),
        ("nearest_opposite", opp_),
    ]:
        if obj is None:
            for key in keys:
                row[f"{prefix}_{key}"] = ""
        else:
            for key in keys:
                row[f"{prefix}_{key}"] = obj[key]

    return row


def bin_identity(x, direct_exact):
    # "Exact" is reserved for direct string equality only.
    if direct_exact:
        return "1.00_exact_string"
    if x >= 0.90:
        return "0.90-<1.00"
    if x >= 0.80:
        return "0.80-<0.90"
    if x >= 0.60:
        return "0.60-<0.80"
    return "<0.60"


def direct_exact_row_count(test_rows, train_rows):
    train_set = {r["sequence"] for r in train_rows}
    return sum(r["sequence"] in train_set for r in test_rows)


def audit_dataset(name, train_rows, test_rows):
    print(f"\n=== {name} ===")
    print(f"train={len(train_rows)} test={len(test_rows)}")
    print(
        "alignment=Needleman-Wunsch global traceback, "
        f"parasail={TRACE_FN_NAME}, matrix=BLOSUM62, "
        f"gap_open={GAP_OPEN}, gap_extend={GAP_EXTEND}"
    )
    print(
        "identity=exact non-gap matches / full traceback alignment length"
    )

    expected_exact_rows = direct_exact_row_count(test_rows, train_rows)
    print(f"direct exact-string test rows present in train={expected_exact_rows}")

    out_rows = []
    start = time.time()

    for i, q in enumerate(test_rows, start=1):
        a, s, o = nearest_for_query(q, train_rows)
        row = flatten_result(name, q, a, s, o)

        direct_exact = bool(row["nearest_any_direct_exact_string_equal"])
        identity = float(row["nearest_any_global_identity"])

        # Fundamental consistency rule:
        # a full global alignment can have identity 1 only when the two
        # full sequences are exactly equal.
        if math.isclose(identity, 1.0, rel_tol=0.0, abs_tol=1e-12) != direct_exact:
            raise RuntimeError(
                "\nFATAL CONSISTENCY ERROR:\n"
                f"dataset={name}\n"
                f"test={q['sequence']}\n"
                f"nearest={row['nearest_any_train_sequence']}\n"
                f"identity={identity}\n"
                f"direct_exact={direct_exact}\n"
                f"trace_query={row['nearest_any_trace_query']}\n"
                f"trace_ref={row['nearest_any_trace_ref']}\n"
            )

        row["nearest_any_identity_bin"] = bin_identity(identity, direct_exact)
        out_rows.append(row)

        if i == 1 or i % 10 == 0 or i == len(test_rows):
            elapsed = time.time() - start
            print(
                f"{name}: {i}/{len(test_rows)} queries completed "
                f"| elapsed={elapsed:.1f}s"
            )

    observed_exact_rows = sum(
        bool(r["nearest_any_direct_exact_string_equal"])
        for r in out_rows
    )

    if observed_exact_rows != expected_exact_rows:
        raise RuntimeError(
            f"{name}: nearest exact-row count {observed_exact_rows} "
            f"does not equal direct set-membership count {expected_exact_rows}."
        )

    return out_rows, expected_exact_rows


def summarize(rows, direct_exact_expectations):
    result = {}

    for dataset in sorted(set(r["dataset"] for r in rows)):
        drows = [r for r in rows if r["dataset"] == dataset]
        bins = defaultdict(lambda: {"all": 0, "positive": 0, "negative": 0})

        identities = []
        false_exact = []

        for r in drows:
            b = r["nearest_any_identity_bin"]
            label_name = "positive" if int(r["test_label"]) == 1 else "negative"
            bins[b]["all"] += 1
            bins[b][label_name] += 1

            identity = float(r["nearest_any_global_identity"])
            identities.append(identity)

            if (
                math.isclose(identity, 1.0, rel_tol=0.0, abs_tol=1e-12)
                and not bool(r["nearest_any_direct_exact_string_equal"])
            ):
                false_exact.append(
                    {
                        "test_sequence": r["test_sequence"],
                        "train_sequence": r["nearest_any_train_sequence"],
                    }
                )

        observed_exact = sum(
            bool(r["nearest_any_direct_exact_string_equal"])
            for r in drows
        )

        result[dataset] = {
            "test_rows": len(drows),
            "mean_nearest_any_global_identity": sum(identities) / len(identities),
            "min_nearest_any_global_identity": min(identities),
            "max_nearest_any_global_identity": max(identities),
            "identity_bins": dict(bins),
            "expected_direct_exact_rows_from_set_membership":
                direct_exact_expectations[dataset],
            "observed_nearest_direct_exact_rows": observed_exact,
            "false_alignment_identity_1_without_exact_string": len(false_exact),
            "n_ge_0_90": sum(x >= 0.90 for x in identities),
            "n_ge_0_80": sum(x >= 0.80 for x in identities),
            "n_ge_0_60": sum(x >= 0.60 for x in identities),
            "validation_pass": (
                observed_exact == direct_exact_expectations[dataset]
                and len(false_exact) == 0
            ),
        }

    return result


def main():
    print("=" * 100)
    print("BioB3P-Trust — Phase 0E v2 Validated Similarity Audit")
    print("=" * 100)
    print(
        "NOTE: Phase 0E v1 similarity output is superseded and must not "
        "be used for scientific interpretation."
    )

    deep_train = (
        read_fasta(DEEP / "train_pos_org.fasta", 1)
        + read_fasta(DEEP / "neg_train.fasta", 0)
    )
    deep_test = (
        read_fasta(DEEP / "pos_test.fasta", 1)
        + read_fasta(DEEP / "neg_test.fasta", 0)
    )

    b3_train = (
        read_fasta(B3S / "train_pos.fasta", 1)
        + read_fasta(B3S / "train_neg_pool.fasta", 0)
    )
    b3_test = (
        read_fasta(B3S / "test_pos.fasta", 1)
        + read_fasta(B3S / "test_neg.fasta", 0)
    )

    all_rows = []
    exact_expectations = {}

    rows, expected = audit_dataset(
        "A_LIT_DeepB3P",
        deep_train,
        deep_test,
    )
    all_rows.extend(rows)
    exact_expectations["A_LIT_DeepB3P"] = expected

    rows, expected = audit_dataset(
        "B_PRIMARY_B3BPFN",
        b3_train,
        b3_test,
    )
    all_rows.extend(rows)
    exact_expectations["B_PRIMARY_B3BPFN"] = expected

    csv_path = OUT / "nearest_training_global_alignment_identity_v2.csv"
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    summary_results = summarize(all_rows, exact_expectations)

    validation_all = all(
        x["validation_pass"]
        for x in summary_results.values()
    )

    summary = {
        "status": "PASS" if validation_all else "FAIL",
        "supersedes": [
            "audits/phase0/similarity/nearest_training_global_alignment_identity.csv",
            "audits/phase0/similarity/nearest_training_global_alignment_identity_summary.json",
        ],
        "method": {
            "algorithm": "Needleman-Wunsch global alignment",
            "implementation": f"parasail {getattr(parasail, '__version__', 'unknown')}",
            "trace_function": TRACE_FN_NAME,
            "matrix": "BLOSUM62",
            "gap_open": GAP_OPEN,
            "gap_extend": GAP_EXTEND,
            "primary_identity_definition":
                "exact non-gap matches / full traceback alignment length",
            "exact_bin_definition":
                "direct canonical sequence string equality only",
            "note": (
                "Similarity values are annotation-only and alignment-model-dependent. "
                "No sequence is removed or moved."
            ),
        },
        "results": summary_results,
    }

    json_path = OUT / "nearest_training_global_alignment_identity_summary_v2.json"
    json_path.write_text(json.dumps(summary, indent=2))

    note_path = OUT / "PHASE0E_v1_SUPERSEDED.txt"
    note_path.write_text(
        "Phase 0E v1 similarity output is superseded by Phase 0E v2.\n"
        "Reason: v1 produced alignment-identity 1.0 cases in the exact-disjoint "
        "B3BPFN split, contradicting the prior exact-string audit. v2 computes "
        "identity from full traceback strings and validates identity=1 against "
        "direct sequence equality.\n"
    )

    print("\n=== VALIDATED SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nWROTE:")
    print(csv_path)
    print(json_path)
    print(note_path)
    print("\nNO RAW DATA WERE MODIFIED.")
    print("NO SEQUENCES WERE REMOVED OR MOVED.")

    if not validation_all:
        raise SystemExit("Phase 0E v2 validation FAILED.")


if __name__ == "__main__":
    main()
