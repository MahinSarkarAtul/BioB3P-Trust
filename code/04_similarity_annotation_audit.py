#!/usr/bin/env python3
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
        "Install inside the active project environment with:\n"
        "  python -m pip install parasail==1.3.4\n",
        file=sys.stderr,
    )
    raise

PROJECT = Path.home() / "BioB3P_Trust"
DEEP = PROJECT / "external_repos" / "deepB3P" / "data"
B3S = PROJECT / "external_repos" / "B3BPFN" / "data" / "final_model_split"
OUT = PROJECT / "audits" / "phase0" / "similarity"
OUT.mkdir(parents=True, exist_ok=True)

GAP_OPEN = 10
GAP_EXTEND = 1
MATRIX = parasail.blosum62

def canon(seq):
    return "".join(str(seq).split()).upper()

def read_fasta(path, label):
    rows = []
    for idx, rec in enumerate(SeqIO.parse(str(path), "fasta")):
        s = canon(rec.seq)
        rows.append({
            "index": idx,
            "id": rec.id,
            "header": rec.description,
            "sequence": s,
            "length": len(s),
            "label": int(label),
        })
    return rows

def global_stats(a, b):
    # Needleman-Wunsch global alignment with BLOSUM62, gap-open 10, gap-extension 1.
    # parasail stats returns exact-match count and alignment length for the chosen alignment.
    r = parasail.nw_stats_scan_16(a, b, GAP_OPEN, GAP_EXTEND, MATRIX)
    aln_len = int(r.length)
    matches = int(r.matches)
    identity = (matches / aln_len) if aln_len else 0.0
    shorter = min(len(a), len(b))
    matched_fraction_shorter = (matches / shorter) if shorter else 0.0
    length_ratio = (shorter / max(len(a), len(b))) if max(len(a), len(b)) else 0.0
    return {
        "score": int(r.score),
        "matches": matches,
        "alignment_length": aln_len,
        "global_identity": identity,
        "matched_fraction_shorter": matched_fraction_shorter,
        "length_ratio": length_ratio,
    }

def better(candidate, current):
    if current is None:
        return True
    # Primary: global identity. Secondary: alignment score. Tertiary: length ratio.
    ckey = (
        candidate["global_identity"],
        candidate["score"],
        candidate["length_ratio"],
    )
    okey = (
        current["global_identity"],
        current["score"],
        current["length_ratio"],
    )
    return ckey > okey

def nearest_for_query(query, train_rows):
    best_any = None
    best_same = None
    best_opp = None

    for t in train_rows:
        st = global_stats(query["sequence"], t["sequence"])
        st.update({
            "train_index": t["index"],
            "train_id": t["id"],
            "train_sequence": t["sequence"],
            "train_length": t["length"],
            "train_label": t["label"],
        })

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
    }

    for prefix, obj in [("nearest_any", any_), ("nearest_same", same_), ("nearest_opposite", opp_)]:
        if obj is None:
            for key in [
                "train_index", "train_id", "train_sequence", "train_length",
                "train_label", "score", "matches", "alignment_length",
                "global_identity", "matched_fraction_shorter", "length_ratio"
            ]:
                row[f"{prefix}_{key}"] = ""
        else:
            for key, value in obj.items():
                row[f"{prefix}_{key}"] = value

    return row

def bin_identity(x):
    if math.isclose(x, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return "1.00_exact"
    if x >= 0.90:
        return "0.90-<1.00"
    if x >= 0.80:
        return "0.80-<0.90"
    if x >= 0.60:
        return "0.60-<0.80"
    return "<0.60"

def audit_dataset(name, train_rows, test_rows):
    print(f"\n=== {name} ===")
    print(f"train={len(train_rows)} test={len(test_rows)}")
    print(
        f"alignment=Needleman-Wunsch global, matrix=BLOSUM62, "
        f"gap_open={GAP_OPEN}, gap_extend={GAP_EXTEND}"
    )

    out_rows = []
    start = time.time()

    for i, q in enumerate(test_rows, start=1):
        a, s, o = nearest_for_query(q, train_rows)
        row = flatten_result(name, q, a, s, o)
        row["nearest_any_identity_bin"] = bin_identity(float(row["nearest_any_global_identity"]))
        out_rows.append(row)

        if i == 1 or i % 10 == 0 or i == len(test_rows):
            elapsed = time.time() - start
            print(f"{name}: {i}/{len(test_rows)} queries completed | elapsed={elapsed:.1f}s")

    return out_rows

def summarize(rows):
    result = {}
    for dataset in sorted(set(r["dataset"] for r in rows)):
        drows = [r for r in rows if r["dataset"] == dataset]
        bins = defaultdict(lambda: {"all": 0, "positive": 0, "negative": 0})

        identities = []
        for r in drows:
            b = r["nearest_any_identity_bin"]
            bins[b]["all"] += 1
            bins[b]["positive" if int(r["test_label"]) == 1 else "negative"] += 1
            identities.append(float(r["nearest_any_global_identity"]))

        result[dataset] = {
            "test_rows": len(drows),
            "mean_nearest_any_global_identity": sum(identities) / len(identities),
            "min_nearest_any_global_identity": min(identities),
            "max_nearest_any_global_identity": max(identities),
            "identity_bins": dict(bins),
            "n_exact_nearest": sum(math.isclose(x, 1.0, abs_tol=1e-12) for x in identities),
            "n_ge_0_90": sum(x >= 0.90 for x in identities),
            "n_ge_0_80": sum(x >= 0.80 for x in identities),
            "n_ge_0_60": sum(x >= 0.60 for x in identities),
        }
    return result

def main():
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
    all_rows.extend(audit_dataset("A_LIT_DeepB3P", deep_train, deep_test))
    all_rows.extend(audit_dataset("B_PRIMARY_B3BPFN", b3_train, b3_test))

    csv_path = OUT / "nearest_training_global_alignment_identity.csv"
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    summary = {
        "method": {
            "algorithm": "Needleman-Wunsch global alignment",
            "implementation": f"parasail {getattr(parasail, '__version__', 'unknown')}",
            "matrix": "BLOSUM62",
            "gap_open": GAP_OPEN,
            "gap_extend": GAP_EXTEND,
            "primary_identity_definition": "exact matches / global alignment length",
            "secondary_outputs": [
                "matched exact residues / shorter sequence length",
                "shorter/longer sequence length ratio",
                "alignment score"
            ],
            "note": (
                "These values are alignment-model-dependent annotations. "
                "They are not used to delete or move any sequence."
            ),
        },
        "results": summarize(all_rows),
    }

    json_path = OUT / "nearest_training_global_alignment_identity_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nWROTE:")
    print(csv_path)
    print(json_path)
    print("\nNO RAW DATA WERE MODIFIED.")
    print("NO SEQUENCES WERE REMOVED OR MOVED.")

if __name__ == "__main__":
    main()
