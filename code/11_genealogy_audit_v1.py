#!/usr/bin/env python3
"""
BioB3P-Trust Stage 4A — Genealogy Audit v1.0

Purpose:
- Recompute exact sequence relationships between released DeepB3P and B3BPFN files.
- Create versioned, inspectable artifacts.
- No model training.
- No feature selection.
- No package installation.
"""

from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import csv, hashlib, json, sys, time

ROOT = Path.home() / "BioB3P_Trust"
OUT = ROOT / "audits" / "stage4a_genealogy_v1"
OUT.mkdir(parents=True, exist_ok=True)

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

def sha256_file(path: Path, chunk=1024*1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def seq_hash(seq: str):
    return hashlib.sha256(seq.encode()).hexdigest()

def read_fasta(path: Path):
    recs = []
    header = None
    chunks = []
    with path.open() as f:
        for line in f:
            line = line.rstrip("\n\r")
            if line.startswith(">"):
                if header is not None:
                    raw = "".join(chunks)
                    canon = "".join(raw.split()).upper()
                    recs.append((header, raw, canon))
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.strip())
    if header is not None:
        raw = "".join(chunks)
        canon = "".join(raw.split()).upper()
        recs.append((header, raw, canon))
    return recs

def find_one(base: Path, filename: str, contains=None):
    hits = [p for p in base.rglob(filename) if ".git" not in p.parts]
    if contains:
        hits = [p for p in hits if contains.lower() in str(p).lower()]
    if len(hits) != 1:
        raise RuntimeError(f"Expected exactly one {filename!r} under {base}, found {len(hits)}: {hits[:8]}")
    return hits[0]

def resolve():
    deep = ROOT / "external_repos" / "deepB3P"
    b3 = ROOT / "external_repos" / "B3BPFN"
    if not deep.exists() or not b3.exists():
        raise FileNotFoundError("Expected external_repos/deepB3P and external_repos/B3BPFN.")
    files = {
        "A_train_pos": find_one(deep, "train_pos_org.fasta"),
        "A_test_pos": find_one(deep, "pos_test.fasta"),
        "A_train_neg": find_one(deep, "neg_train.fasta"),
        "A_test_neg": find_one(deep, "neg_test.fasta"),
        "B_all_pos": find_one(b3, "all_positive.fasta"),
        "B_all_neg": find_one(b3, "all_negative.fasta"),
        "B_train_pos": find_one(b3, "train_pos.fasta"),
        "B_train_neg": find_one(b3, "train_neg_pool.fasta"),
        "B_test_pos": find_one(b3, "test_pos.fasta"),
        "B_test_neg": find_one(b3, "test_neg.fasta"),
    }
    return files

def main():
    print("="*96)
    print("BioB3P-Trust — GENEALOGY AUDIT v1.0")
    print("="*96)
    files = resolve()

    datasets = {}
    inventory = []
    sequence_sources = defaultdict(list)

    for i, (name, path) in enumerate(files.items(), 1):
        recs = read_fasta(path)
        seqs = [r[2] for r in recs]
        datasets[name] = set(seqs)
        invalid = sorted({c for s in seqs for c in s if c not in AA20})
        inventory.append({
            "set": name,
            "path": str(path.relative_to(ROOT)),
            "sha256_file": sha256_file(path),
            "rows": len(seqs),
            "unique_sequences": len(set(seqs)),
            "duplicate_rows": len(seqs) - len(set(seqs)),
            "invalid_symbols": "".join(invalid),
        })
        for header, raw, seq in recs:
            sequence_sources[seq].append((name, header))
        print(f"[{i:02d}/{len(files)}] {name:14s} rows={len(seqs):5d} unique={len(set(seqs)):5d}")

    inv_path = OUT / "GENEALOGY_FILE_INVENTORY.csv"
    with inv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=inventory[0].keys())
        w.writeheader(); w.writerows(inventory)

    names = list(datasets)
    matrix_rows = []
    for a in names:
        row = {"set": a}
        for b in names:
            row[b] = len(datasets[a] & datasets[b])
        matrix_rows.append(row)

    mat_path = OUT / "GENEALOGY_PAIRWISE_EXACT.csv"
    with mat_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set"] + names)
        w.writeheader(); w.writerows(matrix_rows)

    map_path = OUT / "GENEALOGY_SEQUENCE_MAP.csv"
    with map_path.open("w", newline="") as f:
        fields = ["sequence_sha256", "sequence", "length", "n_source_records", "source_sets", "headers"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for seq in sorted(sequence_sources):
            vals = sequence_sources[seq]
            w.writerow({
                "sequence_sha256": seq_hash(seq),
                "sequence": seq,
                "length": len(seq),
                "n_source_records": len(vals),
                "source_sets": ";".join(sorted({x[0] for x in vals})),
                "headers": " || ".join(f"{s}:{h}" for s,h in vals),
            })

    checks = {
        "B_all_pos_equals_exact_dedup_A_train_plus_test_pos":
            datasets["B_all_pos"] == (datasets["A_train_pos"] | datasets["A_test_pos"]),
        "B_all_neg_equals_exact_dedup_A_train_plus_test_neg":
            datasets["B_all_neg"] == (datasets["A_train_neg"] | datasets["A_test_neg"]),
        "B_train_test_pos_exact_overlap":
            len(datasets["B_train_pos"] & datasets["B_test_pos"]),
        "B_train_test_neg_exact_overlap":
            len(datasets["B_train_neg"] & datasets["B_test_neg"]),
        "A_train_test_pos_exact_overlap":
            len(datasets["A_train_pos"] & datasets["A_test_pos"]),
        "A_train_test_neg_exact_overlap":
            len(datasets["A_train_neg"] & datasets["A_test_neg"]),
    }

    diff = {
        "positive_B_minus_A_union": sorted(datasets["B_all_pos"] - (datasets["A_train_pos"] | datasets["A_test_pos"])),
        "positive_A_union_minus_B": sorted((datasets["A_train_pos"] | datasets["A_test_pos"]) - datasets["B_all_pos"]),
        "negative_B_minus_A_union": sorted(datasets["B_all_neg"] - (datasets["A_train_neg"] | datasets["A_test_neg"])),
        "negative_A_union_minus_B": sorted((datasets["A_train_neg"] | datasets["A_test_neg"]) - datasets["B_all_neg"]),
    }

    summary = {
        "audit_version": "1.0",
        "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks": checks,
        "set_sizes": {k: len(v) for k,v in datasets.items()},
        "set_differences": diff,
        "note": "Exact sequence genealogy only. Similarity analysis is kept separate from exact-set identity.",
    }
    (OUT / "GENEALOGY_SUMMARY.json").write_text(json.dumps(summary, indent=2))

    # Hash all outputs.
    outputs = [inv_path, mat_path, map_path, OUT / "GENEALOGY_SUMMARY.json"]
    with (OUT / "GENEALOGY_SHA256.txt").open("w") as f:
        for p in outputs:
            f.write(f"{sha256_file(p)}  {p.name}\n")

    print("\nKEY CHECKS")
    for k,v in checks.items():
        print(f"  {k}: {v}")
    print(f"\nWROTE: {OUT}")
    if not checks["B_all_pos_equals_exact_dedup_A_train_plus_test_pos"] or not checks["B_all_neg_equals_exact_dedup_A_train_plus_test_neg"]:
        raise SystemExit("GENEALOGY AUDIT: FAIL — cross-dataset set-equality check did not reproduce.")
    if checks["B_train_test_pos_exact_overlap"] != 0 or checks["B_train_test_neg_exact_overlap"] != 0:
        raise SystemExit("GENEALOGY AUDIT: FAIL — B-PRIMARY exact train/test overlap is nonzero.")
    print("GENEALOGY AUDIT: PASS")

if __name__ == "__main__":
    main()
