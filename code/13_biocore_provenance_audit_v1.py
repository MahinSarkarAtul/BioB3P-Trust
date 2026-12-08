#!/usr/bin/env python3
"""
BioB3P-Trust Stage 4A — BioCore Provenance Audit v1.0

The 13 BioCore features were already used earlier. This script searches the project code/results
for the exact implementation and freezes evidence of how they were calculated before RichRep/
BioHybrid experiments begin.

It does NOT recompute BioCore and does NOT install anything.
"""

from pathlib import Path
import csv, hashlib, json, re, time

ROOT=Path.home()/"BioB3P_Trust"
OUT=ROOT/"audits"/"stage4a_biocore_provenance_v1"
OUT.mkdir(parents=True,exist_ok=True)

TERMS=[
    "charge_at_pH","isoelectric_point","ProteinAnalysis","molecular_weight","gravy",
    "aromatic_fraction","hydrophobic_fraction","polar_fraction","positive_fraction",
    "negative_fraction","proline_fraction","glycine_fraction","charge_density"
]
SUFFIXES={".py",".ipynb",".md",".txt",".json",".yaml",".yml"}

def sha256_file(p,chunk=1024*1024):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def main():
    candidates=[]
    roots=[ROOT/"code",ROOT/"protocols",ROOT/"results"]
    paths=[]
    for r in roots:
        if r.exists():
            paths += [p for p in r.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES and p.stat().st_size<8_000_000]

    for i,p in enumerate(paths,1):
        try: text=p.read_text(errors="replace")
        except Exception: continue
        low=text.lower()
        hits=[t for t in TERMS if t.lower() in low]
        if hits:
            candidates.append({
                "path":str(p.relative_to(ROOT)),
                "sha256":sha256_file(p),
                "hit_count":len(hits),
                "terms":";".join(hits),
            })
        if i%100==0: print(f"[scan] {i}/{len(paths)}",flush=True)

    candidates.sort(key=lambda x:(-x["hit_count"],x["path"]))
    outcsv=OUT/"BIOCORE_IMPLEMENTATION_CANDIDATES.csv"
    with outcsv.open("w",newline="") as f:
        fields=["path","sha256","hit_count","terms"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(candidates)

    summary={
        "audit_version":"1.0",
        "timestamp_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files_scanned":len(paths),
        "candidate_files":len(candidates),
        "top_candidates":candidates[:10],
        "decision_rule":
            "Do not create a new BioCore implementation until the prior implementation is identified "
            "or an explicit documented migration is approved.",
    }
    (OUT/"BIOCORE_PROVENANCE_SUMMARY.json").write_text(json.dumps(summary,indent=2))

    print("\nTop implementation candidates:")
    for x in candidates[:10]:
        print(f"  hits={x['hit_count']:2d}  {x['path']}")
    print(f"\nWROTE: {OUT}")
    if not candidates:
        print("BIOCORE PROVENANCE AUDIT: REVIEW REQUIRED — no implementation candidate found.")
    else:
        print("BIOCORE PROVENANCE AUDIT: PASS (manual confirmation of top candidate still required).")

if __name__=="__main__":
    main()
