#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B0 RichRep Recipe Lock v1.0

No model training.
No protected-test loading.
No pickle execution.
No package installation.

This script freezes the paper/repository-supported RichRep recipe that will be
tested in a separate feature-extraction environment.
"""
from pathlib import Path
import hashlib, json, time, re

ROOT = Path.home()/"BioB3P_Trust"
REPO = ROOT/"external_repos"/"B3BPFN"
OUT = ROOT/"locks"/"stage4b0_richrep_v1"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = REPO/"train_peptide_final.py"
README = REPO/"README.md"

EXPECTED = [
    "AAC",
    "DPC type 1",
    "CTDC",
    "CTDT",
    "CTDD",
    "PAAC",
    "QSOrder",
    "APAAC",
    "GAAC",
    "Moran",
    "Geary",
]

def sha256_file(p, chunk=1024*1024):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def contexts(text, terms, radius=2):
    lines=text.splitlines()
    hits=[]
    for i,line in enumerate(lines,1):
        if any(t.lower() in line.lower() for t in terms):
            a=max(1,i-radius); b=min(len(lines),i+radius)
            hits.append({
                "line":i,
                "context_start":a,
                "context_end":b,
                "text":"\n".join(f"{j}: {lines[j-1]}" for j in range(a,b+1))
            })
    return hits

def main():
    if not TRAIN.exists():
        raise FileNotFoundError(TRAIN)
    text=TRAIN.read_text(errors="replace")
    readme=README.read_text(errors="replace") if README.exists() else ""

    evidence_terms = [
        "iFeatureOmegaCLI", "get_descriptor", "DPC type 1", "CTDC", "CTDT",
        "CTDD", "PAAC", "QSOrder", "APAAC", "GAAC", "Moran", "Geary",
        "2121", "841", "SelectKBest", "mutual_info_classif", "k=700",
        "esm2_t33_650M_UR50D", "0.215"
    ]
    ev=contexts(text,evidence_terms,2)

    # Conservative validation: each family (or its base token) must appear in
    # either the released training script or README before we freeze the recipe.
    missing=[]
    for d in EXPECTED:
        token="DPC" if d=="DPC type 1" else d
        if token.lower() not in text.lower() and token.lower() not in readme.lower():
            missing.append(d)

    if missing:
        raise SystemExit(f"RICHREP RECIPE LOCK: FAIL — missing released evidence for {missing}")

    recipe = {
        "version":"1.0",
        "timestamp_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_train_script":str(TRAIN.relative_to(ROOT)),
        "source_train_script_sha256":sha256_file(TRAIN),
        "source_readme":str(README.relative_to(ROOT)) if README.exists() else None,
        "source_readme_sha256":sha256_file(README) if README.exists() else None,
        "descriptor_names_to_test":EXPECTED,
        "paper_reported_ifeature_dimension_after_duplicate_column_removal":841,
        "paper_reported_esm2_model":"facebook/esm2_t33_650M_UR50D",
        "paper_reported_esm2_dimension":1280,
        "paper_reported_fused_dimension":2121,
        "historical_top_k":700,
        "historical_threshold":0.215,
        "status":"PAPER/REPOSITORY-SUPPORTED; iFeatureOmegaCLI historical package version remains unpinned",
        "rule":"Do not call this an exact software reproduction unless the historical package/checkpoint is independently recovered."
    }

    (OUT/"RICHREP_RECIPE_v1.0.json").write_text(json.dumps(recipe,indent=2))
    with (OUT/"RICHREP_SOURCE_EVIDENCE.txt").open("w") as f:
        for x in ev:
            f.write(f"--- hit line {x['line']} ---\n{x['text']}\n\n")

    lock_files=[OUT/"RICHREP_RECIPE_v1.0.json",OUT/"RICHREP_SOURCE_EVIDENCE.txt"]
    with (OUT/"RICHREP_RECIPE_SHA256.txt").open("w") as f:
        for p in lock_files:
            f.write(f"{sha256_file(p)}  {p.name}\n")

    print("="*100)
    print("BioB3P-Trust — RichRep Recipe Lock v1.0")
    print("="*100)
    print("Training script SHA256:", recipe["source_train_script_sha256"])
    print("Descriptors:")
    for d in EXPECTED:
        print("  -",d)
    print("Expected iFeature dimension:",841)
    print("Expected ESM2 dimension:",1280)
    print("Expected fused dimension:",2121)
    print("Historical K:",700)
    print("Historical threshold:",0.215)
    print(f"WROTE: {OUT}")
    print("RICHREP RECIPE LOCK: PASS")

if __name__=="__main__":
    main()
