#!/usr/bin/env python3
"""
BioB3P-Trust Stage 4A — RichRep / iFeatureOmega Preflight v1.0

No installation. No model training. No protected-test feature extraction.
Audits:
- package visibility/version
- command visibility
- B3BPFN textual evidence for descriptor families
- B-PRIMARY train-pool counts only
"""

from pathlib import Path
import csv, importlib.metadata as md, json, shutil, subprocess, time

ROOT=Path.home()/"BioB3P_Trust"
REPO=ROOT/"external_repos"/"B3BPFN"
OUT=ROOT/"audits"/"stage4a_richrep_preflight_v1"
OUT.mkdir(parents=True,exist_ok=True)

FAMILIES=["AAC","DPC","CTDC","CTDT","CTDD","PAAC","QSOrder","APAAC","GAAC","Moran","Geary"]

def pkg_version(names):
    for n in names:
        try: return n, md.version(n)
        except md.PackageNotFoundError: pass
    return None,None

def fasta_count(path):
    return sum(1 for line in path.open(errors="replace") if line.startswith(">"))

def find_one(name):
    hits=[p for p in REPO.rglob(name) if ".git" not in p.parts]
    if len(hits)!=1: raise RuntimeError(f"Expected one {name}, found {hits}")
    return hits[0]

def main():
    print("="*96)
    print("BioB3P-Trust — RichRep/iFeatureOmega PREFLIGHT v1.0")
    print("="*96)

    pkg,pver=pkg_version(["iFeatureOmegaCLI","ifeatureomegacli","iFeatureOmega"])
    commands={}
    for c in ["iFeatureOmegaCLI","ifeatureomega","iFeatureOmega"]:
        commands[c]=shutil.which(c)

    train_pos=find_one("train_pos.fasta")
    train_neg=find_one("train_neg_pool.fasta")
    counts={"train_pos":fasta_count(train_pos),"train_neg_pool":fasta_count(train_neg)}

    evidence=[]
    for p in REPO.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".py",".md",".txt",".json",".csv"} or p.stat().st_size>5_000_000:
            continue
        try: text=p.read_text(errors="replace")
        except Exception: continue
        for fam in FAMILIES:
            if fam.lower() in text.lower():
                evidence.append({"family":fam,"path":str(p.relative_to(REPO))})

    family_status={fam:sorted({x["path"] for x in evidence if x["family"]==fam}) for fam in FAMILIES}

    result={
        "preflight_version":"1.0",
        "timestamp_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "package_name_detected":pkg,
        "package_version_detected":pver,
        "commands":commands,
        "b_primary_train_counts":counts,
        "reported_target_families":FAMILIES,
        "repository_text_evidence":family_status,
        "protected_test_feature_extraction_performed":False,
        "next_rule":
            "Do not install or run descriptor extraction until Stage 4A audit confirms the intended tool/version/API "
            "and the prior BioCore provenance is locked.",
    }
    (OUT/"RICHREP_PREFLIGHT.json").write_text(json.dumps(result,indent=2))

    print("B-PRIMARY train counts:",counts)
    print("Package:",pkg,pver)
    print("Commands:")
    for k,v in commands.items(): print(f"  {k}: {v}")
    print("\nRepository family evidence:")
    for fam in FAMILIES: print(f"  {fam:8s}: {len(family_status[fam])} file(s)")
    print(f"\nWROTE: {OUT}")
    if counts != {"train_pos":341,"train_neg_pool":6780}:
        raise SystemExit("RICHREP PREFLIGHT: FAIL — unexpected B-PRIMARY training counts.")
    print("RICHREP PREFLIGHT: PASS (environment/tool availability may still require action after audit).")

if __name__=="__main__":
    main()
