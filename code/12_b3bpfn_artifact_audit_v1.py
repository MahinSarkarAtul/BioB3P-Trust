#!/usr/bin/env python3
"""
BioB3P-Trust Stage 4A — B3BPFN Artifact/Reproduction Audit v1.0

Safety:
- does NOT unpickle or execute released model artifacts;
- does NOT install packages;
- does NOT train;
- records what is actually present and what is only inferred.
"""

from pathlib import Path
import csv, hashlib, importlib.metadata as md, json, re, time

ROOT = Path.home() / "BioB3P_Trust"
REPO = ROOT / "external_repos" / "B3BPFN"
OUT = ROOT / "audits" / "stage4a_b3bpfn_repro_v1"
OUT.mkdir(parents=True, exist_ok=True)

TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
SEARCH_TERMS = [
    "TabPFN", "tabpfn", "iFeatureOmega", "iFeatureOmegaCLI",
    "SelectKBest", "mutual_info_classif", "700", "0.215",
    "random_state", "seed", "undersampl", "esm2_t33_650M_UR50D",
    "341", "1705", "6780", "85"
]
PACKAGES = [
    "tabpfn", "iFeatureOmegaCLI", "transformers", "torch",
    "scikit-learn", "xgboost", "numpy", "pandas"
]

def sha256_file(path: Path, chunk=1024*1024):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def read_fasta_count(path):
    n=0
    with path.open(errors="replace") as f:
        for line in f:
            if line.startswith(">"): n+=1
    return n

def package_versions():
    out={}
    for pkg in PACKAGES:
        try: out[pkg]=md.version(pkg)
        except md.PackageNotFoundError: out[pkg]=None
    return out

def main():
    if not REPO.exists():
        raise FileNotFoundError(REPO)

    print("="*96)
    print("BioB3P-Trust — B3BPFN ARTIFACT/REPRODUCTION AUDIT v1.0")
    print("="*96)
    print("No released pickle/model object will be executed.\n")

    files=[p for p in REPO.rglob("*") if p.is_file() and ".git" not in p.parts]
    rows=[]
    for i,p in enumerate(files,1):
        rows.append({
            "relative_path": str(p.relative_to(REPO)),
            "size_bytes": p.stat().st_size,
            "suffix": p.suffix.lower(),
            "sha256": sha256_file(p),
        })
        if i % 25 == 0 or i == len(files):
            print(f"[inventory] {i}/{len(files)} files", flush=True)

    inv=OUT/"B3BPFN_ARTIFACT_INVENTORY.csv"
    with inv.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    evidence=[]
    for p in files:
        if p.suffix.lower() not in TEXT_SUFFIXES or p.stat().st_size > 5_000_000:
            continue
        try: text=p.read_text(errors="replace")
        except Exception: continue
        lines=text.splitlines()
        for ln,line in enumerate(lines,1):
            for term in SEARCH_TERMS:
                if term.lower() in line.lower():
                    evidence.append({
                        "relative_path": str(p.relative_to(REPO)),
                        "line": ln,
                        "term": term,
                        "text": line[:500],
                    })

    ev=OUT/"B3BPFN_TEXT_EVIDENCE.csv"
    with ev.open("w",newline="") as f:
        fields=["relative_path","line","term","text"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(evidence)

    data_counts={}
    for name in [
        "all_positive.fasta","all_negative.fasta","train_pos.fasta","train_neg_pool.fasta",
        "fit_train_pos.fasta","fit_train_neg_undersampled.fasta","fit_train_mixed_order.fasta",
        "test_pos.fasta","test_neg.fasta"
    ]:
        hits=[p for p in files if p.name==name]
        data_counts[name]=[
            {"path":str(p.relative_to(REPO)),"records":read_fasta_count(p),"sha256":sha256_file(p)}
            for p in hits
        ]

    modelish=[
        r for r in rows
        if r["suffix"] in {".pkl",".pickle",".joblib",".pt",".pth",".ckpt",".bin",".safetensors"}
        or any(x in r["relative_path"].lower() for x in ["selector","scaler","classifier","model"])
    ]

    versions=package_versions()
    status={
        "audit_version":"1.0",
        "timestamp_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "repository":str(REPO),
        "file_count":len(files),
        "installed_package_versions_current_environment":versions,
        "released_model_or_preprocessing_artifact_candidates":modelish,
        "fasta_counts":data_counts,
        "important_warning":
            "Current environment versions are NOT evidence of versions used by B3BPFN. "
            "This audit records released evidence; exact reproduction status must be assigned conservatively.",
        "reproduction_labels":{
            "exact_artifact_reproduction":
                "Use only if released preprocessing/model artifacts can be executed/verified with adequately recovered software.",
            "paper_faithful_algorithmic_reproduction":
                "Use if the published algorithm is reimplemented but exact historical environment/checkpoint cannot be established."
        }
    }
    (OUT/"B3BPFN_REPRO_STATUS.json").write_text(json.dumps(status,indent=2))

    deviations=OUT/"REPRODUCTION_DEVIATIONS.md"
    if not deviations.exists():
        deviations.write_text(
"""# B3BPFN Reproduction Deviations

This file is intentionally created before reproduction.

Record every deviation from released/published B3BPFN here before interpreting results.

| Item | Published/released evidence | Our implementation | Exact match? | Reason / impact |
|---|---|---|---|---|
| TabPFN version/checkpoint | TBD from audit | TBD | TBD | |
| iFeatureOmegaCLI version | TBD from audit | TBD | TBD | |
| ESM2 model | esm2_t33_650M_UR50D if verified | TBD | TBD | |
| Pooling | masked sum if verified | TBD | TBD | |
| Feature families | TBD from audit | TBD | TBD | |
| Fused dimensionality | 2121 if verified | TBD | TBD | |
| MI / K selection | K=700 historical comparator | TBD | TBD | |
| Scaling | TBD | TBD | TBD | |
| Undersampling | 1:5 / seed 42 if verified | TBD | TBD | |
| Threshold | 0.215 if verified | TBD | TBD | |
"""
        )

    with (OUT/"B3BPFN_AUDIT_SHA256.txt").open("w") as f:
        for p in [inv,ev,OUT/"B3BPFN_REPRO_STATUS.json",deviations]:
            f.write(f"{sha256_file(p)}  {p.name}\n")

    print("\nCurrent environment package visibility (NOT historical-version evidence):")
    for k,v in versions.items(): print(f"  {k:18s}: {v}")
    print(f"\nReleased artifact candidates: {len(modelish)}")
    print(f"Text evidence hits: {len(evidence)}")
    print(f"WROTE: {OUT}")
    print("B3BPFN ARTIFACT AUDIT: PASS")

if __name__=="__main__":
    main()
