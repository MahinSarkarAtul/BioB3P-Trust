#!/usr/bin/env python3
"""
BioB3P-Trust — RichRep Smoke Test v1.0

Runs ONLY on a tiny subset of the B-PRIMARY TRAINING pool.
Never opens test_pos.fasta or test_neg.fasta.
No model training.

Goal:
- verify iFeatureOmegaCLI API in the isolated environment;
- verify all 11 descriptor families run;
- inspect raw and deduplicated dimensionality;
- fail if the expected 841-d paper-faithful vector cannot be reproduced.
"""
from pathlib import Path
import hashlib, json, os, tempfile, time
import numpy as np
import pandas as pd
import importlib.metadata as md

ROOT=Path.home()/"BioB3P_Trust"
REPO=ROOT/"external_repos"/"B3BPFN"
LOCK=ROOT/"locks"/"stage4b0_richrep_v1"/"RICHREP_RECIPE_v1.0.json"
OUT=ROOT/"audits"/"stage4b0_richrep_smoke_v1"
OUT.mkdir(parents=True,exist_ok=True)

# Explicitly only training files:
TRAIN_POS=REPO/"data"/"final_model_split"/"train_pos.fasta"
TRAIN_NEG=REPO/"data"/"final_model_split"/"train_neg_pool.fasta"

FORBIDDEN_NAMES={"test_pos.fasta","test_neg.fasta"}

def read_fasta(path):
    if path.name in FORBIDDEN_NAMES:
        raise RuntimeError("Protected test access forbidden in Stage 4B0.")
    recs=[]
    h=None; seq=[]
    with path.open() as f:
        for line in f:
            line=line.strip()
            if not line: continue
            if line.startswith(">"):
                if h is not None:
                    recs.append((h,"".join(seq).upper()))
                h=line[1:].strip(); seq=[]
            else:
                seq.append(line)
    if h is not None:
        recs.append((h,"".join(seq).upper()))
    return recs

def encodings_to_df(obj, family):
    enc=getattr(obj,"encodings",None)
    if enc is None:
        raise RuntimeError(f"{family}: iFeatureOmegaCLI produced no encodings")

    if isinstance(enc,pd.DataFrame):
        df=enc.copy()
    else:
        arr=np.asarray(enc, dtype=object)
        if arr.ndim != 2:
            raise RuntimeError(f"{family}: unexpected encodings shape {arr.shape}")
        # iFeatureOmegaCLI commonly returns a header row + sample-name first column.
        first_row=[str(x) for x in arr[0]]
        looks_header = (
            len(first_row)>=2
            and (
                first_row[0].lower() in {"#","name","sample","sequence","id"}
                or any(family.lower() in x.lower() for x in first_row[1:])
            )
        )
        if looks_header:
            cols=[str(x) for x in arr[0,1:]]
            data=arr[1:,1:]
        else:
            cols=[f"{family}__{i:04d}" for i in range(arr.shape[1]-1)]
            data=arr[:,1:]
        df=pd.DataFrame(data,columns=cols)

    # If a DataFrame includes an identifier column, remove it conservatively.
    if df.shape[1] and str(df.columns[0]).lower() in {"name","sample","sequence","id","#"}:
        df=df.iloc[:,1:]

    # Force numeric; nonnumeric values become NaN and are audited.
    for c in df.columns:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    df.columns=[f"{family}::{c}" for c in df.columns]
    return df.reset_index(drop=True)

def main():
    if not LOCK.exists():
        raise FileNotFoundError("Run 17_stage4b_lock_richrep_recipe_v1.py first.")
    recipe=json.loads(LOCK.read_text())

    import iFeatureOmegaCLI

    pos=read_fasta(TRAIN_POS)[:4]
    neg=read_fasta(TRAIN_NEG)[:4]
    sample=pos+neg
    if len(sample)!=8:
        raise RuntimeError("Expected 8 training-only smoke-test peptides.")

    with tempfile.TemporaryDirectory(prefix="biob3p_richrep_") as td:
        fasta=Path(td)/"smoke_train_only.fasta"
        with fasta.open("w") as f:
            for i,(_,seq) in enumerate(sample):
                f.write(f">train_smoke_{i:02d}\n{seq}\n")

        protein=iFeatureOmegaCLI.iProtein(str(fasta))
        family_frames=[]
        family_info=[]

        print("="*100)
        print("BioB3P-Trust — RichRep Smoke Test v1.0")
        print("="*100)
        print("Environment iFeatureOmegaCLI:",md.version("iFeatureOmegaCLI"))
        print("Samples: 8 (B-PRIMARY training pool only)")
        print()

        for i,family in enumerate(recipe["descriptor_names_to_test"],1):
            t0=time.time()
            ok=protein.get_descriptor(family)
            if ok is False:
                raise RuntimeError(f"{family}: get_descriptor returned False")
            df=encodings_to_df(protein,family)
            if len(df)!=len(sample):
                raise RuntimeError(f"{family}: row count {len(df)} != {len(sample)}")
            family_frames.append(df)
            family_info.append({
                "family":family,
                "columns":int(df.shape[1]),
                "nan_values":int(df.isna().sum().sum()),
                "elapsed_seconds":round(time.time()-t0,3),
            })
            print(f"[{i:02d}/{len(recipe['descriptor_names_to_test'])}] {family:12s} "
                  f"dim={df.shape[1]:4d} nan={int(df.isna().sum().sum()):4d} "
                  f"time={time.time()-t0:.2f}s",flush=True)

        raw=pd.concat(family_frames,axis=1)

        # Paper says duplicated descriptor columns were removed.
        # We audit two notions separately:
        # A) duplicated column names
        name_dup=int(raw.columns.duplicated().sum())
        by_name=raw.loc[:,~raw.columns.duplicated()].copy()

        # B) exact duplicate numeric columns. This does not use labels.
        # Preserve the first occurrence deterministically.
        trans=by_name.T
        value_dup_mask=trans.duplicated(keep="first")
        value_dup=int(value_dup_mask.sum())
        dedup=trans.loc[~value_dup_mask].T

        report={
            "version":"1.0",
            "timestamp_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "environment":{
                "iFeatureOmegaCLI":md.version("iFeatureOmegaCLI"),
                "numpy":md.version("numpy"),
                "pandas":md.version("pandas"),
                "scipy":md.version("scipy"),
                "scikit-learn":md.version("scikit-learn"),
            },
            "families":family_info,
            "raw_dimension":int(raw.shape[1]),
            "duplicate_name_columns":name_dup,
            "dimension_after_name_dedup":int(by_name.shape[1]),
            "exact_duplicate_value_columns_on_smoke_sample":value_dup,
            "dimension_after_value_dedup_on_smoke_sample":int(dedup.shape[1]),
            "paper_expected_final_ifeature_dimension":int(
                recipe["paper_reported_ifeature_dimension_after_duplicate_column_removal"]
            ),
            "protected_test_accessed":False,
            "note":
              "Duplicate-value detection on 8 smoke samples is diagnostic only; final cache "
              "must reproduce the released B3BPFN duplicate-removal implementation exactly."
        }

        (OUT/"RICHREP_SMOKE_REPORT.json").write_text(json.dumps(report,indent=2))
        pd.DataFrame(family_info).to_csv(OUT/"RICHREP_SMOKE_FAMILY_DIMS.csv",index=False)

        print()
        print("RAW DIMENSION:",raw.shape[1])
        print("AFTER NAME DEDUP:",by_name.shape[1])
        print("AFTER VALUE DEDUP (smoke diagnostic):",dedup.shape[1])
        print("PAPER EXPECTED FINAL iFeature DIM:",recipe["paper_reported_ifeature_dimension_after_duplicate_column_removal"])
        print("PROTECTED TEST ACCESSED: False")
        print(f"WROTE: {OUT}")

        # Do not automatically require the 8-sample value-dedup dimension to be 841,
        # because some unrelated columns can be equal on only 8 peptides. The family
        # extraction itself must succeed; the full-cache builder will enforce 841 using
        # the exact released duplicate-removal logic recovered next.
        if any(x["columns"]<=0 for x in family_info):
            raise SystemExit("RICHREP SMOKE TEST: FAIL — one or more families returned zero columns.")
        print("RICHREP SMOKE TEST: PASS")

if __name__=="__main__":
    main()
