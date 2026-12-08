#!/usr/bin/env python3
from __future__ import annotations

import argparse, shutil
from datetime import datetime
from pathlib import Path
import pandas as pd
import attempt5_external_validation_common_v1 as c

PACKAGED_NAME = "external_panel_seed_candidates_v1.csv"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT_DEFAULT)
    ap.add_argument("--source-csv", type=Path, default=None)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()

    src = a.source_csv
    if src is None:
        # Installer places a frozen copy next to project input.
        src = root / f"inputs/{c.STAGE}/{PACKAGED_NAME}"
    src = c.require(src.expanduser().resolve(), "packaged external candidate seed CSV")

    df = pd.read_csv(src, dtype=str).fillna("")
    c.validate_raw_schema(df)

    out = root / c.RAW_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if c.sha256_file(out) == c.sha256_file(src):
            print("ATTEMPT5 EXTERNAL CANDIDATE POOL: REUSE VERIFIED")
        else:
            raise c.StageError(
                f"Refusing to overwrite an existing non-identical raw external panel: {out}"
            )
    else:
        shutil.copy2(src, out)

    print("ATTEMPT5 EXTERNAL CANDIDATE POOL: READY")
    print(f"Raw candidate rows          : {len(df)}")
    print(f"Raw CSV SHA256              : {c.sha256_file(out)}")
    print("Predictions                 : NOT GENERATED")
    print("Protected benchmark         : NOT ACCESSED")

if __name__ == "__main__":
    main()
