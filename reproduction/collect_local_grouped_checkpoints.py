#!/usr/bin/env python3
"""Export verified grouped prediction and selector arrays from the original project."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
GROUPED_PREFIXES = (
    "results/BioB3P_Gate04_grouped_v1/",
    "results/BioB3P_Gate03_pilot_safc3le1/",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.project.resolve()
    destination = args.out.resolve()
    if destination.exists():
        raise SystemExit("Choose a new export directory (refusing overwrite).")

    manifest = ROOT / "evidence/replay_input_requirements.csv"
    with manifest.open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["path_relative_to_project"].startswith(GROUPED_PREFIXES)
            and row["path_relative_to_project"].endswith(".npz")
        ]
    if len(rows) != 101:
        raise SystemExit("Unexpected checkpoint count")

    # Validate every source before writing any exported artifact.
    for row in rows:
        path = source / row["path_relative_to_project"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != row["expected_sha256"]:
            raise SystemExit(f"Hash mismatch: {path}")

    destination.mkdir(parents=True, exist_ok=False)
    for row in rows:
        relative_path = row["path_relative_to_project"]
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative_path, target)
    print("CHECKPOINT_EXPORT_PASS: 101 exact NPZ files in", destination)


if __name__ == "__main__":
    main()
