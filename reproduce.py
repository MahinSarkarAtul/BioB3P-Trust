#!/usr/bin/env python3
"""Command-line entry point for the distributed BioB3P-Trust evidence."""
import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def run_script(filename, *args):
    script = ROOT / "reproduction" / filename
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check file hashes and saved results")
    commands.add_parser("check-integrity", help="Check the release manifest")
    commands.add_parser("check-results", help="Recalculate reported point metrics")

    bootstrap = commands.add_parser("bootstrap", help="Recompute grouped intervals")
    bootstrap.add_argument("--out", type=Path, required=True)
    bootstrap.add_argument("--draws", type=int, default=10000)
    bootstrap.add_argument("--seed", type=int, default=20261208)

    export = commands.add_parser("export-checkpoints", help="Export original local arrays")
    export.add_argument("--project", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command in ("verify", "check-integrity"):
        run_script("verify_release_hashes.py")
    if args.command in ("verify", "check-results"):
        run_script("verify_saved_results.py")
    if args.command == "bootstrap":
        if args.draws <= 0:
            parser.error("--draws must be positive")
        run_script("recompute_grouped_bootstrap.py", "--out", args.out,
                   "--draws", args.draws, "--seed", args.seed)
    if args.command == "export-checkpoints":
        run_script("collect_local_grouped_checkpoints.py", "--project", args.project,
                   "--out", args.out)


if __name__ == "__main__":
    main()
