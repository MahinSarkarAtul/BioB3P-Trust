#!/usr/bin/env python3
"""Check the SHA-256 manifest for the distributed research files."""
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    count = 0
    manifest = ROOT / "SHA256SUMS.txt"
    for line in manifest.read_text().splitlines():
        expected, relative_path = line.split("  ", 1)
        path = ROOT / relative_path
        if not path.is_file():
            raise SystemExit(f"MISSING_OR_MISMATCH: {relative_path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"MISSING_OR_MISMATCH: {relative_path}")
        count += 1
    print(f"RELEASE_HASHES_PASS: {count} files")


if __name__ == "__main__":
    main()
