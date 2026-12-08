#!/usr/bin/env python3
"""Verify the release's own byte-level manifest; no external inputs required."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]; n=0
for row in (root/'SHA256SUMS.txt').read_text().splitlines():
    expected,rel=row.split('  ',1);p=root/rel
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise SystemExit('MISSING_OR_MISMATCH: '+rel)
    n+=1
print(f'RELEASE_HASHES_PASS: {n} files')
