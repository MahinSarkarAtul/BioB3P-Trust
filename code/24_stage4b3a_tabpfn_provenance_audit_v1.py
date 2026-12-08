#!/usr/bin/env python3
"""
BioB3P-Trust — Stage 4B3A Static TabPFN Provenance Audit v1.0

Safety / reproducibility contract
---------------------------------
* NEVER unpickles or joblib.loads the released classifier artifact.
* Searches repository text/metadata for explicit TabPFN version evidence.
* Performs static byte-string and pickle-opcode inspection only.
* Records the currently installed TabPFN distribution version separately;
  this is NOT treated as historical evidence.
* Does not create/install a TabPFN environment and does not touch protected data.

The audit may legitimately end with historical_version_status=UNRESOLVED.
That is not a failure; it means future manuscript language must remain conservative.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import pickletools
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

EXPECTED_RELEASED_TRAIN_SHA = "7841ad9072783ba75390069099c66cca2d5f4d90e4b85a334e3f6654a2c77809"
TEXT_SUFFIXES = {".txt", ".md", ".rst", ".py", ".toml", ".ini", ".cfg", ".yaml", ".yml", ".json", ".lock"}
DEP_NAMES = {
    "requirements.txt", "requirements-dev.txt", "environment.yml", "environment.yaml",
    "pyproject.toml", "setup.py", "setup.cfg", "pipfile", "pipfile.lock", "poetry.lock",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def printable_strings(data: bytes, min_len: int = 4) -> list[str]:
    return [m.group().decode("ascii", errors="ignore") for m in re.finditer(rb"[ -~]{%d,}" % min_len, data)]


def pinned_version_candidates_from_text(text: str) -> list[str]:
    """Only explicit dependency-style pins count as historical version evidence."""
    patterns = [
        r"tabpfn\s*==\s*([0-9]+(?:\.[0-9A-Za-z_-]+)+)",
        r"['\"]tabpfn['\"]\s*:\s*['\"]==?([^'\"]+)['\"]",
    ]
    out = []
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.I):
            out.append(m.group(1).strip())
    return sorted(set(out))


def version_hints_from_text(text: str) -> list[str]:
    """Non-binding prose/binary hints; never sufficient by themselves to resolve history."""
    patterns = [
        r"tabpfn[-_/ ]v?([0-9]+(?:\.[0-9]+){1,3})",
        r"tabpfn\s*[~^<>]=?\s*([0-9]+(?:\.[0-9A-Za-z_-]+)+)",
    ]
    out = []
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.I):
            out.append(m.group(1).strip())
    return sorted(set(out))


def iter_text_files(repo: Path) -> Iterable[Path]:
    for p in repo.rglob("*"):
        if not p.is_file():
            continue
        if p.stat().st_size > 10 * 1024 * 1024:
            continue
        name = p.name.lower()
        if p.suffix.lower() in TEXT_SUFFIXES or name in DEP_NAMES or name.startswith("requirements"):
            yield p


def static_pickle_inspect(path: Path) -> dict:
    data = path.read_bytes()
    strings = printable_strings(data)
    interesting = []
    for s in strings:
        sl = s.lower()
        if any(k in sl for k in ("tabpfn", "priorlabs", "classifier", "sklearn", "torch", "version")):
            interesting.append(s[:500])
    interesting = list(dict.fromkeys(interesting))[:250]

    globals_seen = []
    parse_status = "not_attempted"
    parse_error = None
    try:
        # pickletools parses opcodes; it does not execute GLOBAL/REDUCE operations.
        for op, arg, pos in pickletools.genops(data):
            if op.name in {"GLOBAL", "STACK_GLOBAL"}:
                globals_seen.append({"opcode": op.name, "arg": None if arg is None else str(arg), "position": int(pos)})
            if len(globals_seen) >= 200:
                break
        parse_status = "parsed"
    except Exception as exc:
        parse_status = "unparsed_joblib_or_nonstandard_pickle"
        parse_error = f"{type(exc).__name__}: {exc}"

    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "static_ascii_hits": interesting,
        "pickle_opcode_status": parse_status,
        "pickle_opcode_error": parse_error,
        "global_opcodes": globals_seen,
        "unsafe_deserialization_performed": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--repo", type=Path, default=None, help="Override B3BPFN repository path")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    repo = (args.repo or (root / "external_repos" / "B3BPFN")).expanduser().resolve()
    out_dir = root / "audits" / "stage4b3a_tabpfn_provenance_v1"
    lock_path = root / "locks" / "stage4b3a_survivors_v1" / "STAGE4B3A_SURVIVOR_EXPERIMENT_LOCK_v1.0.json"

    if not lock_path.is_file():
        raise FileNotFoundError(f"Run Stage 4B3A survivor lock first: {lock_path}")
    lock = json.loads(lock_path.read_text())
    if lock.get("status") != "PASS":
        raise AssertionError("Stage 4B3A survivor lock is not PASS")
    if not repo.is_dir():
        raise FileNotFoundError(f"B3BPFN repository not found: {repo}")

    train = repo / "train_peptide_final.py"
    if not train.is_file():
        # Repository layouts differ; find exact basename.
        matches = list(repo.rglob("train_peptide_final.py"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Could not resolve unique train_peptide_final.py under {repo}")
        train = matches[0]
    train_sha = sha256_file(train)
    if train_sha != EXPECTED_RELEASED_TRAIN_SHA:
        raise AssertionError(f"Released train script hash changed: {train_sha}")

    text_hits = []
    explicit_versions = []
    for p in sorted(iter_text_files(repo)):
        try:
            text = p.read_text(errors="ignore")
        except Exception:
            continue
        if "tabpfn" not in text.lower():
            continue
        lines = text.splitlines()
        for i, line in enumerate(lines, start=1):
            if "tabpfn" in line.lower():
                text_hits.append({
                    "file": str(p.relative_to(repo)),
                    "line": i,
                    "text": line.strip()[:1000],
                })
        for v in pinned_version_candidates_from_text(text):
            explicit_versions.append({"file": str(p.relative_to(repo)), "version_expression": v, "evidence_type": "explicit_dependency_pin"})

    # Explicit source facts relevant to historical behavior.
    train_text = train.read_text(errors="ignore")
    constructor_matches = re.findall(r"TabPFNClassifier\s*\(([^)]*)\)", train_text, flags=re.S)
    import_matches = re.findall(r"(?:from\s+tabpfn\s+import\s+[^\n]+|import\s+tabpfn[^\n]*)", train_text, flags=re.I)

    artifacts = list(repo.rglob("tabpfn_classifier.pkl"))
    artifact_reports = [static_pickle_inspect(p) for p in artifacts]

    # Search binary static strings for version-like evidence but never infer a version from module layout alone.
    binary_version_hints = []
    for ar in artifact_reports:
        joined = "\n".join(ar["static_ascii_hits"])
        for v in version_hints_from_text(joined):
            binary_version_hints.append({"artifact": ar["path"], "version_expression": v, "evidence_type": "nonbinding_binary_hint"})

    # Current environment is context only, not historical evidence.
    try:
        current_dist = importlib.metadata.version("tabpfn")
    except importlib.metadata.PackageNotFoundError:
        current_dist = None

    version_evidence = explicit_versions
    unique_versions = sorted({x["version_expression"] for x in version_evidence})
    if len(unique_versions) == 1:
        historical_status = "EXPLICIT_VERSION_EVIDENCE_FOUND"
        historical_version = unique_versions[0]
    elif len(unique_versions) > 1:
        historical_status = "CONFLICTING_EXPLICIT_VERSION_EVIDENCE"
        historical_version = None
    else:
        historical_status = "UNRESOLVED"
        historical_version = None

    report = {
        "stage": "4B3A-TabPFN-Provenance",
        "version": "1.0",
        "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "repository": str(repo),
        "released_train_script": {
            "path": str(train),
            "sha256": train_sha,
            "expected_sha256": EXPECTED_RELEASED_TRAIN_SHA,
            "tabpfn_import_lines": import_matches,
            "classifier_constructor_arguments": [x.strip() for x in constructor_matches],
        },
        "textual_tabpfn_hits": text_hits,
        "explicit_version_evidence": version_evidence,
        "nonbinding_binary_version_hints": binary_version_hints,
        "historical_version_status": historical_status,
        "historical_version": historical_version,
        "classifier_artifacts": artifact_reports,
        "current_execution_environment_tabpfn_distribution": current_dist,
        "current_environment_is_historical_evidence": False,
        "unsafe_deserialization_performed": False,
        "interpretation_rule": (
            "If historical_version_status is UNRESOLVED, do not label a modern TabPFN run as an exact historical "
            "B3BPFN software reproduction. Keep a separate paper/repository-faithful recipe branch and a current controlled branch."
        ),
        "protected_test_loaded": False,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "TABPFN_PROVENANCE_AUDIT.json"
    atomic_json(out, report)
    sha = sha256_file(out)
    (out_dir / "SHA256SUMS.txt").write_text(f"{sha}  {out.name}\n")

    print("=" * 96)
    print("STAGE 4B3A STATIC TABPFN PROVENANCE AUDIT: PASS")
    print("=" * 96)
    print(f"Repository                : {repo}")
    print(f"Released train SHA256     : {train_sha}")
    print(f"Classifier artifacts      : {len(artifact_reports)}")
    print(f"Historical version status : {historical_status}")
    print(f"Historical version        : {historical_version or 'UNRESOLVED'}")
    print(f"Current env tabpfn dist   : {current_dist or 'not installed'} (NOT historical evidence)")
    print("Unsafe pickle load        : False")
    print("Protected test loaded     : False")
    print(f"Report                    : {out}")
    if historical_status == "UNRESOLVED":
        print("NOTE: This is an acceptable result. Do NOT guess a TabPFN version.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nSTAGE 4B3A STATIC TABPFN PROVENANCE AUDIT: FAIL", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
