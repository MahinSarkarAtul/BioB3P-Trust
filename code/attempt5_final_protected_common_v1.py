#!/usr/bin/env python3
from __future__ import annotations

import hashlib, json, os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import attempt5_deployment_challenge_common_v1 as d

STAGE = "attempt5_final_preprotected_freeze_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"

FINAL_LOCK_REL = Path(
    "locks/attempt5_final_preprotected_freeze_v1/"
    "ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json"
)
FINAL_PREFLIGHT_REL = Path(
    "audits/attempt5_final_preprotected_freeze_v1/"
    "ATTEMPT5_FINAL_PREPROTECTED_PREFLIGHT_v1.0.json"
)

PROTECTED_DIR = Path("results/attempt5_protected_85x85_once_v1")
PROTECTED_MANIFEST_REL = PROTECTED_DIR / "PROTECTED_85X85_MANIFEST.csv"
PROTECTED_INTEGRITY_REL = PROTECTED_DIR / "PROTECTED_85X85_INTEGRITY_AUDIT.json"
PROTECTED_FUSION_REL = PROTECTED_DIR / "PROTECTED_85X85_FUSION2121_FLOAT32.npy"
PROTECTED_FEATURE_AUDIT_REL = PROTECTED_DIR / "PROTECTED_85X85_FEATURE_AUDIT.json"
PROTECTED_PRED_REL = PROTECTED_DIR / "PROTECTED_85X85_FROZEN_PREDICTIONS.csv"
PROTECTED_PRED_AUDIT_REL = PROTECTED_DIR / "PROTECTED_85X85_PREDICTION_AUDIT.json"
PROTECTED_METRICS_REL = PROTECTED_DIR / "PROTECTED_85X85_METRICS.json"
PROTECTED_BOOTSTRAP_REL = PROTECTED_DIR / "PROTECTED_85X85_BOOTSTRAP.csv"

TEST_POS_REL = Path("external_repos/B3BPFN/data/final_model_split/test_pos.fasta")
TEST_NEG_REL = Path("external_repos/B3BPFN/data/final_model_split/test_neg.fasta")
SPLIT_MANIFEST_REL = Path("external_repos/B3BPFN/data/final_model_split/split_manifest.csv")
TRAIN_POS_REL = Path("external_repos/B3BPFN/data/final_model_split/train_pos.fasta")
TRAIN_NEG_REL = Path("external_repos/B3BPFN/data/final_model_split/train_neg_pool.fasta")

EXPECTED_TEST_POS = 85
EXPECTED_TEST_NEG = 85
EXPECTED_TRAIN_POS = 341
EXPECTED_TRAIN_NEG = 6780
EXPECTED_THRESHOLD = 0.050780270248651505
EXPECTED_THRESHOLD_HEX = "0x1.9ffdf20000000p-5"
EXPECTED_DEPLOY_LOCK_SHA = "7c6134e8200e2b5734c1228cdaa05f2fd8f8c39e23c7aaa9c53d23d00662087b"
EXPECTED_V26_SHA = "0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a"
SEEDS = [101, 202, 303, 404, 505]

RUNNER_FILES = [
    "code/attempt5_final_protected_common_v1.py",
    "code/134_attempt5_protected_85x85_integrity_open_v1.py",
    "code/135_attempt5_build_protected_85x85_fusion2121_v1.py",
    "code/136_attempt5_predict_protected_85x85_once_v1.py",
    "code/137_attempt5_analyze_protected_85x85_v1.py",
    "code/138_pack_attempt5_protected_85x85_final_evidence_v1.sh",
]

class FinalError(RuntimeError):
    pass

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def canonical_hash(o: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            o, sort_keys=True, separators=(",", ":"),
            allow_nan=False, default=str
        ).encode()
    ).hexdigest()

def atomic_json(p: Path, o: Any):
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(o, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if p.exists():
        if p.read_text() == raw:
            return
        raise FinalError(f"Refusing to overwrite non-identical artifact: {p}")
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw)
    os.replace(tmp, p)

def atomic_csv(p: Path, df: pd.DataFrame):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, float_format="%.17g")
    if p.exists():
        if sha256_file(p) == sha256_file(tmp):
            tmp.unlink()
            return
        tmp.unlink()
        raise FinalError(f"Refusing to overwrite non-identical artifact: {p}")
    os.replace(tmp, p)

def read_json(p: Path) -> dict:
    return json.loads(p.read_text())

def require(p: Path, label="file") -> Path:
    if not p.is_file():
        raise FinalError(f"Missing {label}: {p}")
    return p

def verify_self_hash(obj: dict, key: str) -> str:
    if key not in obj:
        raise FinalError(f"Missing self-hash field {key}")
    expected = str(obj[key])
    cp = dict(obj)
    cp.pop(key)
    observed = canonical_hash(cp)
    if observed != expected:
        raise FinalError(
            f"Self-hash mismatch for {key}: expected={expected} observed={observed}"
        )
    return observed

def parse_fasta(path: Path, label: int, split: str) -> pd.DataFrame:
    from Bio import SeqIO
    rows = []
    for i, rec in enumerate(SeqIO.parse(str(path), "fasta")):
        seq = "".join(str(rec.seq).split()).upper()
        rows.append({
            "record_index": i,
            "record_id": str(rec.id),
            "record_header": str(rec.description),
            "canonical_sequence": seq,
            "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
            "length": len(seq),
            "label": int(label),
            "split": split,
            "source_file": str(path),
        })
    return pd.DataFrame(rows)

def load_final_lock(root: Path) -> dict:
    p = require(root / FINAL_LOCK_REL, "final preprotected lock")
    obj = read_json(p)
    verify_self_hash(obj, "lock_payload_sha256")
    for rel, wanted in obj["bound_artifact_sha256"].items():
        pp = require(root / rel, rel)
        got = sha256_file(pp)
        if got != wanted:
            raise FinalError(
                f"Final-lock artifact drift: {rel}\n"
                f"locked={wanted}\ncurrent={got}"
            )
    return obj

def assert_no_protected_result(root: Path):
    forbidden = [
        root / PROTECTED_MANIFEST_REL,
        root / PROTECTED_INTEGRITY_REL,
        root / PROTECTED_FUSION_REL,
        root / PROTECTED_FEATURE_AUDIT_REL,
        root / PROTECTED_PRED_REL,
        root / PROTECTED_PRED_AUDIT_REL,
        root / PROTECTED_METRICS_REL,
        root / PROTECTED_BOOTSTRAP_REL,
    ]
    existing = [str(p) for p in forbidden if p.exists()]
    if existing:
        raise FinalError(
            "Protected-stage output already exists before opening:\n"
            + "\n".join(existing)
        )

def deployment_contract(root: Path):
    dep_path = require(root / d.DEPLOY_LOCK_REL, "deployment lock")
    dep = read_json(dep_path)
    verify_self_hash(dep, "lock_payload_sha256")
    if dep["lock_payload_sha256"] != EXPECTED_DEPLOY_LOCK_SHA:
        raise FinalError("Deployment lock payload SHA drift")

    t = float(dep["deployment_decision_policy"]["threshold"])
    if t != EXPECTED_THRESHOLD or float(t).hex() != EXPECTED_THRESHOLD_HEX:
        raise FinalError(
            f"Deployment threshold drift: {t:.17g} / {float(t).hex()}"
        )

    bio, _, _, bundle = d.load_parent(root)
    env = bio.check_env()
    ck = bio.find_v26_checkpoint()
    if sha256_file(ck) != EXPECTED_V26_SHA:
        raise FinalError("TabPFN V2.6 checkpoint SHA drift")

    prep_aud_path = require(root / d.DEPLOY_PREP_AUDIT_REL, "deployment preprocessor audit")
    prep_aud = read_json(prep_aud_path)
    if prep_aud.get("status") != "PASS":
        raise FinalError("Deployment preprocessor audit is not PASS")
    if prep_aud.get("deployment_lock_payload_sha256") != dep["lock_payload_sha256"]:
        raise FinalError("Deployment preprocessor audit lock mismatch")

    prep_paths = []
    for seed in SEEDS:
        pp = require(d.preprocessor_path(root, seed), f"deployment preprocessor seed={seed}")
        d.load_preprocessor(pp)
        prep_paths.append(pp)

    return dep, bio, bundle, env, ck, prep_aud_path, prep_paths

def stable_ece(y, p, bins=10):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    details = []
    for i in range(bins):
        lo, hi = edges[i], edges[i+1]
        if i == bins - 1:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        n = int(m.sum())
        if n == 0:
            details.append({
                "bin": i, "lo": lo, "hi": hi, "n": 0,
                "mean_probability": None, "observed_rate": None
            })
            continue
        mp = float(p[m].mean())
        oy = float(y[m].mean())
        ece += (n / len(y)) * abs(mp - oy)
        details.append({
            "bin": i, "lo": lo, "hi": hi, "n": n,
            "mean_probability": mp, "observed_rate": oy
        })
    return float(ece), details


def self_test():
    assert EXPECTED_TEST_POS + EXPECTED_TEST_NEG == 170
    assert SEEDS == [101,202,303,404,505]
    assert float(EXPECTED_THRESHOLD).hex() == EXPECTED_THRESHOLD_HEX
    print("ATTEMPT5 FINAL PROTECTED COMMON SELF-TEST: PASS")

if __name__ == "__main__":
    self_test()
