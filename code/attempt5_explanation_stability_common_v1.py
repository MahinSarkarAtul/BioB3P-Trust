#!/usr/bin/env python3
from __future__ import annotations

import hashlib, json, math, os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

STAGE = "attempt5_explanation_stability_v1"
VERSION = "1.0.0"
ROOT_DEFAULT = Path.home() / "BioB3P_Trust"
SEEDS = [101, 202, 303, 404, 505]
FOLDS = [1, 2, 3, 4, 5]
EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_FUSION_DIM = 2121
SELECTED_K = 700
PERMUTATION_REPEATS = 3
BOOTSTRAP_REPLICATES = 5000
BASELINE_MAX_ABS_TOL = 2e-5
BASELINE_AUROC_TOL = 1e-8
EXPECTED_V26_SHA = "0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a"
EXPECTED_BIO_COMMON_SHA = "0b86bcd43662351cfa940f47ca1ffce6107239772d0b560e014ef49ef144d566"
EXPECTED_BIOFUSION_RUNNER_SHA = "b58ceee917a9944ee930482e1c2f4618dc9a4a33e75c7900b36c72c2aa286d37"
EXPECTED_BIOFUSION_LOCK_PAYLOAD = "f94a257cbeb5fa56c3bab3cd7b3dd33c2fe455bc4ba7c47ea7f9d0484c0dd94c"
EXPECTED_BIOFUSION_DECISION = "DO_NOT_PROMOTE_BIOFUSION700"
EXPECTED_CHALLENGE_DECISION = "CHALLENGE_STRESS_TEST_COMPLETE_NO_TUNING"

BIO_COMMON_REL = Path("code/attempt5_biofusion_common_v1_2.py")
BIOFUSION_RUNNER_REL = Path("code/65_attempt5_biofusion700_matched_v1_2_1.py")
BIOFUSION_LOCK_REL = Path("locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json")
BIOFUSION_AUDIT_REL = Path("audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json")
BIOFUSION_CANARY_REL = Path("audits/attempt5_biofusion700_v1_2/ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json")
BIOFUSION_RESULTS_REL = Path("results/attempt5_biofusion700_v1_2")

CHALLENGE_LOCK_REL = Path("locks/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_CHALLENGE_CORPUS_LOCK_v1.0.json")
CHALLENGE_ANALYSIS_AUDIT_REL = Path("audits/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_CPP_CHALLENGE_ANALYSIS_AUDIT.json")

LOCK_REL = Path(f"locks/{STAGE}/ATTEMPT5_EXPLANATION_STABILITY_LOCK_v1.0.json")
PREFLIGHT_AUDIT_REL = Path(f"audits/{STAGE}/ATTEMPT5_EXPLANATION_STABILITY_PREFLIGHT_AUDIT.json")
MI_AUDIT_REL = Path(f"audits/{STAGE}/ATTEMPT5_MI700_STABILITY_AUDIT.json")
PERM_AUDIT_REL = Path(f"audits/{STAGE}/ATTEMPT5_GROUP_PERMUTATION_AUDIT.json")
ANALYSIS_AUDIT_REL = Path(f"audits/{STAGE}/ATTEMPT5_EXPLANATION_STABILITY_ANALYSIS_AUDIT.json")
RESULT_DIR = Path(f"results/{STAGE}")
MI_DIR = RESULT_DIR / "mi700_stability"
PERM_DIR = RESULT_DIR / "group_permutation"
REPORT_DIR = Path(f"reports/{STAGE}")

# Frozen Fusion2121 construction order. These are representation families, not biological pathways.
GROUPS = [
    ("AAC", 0, 20),
    ("DPC", 20, 420),
    ("CTDC", 420, 459),
    ("CTDT", 459, 498),
    ("CTDD", 498, 693),
    ("PAAC", 693, 716),
    ("QSOrder", 716, 762),
    ("APAAC", 762, 788),
    ("GAAC", 788, 793),
    ("Moran", 793, 817),
    ("Geary", 817, 841),
    ("ESM2", 841, 2121),
]
GROUP_NAMES = [g[0] for g in GROUPS]

class StageError(RuntimeError):
    pass

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()

def canonical_hash(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode()).hexdigest()

def stable_seed(*parts: int) -> int:
    v = int(hashlib.sha256("|".join(map(str, map(int, parts))).encode()).hexdigest()[:8], 16)
    return v % 2_000_000_000 + 1

def index_hash(x) -> str:
    return sha256_text("\n".join(map(str, np.asarray(x, int).tolist())) + "\n")

def require(p: Path, label: str = "file") -> Path:
    if not p.is_file():
        raise FileNotFoundError(f"Missing {label}: {p}")
    return p

def read_json(p: Path) -> dict:
    return json.loads(require(p).read_text())

def verify_self_hash(obj: dict, key: str) -> str:
    stored = obj.get(key)
    body = dict(obj)
    body.pop(key, None)
    actual = canonical_hash(body)
    if stored != actual:
        raise StageError(f"Self-hash mismatch {key}: stored={stored} actual={actual}")
    return str(stored)

def atomic_json(p: Path, o: Any):
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(o, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    if p.exists():
        if p.read_text() == raw:
            return
        raise StageError(f"Refusing to overwrite non-identical evidence: {p}")
    t = p.with_name(p.name + f".tmp.{os.getpid()}")
    t.write_text(raw)
    os.replace(t, p)

def atomic_csv(p: Path, df: pd.DataFrame):
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = df.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    if p.exists():
        if p.read_text() == raw:
            return
        raise StageError(f"Refusing to overwrite non-identical evidence: {p}")
    t = p.with_name(p.name + f".tmp.{os.getpid()}")
    t.write_text(raw)
    os.replace(t, p)

def atomic_npz(p: Path, **arrays):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.stem + f".tmp.{os.getpid()}" + p.suffix)
    np.savez_compressed(t, **arrays)
    if p.exists():
        if sha256_file(p) == sha256_file(t):
            t.unlink()
            return
        t.unlink()
        raise StageError(f"Refusing to overwrite non-identical evidence: {p}")
    os.replace(t, p)

def replace_npz(p: Path, **arrays):
    """Mutable checkpoint write; final evidence is separately hash-bound and immutable."""
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.stem + f".tmp.{os.getpid()}" + p.suffix)
    np.savez_compressed(t, **arrays)
    os.replace(t, p)

def group_for_index(i: int) -> str:
    i = int(i)
    for name, lo, hi in GROUPS:
        if lo <= i < hi:
            return name
    raise StageError(f"Fusion index outside group contract: {i}")

def group_positions(selected: np.ndarray, group_name: str) -> np.ndarray:
    selected = np.asarray(selected, int)
    hit = [j for j, i in enumerate(selected.tolist()) if group_for_index(i) == group_name]
    return np.asarray(hit, dtype=np.int64)

def validate_group_contract():
    if GROUPS[0][1] != 0 or GROUPS[-1][2] != EXPECTED_FUSION_DIM:
        raise StageError("Group contract endpoints invalid")
    cursor = 0
    for name, lo, hi in GROUPS:
        if lo != cursor or hi <= lo:
            raise StageError(f"Noncontiguous group contract at {name}")
        cursor = hi
    if cursor != EXPECTED_FUSION_DIM:
        raise StageError("Group contract does not span Fusion2121")
    if sum(hi - lo for _, lo, hi in GROUPS) != EXPECTED_FUSION_DIM:
        raise StageError("Group sizes do not sum to 2121")

def fold_final_paths(root: Path, seed: int, fold: int):
    d = root / BIOFUSION_RESULTS_REL / f"checkpoints/seed_{seed:04d}/fold_{fold:02d}"
    return require(d / "FOLD_FINAL.json", "BioFusion fold JSON"), require(d / "FOLD_FINAL.npz", "BioFusion fold NPZ")

def load_parent(root: Path):
    import attempt5_biofusion_common_v1_2 as bio
    validate_group_contract()
    if sha256_file(require(root / BIO_COMMON_REL)) != EXPECTED_BIO_COMMON_SHA:
        raise StageError("BioFusion common hash drift")
    if sha256_file(require(root / BIOFUSION_RUNNER_REL)) != EXPECTED_BIOFUSION_RUNNER_SHA:
        raise StageError("BioFusion runner hash drift")
    lock = read_json(root / BIOFUSION_LOCK_REL)
    if verify_self_hash(lock, "lock_payload_sha256") != EXPECTED_BIOFUSION_LOCK_PAYLOAD:
        raise StageError("BioFusion lock payload drift")
    aud = read_json(root / BIOFUSION_AUDIT_REL)
    if aud.get("status") != "PASS" or aud.get("decision") != EXPECTED_BIOFUSION_DECISION:
        raise StageError("BioFusion audit drift")
    can = read_json(root / BIOFUSION_CANARY_REL)
    if can.get("status") != "PASS" or can.get("reproducibility_gate_pass") is not True:
        raise StageError("TabPFN row-order canary not PASS")
    chal_lock = read_json(root / CHALLENGE_LOCK_REL)
    verify_self_hash(chal_lock, "lock_payload_sha256")
    chal_aud = read_json(root / CHALLENGE_ANALYSIS_AUDIT_REL)
    if chal_aud.get("status") != "PASS" or chal_aud.get("scientific_decision") != EXPECTED_CHALLENGE_DECISION:
        raise StageError("Challenge scientific closure drift")
    if chal_aud.get("challenge_tuning_performed") is not False or chal_aud.get("protected_benchmark_accessed") is not False:
        raise StageError("Challenge closure guardrail drift")
    bundle = bio.load_data(root, True)
    if len(bundle.y) != EXPECTED_ROWS or int(bundle.y.sum()) != EXPECTED_POS:
        raise StageError("Development dataset cardinality drift")
    return bio, lock, aud, bundle, chal_lock, chal_aud

def load_fold_evidence(root: Path, seed: int, fold: int):
    js, npz = fold_final_paths(root, seed, fold)
    jo = read_json(js)
    if jo.get("status") != "PASS" or int(jo.get("seed", -1)) != int(seed) or int(jo.get("outer_fold", -1)) != int(fold):
        raise StageError(f"Invalid BioFusion fold final {seed}/{fold}")
    if jo.get("final_npz_sha256") != sha256_file(npz):
        raise StageError(f"BioFusion fold NPZ hash mismatch {seed}/{fold}")
    sel = np.asarray(jo.get("M0_selected_fusion_indices", []), dtype=np.int64)
    if sel.shape != (SELECTED_K,) or len(np.unique(sel)) != SELECTED_K or np.any((sel < 0) | (sel >= EXPECTED_FUSION_DIM)):
        raise StageError(f"Invalid M0 selected indices {seed}/{fold}")
    with np.load(npz, allow_pickle=False) as z:
        idx = np.asarray(z["row_index"], int)
        yy = np.asarray(z["label"], np.int8)
        pp = np.asarray(z["m0_probability"], float)
    if len(idx) != len(yy) or len(idx) != len(pp) or not np.isfinite(pp).all():
        raise StageError(f"Invalid M0 fold arrays {seed}/{fold}")
    return jo, js, npz, sel, idx, yy, pp

def collect_fold_hashes(root: Path) -> dict:
    out = {}
    for seed in SEEDS:
        for fold in FOLDS:
            _, js, npz, *_ = load_fold_evidence(root, seed, fold)
            out[str(js.relative_to(root))] = sha256_file(js)
            out[str(npz.relative_to(root))] = sha256_file(npz)
    return out

def verify_lock_artifacts(root: Path, lock: dict):
    verify_self_hash(lock, "lock_payload_sha256")
    for rel, expected in lock.get("artifact_sha256", {}).items():
        p = require(root / rel, rel)
        actual = sha256_file(p)
        if actual != expected:
            raise StageError(f"Explanation-lock artifact drift: {rel}\nexpected={expected}\nactual={actual}")

def auc_ap(y, p):
    y = np.asarray(y, np.int8)
    p = np.asarray(p, float)
    if set(np.unique(y)) != {0, 1} or not np.isfinite(p).all():
        raise StageError("Invalid metric arrays")
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))

def configure_plot():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "axes.labelsize": 14,
        "axes.labelweight": "bold",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def bold_ticks(ax):
    for x in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        x.set_fontweight("bold")

def save_fig(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")

def self_test():
    validate_group_contract()
    assert group_for_index(0) == "AAC"
    assert group_for_index(840) == "Geary"
    assert group_for_index(841) == "ESM2"
    assert group_for_index(2120) == "ESM2"
    s = np.array([0, 19, 20, 419, 420, 840, 841, 2120], int)
    assert group_positions(s, "AAC").tolist() == [0, 1]
    assert group_positions(s, "ESM2").tolist() == [6, 7]
    y = np.array([0, 0, 1, 1], np.int8)
    p = np.array([.1, .2, .7, .9])
    au, ap = auc_ap(y, p)
    assert math.isclose(au, 1.0) and math.isclose(ap, 1.0)
    print("ATTEMPT5 EXPLANATION/STABILITY COMMON SELF-TEST: PASS")
    print("Fusion2121 group contract : PASS (12 groups / 2121 dimensions)")
    print("Primary reliance metric   : ΔAUROC = baseline - group-permuted")
    print("Protected benchmark       : NOT ACCESSED")

if __name__ == "__main__":
    self_test()
