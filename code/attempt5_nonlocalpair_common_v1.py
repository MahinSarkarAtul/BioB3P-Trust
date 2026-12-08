#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import attempt5_biofusion_common_v1_2 as bio

STAGE = "attempt5_nonlocalpair_final_gate_v1"
VERSION = "1.0.0"

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}
PAIR_NAMES = [a + b for a in AA20 for b in AA20]

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
EXPECTED_DATASET_SIGNATURE = bio.EXPECTED_DATASET_SIGNATURE
EXPECTED_FUSION_DIM = 2121
CKSAAP_GAPS = (1, 2, 3)
CKSAAP_DIM = 1200
ASDC_DIM = 400
FINAL_DIM = 700
TARGET_PRIOR = 0.50

SCREEN_SEEDS = [101, 202, 303]
CONFIRM_SEEDS = [404, 505]
ALL_SEEDS = [101, 202, 303, 404, 505]
N_OUTER = 5
N_INNER = 3

BRANCHES = ("G1_CKSAAP123", "G2_CKSAAP123_ASDC")
PRIMARY_REFERENCE = "G0_MATCHED_T4"
HIST_REFERENCE = "HIST_T4_D1"

# Exact uploaded parent implementations inspected before this stage was written.
EXPECTED_PARENT_CODE_SHA256 = {
    "code/40_attempt5_lock_t4_target_prior_v1.py":
        "17c33420d54494f5412956ee1e7553e910549f55327bd626968573b18827bfa4",
    "code/41_attempt5_t4_target_prior_decision_audit_v1.py":
        "afaa0d4a0a7075fef0e8ab19dc88e7013b6af16d15e6f19f45509beeda8a2fa5",
    "code/63_attempt5_lock_biofusion700_v1_2.py":
        "870ab33416e346d96a3db1e2529c13d06f13d48454ceb3961a8be2962e4faef1",
    "code/65_attempt5_biofusion700_matched_v1_2_1.py":
        "b58ceee917a9944ee930482e1c2f4618dc9a4a33e75c7900b36c72c2aa286d37",
    "code/attempt5_biofusion_common_v1_2.py":
        "0b86bcd43662351cfa940f47ca1ffce6107239772d0b560e014ef49ef144d566",
}

CACHE_REL = Path("cache/attempt5_nonlocalpair_final_gate_v1")
CKSAAP_REL = CACHE_REL / "CKSAAP_K1_K3_1200_FLOAT64.npy"
CKSAAP_NAMES_REL = CACHE_REL / "CKSAAP_K1_K3_FEATURE_NAMES.json"
ASDC_REL = CACHE_REL / "ASDC_400_FLOAT64.npy"
ASDC_NAMES_REL = CACHE_REL / "ASDC_400_FEATURE_NAMES.json"
CACHE_AUDIT_REL = CACHE_REL / "ATTEMPT5_NONLOCALPAIR_CACHE_AUDIT.json"

LOCK_REL = Path(
    "locks/attempt5_nonlocalpair_final_gate_v1/"
    "ATTEMPT5_NONLOCALPAIR_FINAL_GATE_LOCK_v1.0.json"
)
RESULT_REL = Path("results/attempt5_nonlocalpair_final_gate_v1")
AUDIT_REL = Path("audits/attempt5_nonlocalpair_final_gate_v1")
REPORT_REL = Path("reports/attempt5_nonlocalpair_final_gate_v1")

BIOFUSION_LOCK_REL = Path(
    "locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json"
)
BIOFUSION_AUDIT_REL = Path(
    "audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json"
)
BIOFUSION_AMENDMENT_REL = Path(
    "locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_TECHNICAL_AMENDMENT_v1.2.1.json"
)
BIOFUSION_CANARY_REL = Path(
    "audits/attempt5_biofusion700_v1_2/ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json"
)
BIOFUSION_RESULT_REL = Path("results/attempt5_biofusion700_v1_2")

SCREEN_AUDIT_REL = AUDIT_REL / "ATTEMPT5_NONLOCALPAIR_SCREEN_AUDIT.json"
CONFIRM_AUDIT_REL = AUDIT_REL / "ATTEMPT5_NONLOCALPAIR_CONFIRM_AUDIT.json"

SCREEN_GATE = {
    "mean_target_mcc_delta_strictly_positive": True,
    "minimum_fold_wins_out_of_15": 9,
    "minimum_seed_wins_out_of_3": 2,
    "minimum_mean_auroc_delta": -0.002,
    "minimum_mean_target_auprc_delta": -0.002,
    "require_positive_mean_delta_in_auroc_or_target_auprc": True,
    "minimum_mean_sensitivity_delta": -0.020,
    "must_pass_vs": [PRIMARY_REFERENCE, HIST_REFERENCE],
    "winner_rule": (
        "among candidates passing every gate versus both references, choose the larger "
        "mean target-MCC delta versus G0_MATCHED_T4; exact tie -> G1_CKSAAP123"
    ),
    "pass_action": "PROMOTE_ONE_NONLOCALPAIR_CANDIDATE_TO_404_505_CONFIRMATION",
    "fail_action": "DO_NOT_PROMOTE_NONLOCALPAIR",
}

FINAL_GATE = {
    "mean_target_mcc_delta_strictly_positive": True,
    "minimum_fold_wins_out_of_25": 15,
    "minimum_seed_wins_out_of_5": 4,
    "minimum_mean_auroc_delta": -0.002,
    "minimum_mean_target_auprc_delta": -0.002,
    "require_positive_mean_delta_in_auroc_or_target_auprc": True,
    "minimum_mean_sensitivity_delta": -0.020,
    "must_pass_vs": [PRIMARY_REFERENCE, HIST_REFERENCE],
    "pass_action": "PROMOTE_CONFIRMED_NONLOCALPAIR_ANCHOR",
    "fail_action": "DO_NOT_PROMOTE_NONLOCALPAIR",
}

SCIENTIFIC_SPEC = {
    "G0_MATCHED_T4": {
        "role": "matched current-environment reference reused from completed BioFusion M0",
        "representation": "Fusion2121",
        "pipeline": "zero-impute -> VarianceThreshold(0) -> StandardScaler -> train-only MI top700 -> TabPFN V2.6",
        "dimension": 700,
        "new_training_in_this_stage": False,
    },
    "HIST_T4_D1": {
        "role": "immutable historical T4+D1 reference",
        "new_training_in_this_stage": False,
    },
    "G1_CKSAAP123": {
        "representation": "Fusion2121 + CKSAAP(k=1,2,3)",
        "raw_dimension": 2121 + 1200,
        "pipeline": "zero-impute -> VarianceThreshold(0) -> StandardScaler -> train-only MI top700 -> TabPFN V2.6",
        "dimension": 700,
    },
    "G2_CKSAAP123_ASDC": {
        "representation": "Fusion2121 + CKSAAP(k=1,2,3) + ASDC400",
        "raw_dimension": 2121 + 1200 + 400,
        "pipeline": "zero-impute -> VarianceThreshold(0) -> StandardScaler -> train-only MI top700 -> TabPFN V2.6",
        "dimension": 700,
    },
    "descriptor_definitions": {
        "CKSAAP": (
            "ordered amino-acid pair frequencies for exactly k intervening residues; "
            "k in {1,2,3}; k=0 deliberately excluded because DPC400 already covers adjacent pairs"
        ),
        "ASDC": (
            "400 ordered residue-pair frequencies pooled over all sequence separations, "
            "equivalently count all i<j ordered-by-sequence residue pairs and normalize by L*(L-1)/2"
        ),
    },
    "screen": "seeds 101,202,303; 5 outer folds each; both G1 and G2",
    "confirmation": "seeds 404,505 only; selected screen winner only",
    "inner_split": "StratifiedKFold(3, shuffle=True, random_state=seed+outer_fold*10000+17)",
    "outer_split": "StratifiedKFold(5, shuffle=True, random_state=seed)",
    "target_prior": 0.50,
    "threshold": (
        "branch-specific outer-training inner-OOF only; exact observed-score boundaries "
        "plus >max all-negative sentinel; maximize target-prior MCC"
    ),
    "row_policy": (
        "same deterministic mixed training-row order and same seed lineage as BioFusion M0 "
        "for every matched TabPFN fit"
    ),
}

class GateError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    return bio.sha256_file(path)


def canonical_hash(obj: Any) -> str:
    return bio.canonical_hash(obj)


def index_hash(x) -> str:
    return bio.index_hash(x)


def require_file(path: Path, label: str = "file") -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def read_json(path: Path) -> dict:
    return json.loads(require_file(path).read_text(encoding="utf-8"))


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == raw:
            return
        raise GateError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = df.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    if path.exists():
        if path.read_text(encoding="utf-8") == raw:
            return
        raise GateError(f"Refusing to overwrite non-identical evidence: {path}")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, path)


def verify_parent_sources(root: Path) -> dict[str, str]:
    out = {}
    for rel, wanted in EXPECTED_PARENT_CODE_SHA256.items():
        p = require_file(root / rel, rel)
        actual = sha256_file(p)
        if actual != wanted:
            raise GateError(
                f"Authoritative parent code drift: {rel}\nexpected={wanted}\nactual={actual}"
            )
        out[rel] = actual
    return out


def verify_canonical_lock(path: Path) -> dict:
    obj = read_json(path)
    stored = obj.get("lock_payload_sha256")
    if stored is None:
        stored = obj.get("execution_lock_sha256")
        field = "execution_lock_sha256"
    else:
        field = "lock_payload_sha256"
    body = dict(obj)
    body.pop(field, None)
    if stored != canonical_hash(body):
        raise GateError(f"Canonical lock self-integrity failed: {path}")
    return obj


def encode_cksaap(sequence: str, gaps: Iterable[int] = CKSAAP_GAPS) -> np.ndarray:
    seq = str(sequence).strip().upper()
    bad = sorted(set(seq) - set(AA20))
    if bad:
        raise GateError(f"CKSAAP received noncanonical residues: {bad}")
    n = len(seq)
    blocks = []
    for k in gaps:
        k = int(k)
        distance = k + 1
        denom = n - distance
        if denom <= 0:
            raise GateError(f"Sequence length {n} cannot support CKSAAP k={k}")
        x = np.zeros(400, dtype=np.float64)
        for i in range(denom):
            a = AA_INDEX[seq[i]]
            b = AA_INDEX[seq[i + distance]]
            x[a * 20 + b] += 1.0
        x /= float(denom)
        blocks.append(x)
    return np.concatenate(blocks)


def encode_asdc(sequence: str) -> np.ndarray:
    seq = str(sequence).strip().upper()
    bad = sorted(set(seq) - set(AA20))
    if bad:
        raise GateError(f"ASDC received noncanonical residues: {bad}")
    n = len(seq)
    denom = n * (n - 1) // 2
    if denom <= 0:
        raise GateError("ASDC requires sequence length >= 2")
    x = np.zeros(400, dtype=np.float64)
    # Pool all ordered-by-sequence residue pairs across every separation.
    for i in range(n - 1):
        a = AA_INDEX[seq[i]]
        for j in range(i + 1, n):
            b = AA_INDEX[seq[j]]
            x[a * 20 + b] += 1.0
    x /= float(denom)
    return x


def cksaap_feature_names() -> list[str]:
    return [f"CKSAAP_k{k}_{pair}" for k in CKSAAP_GAPS for pair in PAIR_NAMES]


def asdc_feature_names() -> list[str]:
    return [f"ASDC_{pair}" for pair in PAIR_NAMES]


def descriptor_self_test() -> None:
    x = encode_cksaap("ACDEG")
    assert x.shape == (1200,)
    assert np.allclose([x[:400].sum(), x[400:800].sum(), x[800:].sum()], 1.0)
    # k=1 pairs: A-D, C-E, D-G
    assert math.isclose(x[AA_INDEX["A"] * 20 + AA_INDEX["D"]], 1 / 3)
    # k=3 pair: A-G
    k3 = x[800:]
    assert math.isclose(k3[AA_INDEX["A"] * 20 + AA_INDEX["G"]], 1.0)
    y = encode_asdc("ACDEG")
    assert y.shape == (400,)
    assert math.isclose(float(y.sum()), 1.0, abs_tol=1e-15)
    z = encode_asdc("AAAAA")
    assert math.isclose(z[AA_INDEX["A"] * 20 + AA_INDEX["A"]], 1.0)
    w = encode_cksaap("AAAAA")
    assert np.allclose(
        [w[AA_INDEX["A"] * 20 + AA_INDEX["A"]],
         w[400 + AA_INDEX["A"] * 20 + AA_INDEX["A"]],
         w[800 + AA_INDEX["A"] * 20 + AA_INDEX["A"]]],
        1.0,
    )


@dataclass
class StageBundle:
    base: Any
    cksaap: np.ndarray
    asdc: np.ndarray
    cksaap_names: list[str]
    asdc_names: list[str]
    cache_hashes: dict[str, str]


def load_cache(root: Path, base=None) -> StageBundle:
    if base is None:
        base = bio.load_data(root, True)
    audit = read_json(root / CACHE_AUDIT_REL)
    if audit.get("status") != "PASS":
        raise GateError("NonLocalPair cache audit is not PASS")
    if audit.get("label_used_for_feature_generation") is not False:
        raise GateError("Descriptor cache was not declared label-blind")
    if audit.get("protected_benchmark_accessed") is not False:
        raise GateError("Descriptor cache provenance guard failed")
    if audit.get("dataset_signature_sha256") != EXPECTED_DATASET_SIGNATURE:
        raise GateError("Descriptor cache dataset signature drift")
    ck_p = require_file(root / CKSAAP_REL, "CKSAAP cache")
    as_p = require_file(root / ASDC_REL, "ASDC cache")
    ckn_p = require_file(root / CKSAAP_NAMES_REL, "CKSAAP names")
    asn_p = require_file(root / ASDC_NAMES_REL, "ASDC names")
    hashes = {
        str(CKSAAP_REL): sha256_file(ck_p),
        str(ASDC_REL): sha256_file(as_p),
        str(CKSAAP_NAMES_REL): sha256_file(ckn_p),
        str(ASDC_NAMES_REL): sha256_file(asn_p),
        str(CACHE_AUDIT_REL): sha256_file(root / CACHE_AUDIT_REL),
    }
    for rel, actual in hashes.items():
        expected = audit.get("artifact_sha256", {}).get(rel)
        if expected is not None and expected != actual:
            raise GateError(f"Descriptor cache hash drift: {rel}")
    ck = np.load(ck_p, mmap_mode="r", allow_pickle=False)
    ad = np.load(as_p, mmap_mode="r", allow_pickle=False)
    if ck.shape != (EXPECTED_ROWS, CKSAAP_DIM):
        raise GateError(f"CKSAAP shape drift: {ck.shape}")
    if ad.shape != (EXPECTED_ROWS, ASDC_DIM):
        raise GateError(f"ASDC shape drift: {ad.shape}")
    if not np.isfinite(ck).all() or not np.isfinite(ad).all():
        raise GateError("NonLocalPair cache contains non-finite values")
    ckn = read_json(ckn_p).get("feature_names")
    adn = read_json(asn_p).get("feature_names")
    if ckn != cksaap_feature_names() or adn != asdc_feature_names():
        raise GateError("Descriptor feature-name contract drift")
    return StageBundle(base, ck, ad, ckn, adn, hashes)


def candidate_matrix(stage: StageBundle, rows: np.ndarray, branch: str) -> tuple[np.ndarray, list[str]]:
    rows = np.asarray(rows, dtype=np.int64)
    f = np.asarray(stage.base.X_fusion[rows], dtype=np.float64)
    ck = np.asarray(stage.cksaap[rows], dtype=np.float64)
    if branch == "G1_CKSAAP123":
        x = np.hstack([f, ck])
        names = list(stage.base.fusion_names) + stage.cksaap_names
    elif branch == "G2_CKSAAP123_ASDC":
        ad = np.asarray(stage.asdc[rows], dtype=np.float64)
        x = np.hstack([f, ck, ad])
        names = list(stage.base.fusion_names) + stage.cksaap_names + stage.asdc_names
    else:
        raise GateError(f"Unknown candidate branch: {branch}")
    expected = SCIENTIFIC_SPEC[branch]["raw_dimension"]
    if x.shape != (len(rows), expected) or len(names) != expected:
        raise GateError(f"Candidate matrix dimension failure for {branch}: {x.shape}, names={len(names)}")
    return x, names


def candidate_view(
    stage: StageBundle,
    train_rows: np.ndarray,
    y_train: np.ndarray,
    val_rows: np.ndarray,
    branch: str,
    mi_seed: int,
):
    xtr, names = candidate_matrix(stage, train_rows, branch)
    xva, names2 = candidate_matrix(stage, val_rows, branch)
    if names2 != names:
        raise GateError("Candidate feature-name mismatch")
    return bio.fusion_view(xtr, y_train, xva, names, mi_seed, FINAL_DIM)


def make_outer_splits(y: np.ndarray, seeds: Iterable[int]) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    out = {}
    for seed in seeds:
        skf = StratifiedKFold(N_OUTER, shuffle=True, random_state=int(seed))
        for fold, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y), 1):
            out[(int(seed), int(fold))] = (tr.astype(np.int64), va.astype(np.int64))
    return out


def biofusion_fold_paths(root: Path, seed: int, fold: int) -> tuple[Path, Path]:
    d = root / BIOFUSION_RESULT_REL / "checkpoints" / f"seed_{seed:04d}" / f"fold_{fold:02d}"
    return d / "FOLD_FINAL.npz", d / "FOLD_FINAL.json"


def load_anchor_fold(root: Path, seed: int, fold: int, va: np.ndarray, y: np.ndarray) -> dict:
    npz_p, js_p = biofusion_fold_paths(root, seed, fold)
    meta = read_json(js_p)
    if meta.get("status") != "PASS":
        raise GateError(f"BioFusion parent fold not PASS seed={seed} fold={fold}")
    if meta.get("protected_benchmark_accessed") is not False:
        raise GateError("BioFusion parent provenance guard failed")
    if meta.get("final_npz_sha256") != sha256_file(npz_p):
        raise GateError(f"BioFusion parent fold NPZ hash mismatch seed={seed} fold={fold}")
    with np.load(npz_p, allow_pickle=False) as z:
        rid = np.asarray(z["row_index"], dtype=np.int64)
        yy = np.asarray(z["label"], dtype=np.int8)
        hist = np.asarray(z["hist_probability"], dtype=float)
        g0 = np.asarray(z["m0_probability"], dtype=float)
    if not np.array_equal(rid, va) or not np.array_equal(yy, y[va]):
        raise GateError(f"BioFusion parent fold row/label mismatch seed={seed} fold={fold}")
    hist_t = float(meta["metrics"]["HIST"]["threshold"])
    g0_t = float(meta["metrics"]["M0"]["threshold"])
    hm = bio.metrics(y[va], hist, hist_t)
    gm = bio.metrics(y[va], g0, g0_t)
    for key in ("target_mcc", "auroc", "target_auprc", "sensitivity", "specificity"):
        if not math.isclose(float(hm[key]), float(meta["metrics"]["HIST"][key]), rel_tol=0, abs_tol=1e-10):
            raise GateError(f"Historical parent metric drift {key} seed={seed} fold={fold}")
        if not math.isclose(float(gm[key]), float(meta["metrics"]["M0"][key]), rel_tol=0, abs_tol=1e-10):
            raise GateError(f"G0 parent metric drift {key} seed={seed} fold={fold}")
    return {
        "HIST_probability": hist,
        "G0_probability": g0,
        "HIST_metrics": hm,
        "G0_metrics": gm,
        "HIST_threshold": hist_t,
        "G0_threshold": g0_t,
        "parent_npz_sha256": sha256_file(npz_p),
        "parent_json_sha256": sha256_file(js_p),
    }


def verify_biofusion_parent(root: Path) -> dict:
    lock = verify_canonical_lock(root / BIOFUSION_LOCK_REL)
    if lock.get("status") != "LOCKED":
        raise GateError("BioFusion v1.2 lock is not LOCKED")

    amendment = read_json(root / BIOFUSION_AMENDMENT_REL)
    ah = amendment.get("amendment_payload_sha256")
    ab = dict(amendment)
    ab.pop("amendment_payload_sha256", None)
    if ah != canonical_hash(ab):
        raise GateError("BioFusion v1.2.1 technical amendment self-integrity failed")
    if amendment.get("scientific_lock_payload_sha256") != lock.get("lock_payload_sha256"):
        raise GateError("BioFusion technical amendment is bound to another scientific lock")
    if amendment.get("scientific_change") is not False:
        raise GateError("BioFusion technical amendment unexpectedly declares a scientific change")
    if amendment.get("new_runner_sha256") != EXPECTED_PARENT_CODE_SHA256[
        "code/65_attempt5_biofusion700_matched_v1_2_1.py"
    ]:
        raise GateError("BioFusion technical amendment does not bind the inspected v1.2.1 runner")

    canary = read_json(root / BIOFUSION_CANARY_REL)
    if canary.get("status") != "PASS" or canary.get("reproducibility_gate_pass") is not True:
        raise GateError("BioFusion TabPFN row-order canary is not a clean PASS")

    audit = read_json(root / BIOFUSION_AUDIT_REL)
    if audit.get("status") != "PASS":
        raise GateError("BioFusion v1.2 audit is not PASS")
    if audit.get("protected_benchmark_accessed") is not False:
        raise GateError("BioFusion parent protected-benchmark guard failed")
    if int(audit.get("fold_evaluations", -1)) != 25 or int(audit.get("seed_evaluations", -1)) != 5:
        raise GateError("BioFusion parent does not contain complete 25-fold evidence")
    return {
        "lock_payload_sha256": lock.get("lock_payload_sha256"),
        "lock_file_sha256": sha256_file(root / BIOFUSION_LOCK_REL),
        "amendment_payload_sha256": ah,
        "amendment_file_sha256": sha256_file(root / BIOFUSION_AMENDMENT_REL),
        "canary_file_sha256": sha256_file(root / BIOFUSION_CANARY_REL),
        "audit_file_sha256": sha256_file(root / BIOFUSION_AUDIT_REL),
        "decision": audit.get("decision"),
    }


def branch_family(feature_name: str, fusion_index: int | None = None) -> str:
    n = str(feature_name)
    if n.startswith("CKSAAP_"):
        return "CKSAAP"
    if n.startswith("ASDC_"):
        return "ASDC"
    if fusion_index is not None and fusion_index >= 841:
        return "ESM2"
    # RichRep family prefix is before first underscore in the authoritative names.
    p = n.split("_", 1)[0]
    if p in {"AAC", "DPC", "CTDC", "CTDT", "CTDD", "PAAC", "QSOrder", "APAAC", "GAAC", "Moran", "Geary"}:
        return p
    return "RichRep"


def gate_from_fold_table(
    fold_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    candidate: str,
    reference: str,
    screen: bool,
) -> dict:
    d = fold_df[f"{candidate}_target_mcc"] - fold_df[f"{reference}_target_mcc"]
    wins = int((d > 0).sum())
    sw = int((seed_df[f"{candidate}_target_mcc"] > seed_df[f"{reference}_target_mcc"]).sum())
    au = float((fold_df[f"{candidate}_auroc"] - fold_df[f"{reference}_auroc"]).mean())
    ap = float((fold_df[f"{candidate}_target_auprc"] - fold_df[f"{reference}_target_auprc"]).mean())
    se = float((fold_df[f"{candidate}_sensitivity"] - fold_df[f"{reference}_sensitivity"]).mean())
    g = {
        "candidate": candidate,
        "reference": reference,
        "mean_target_mcc_delta": float(d.mean()),
        "fold_wins": wins,
        "seed_wins": sw,
        "mean_auroc_delta": au,
        "mean_target_auprc_delta": ap,
        "mean_sensitivity_delta": se,
    }
    if screen:
        g["pass"] = bool(
            g["mean_target_mcc_delta"] > 0
            and wins >= SCREEN_GATE["minimum_fold_wins_out_of_15"]
            and sw >= SCREEN_GATE["minimum_seed_wins_out_of_3"]
            and au >= SCREEN_GATE["minimum_mean_auroc_delta"]
            and ap >= SCREEN_GATE["minimum_mean_target_auprc_delta"]
            and (au > 0 or ap > 0)
            and se >= SCREEN_GATE["minimum_mean_sensitivity_delta"]
        )
    else:
        g["pass"] = bool(
            g["mean_target_mcc_delta"] > 0
            and wins >= FINAL_GATE["minimum_fold_wins_out_of_25"]
            and sw >= FINAL_GATE["minimum_seed_wins_out_of_5"]
            and au >= FINAL_GATE["minimum_mean_auroc_delta"]
            and ap >= FINAL_GATE["minimum_mean_target_auprc_delta"]
            and (au > 0 or ap > 0)
            and se >= FINAL_GATE["minimum_mean_sensitivity_delta"]
        )
    return g


def seed_summary_from_predictions(pred: pd.DataFrame, branches: list[str]) -> pd.DataFrame:
    rows = []
    for seed, g in pred.groupby("seed", sort=True):
        y = g["label"].to_numpy(np.int8)
        rec = {"seed": int(seed)}
        for br in branches:
            p = g[f"{br}_probability"].to_numpy(float)
            predv = g[f"{br}_prediction"].to_numpy(np.int8)
            tn, fp, fn, tp = confusion_matrix(y, predv, labels=[0, 1]).ravel()
            se = tp / (tp + fn)
            sp = tn / (tn + fp)
            rec[f"{br}_target_mcc"] = bio.target_mcc(se, sp, TARGET_PRIOR)
            rec[f"{br}_auroc"] = float(roc_auc_score(y, p))
            rec[f"{br}_target_auprc"] = bio.target_ap(y, p, TARGET_PRIOR)
            rec[f"{br}_sensitivity"] = float(se)
            rec[f"{br}_specificity"] = float(sp)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


def current_core_versions() -> dict:
    return bio.check_env()


def load_stage_lock(root: Path) -> dict:
    lock = verify_canonical_lock(root / LOCK_REL)
    if lock.get("status") != "LOCKED_BEFORE_NONLOCALPAIR_RESULTS":
        raise GateError("Unexpected NonLocalPair lock status")
    if lock.get("protected_benchmark_accessed") is not False:
        raise GateError("NonLocalPair lock provenance guard failed")
    for rel, wanted in lock.get("code_sha256", {}).items():
        p = require_file(root / rel, rel)
        if sha256_file(p) != wanted:
            raise GateError(f"Locked stage code drift: {rel}")
    return lock


def parse_int_csv(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def candidate_fold_dir(root: Path, phase: str, branch: str, seed: int, fold: int) -> Path:
    return (
        root / RESULT_REL / phase / branch /
        f"seed_{seed:04d}" / f"fold_{fold:02d}"
    )


def candidate_fingerprint(
    lock: dict,
    phase: str,
    branch: str,
    seed: int,
    fold: int,
    tr: np.ndarray,
    va: np.ndarray,
) -> str:
    return canonical_hash({
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "phase": phase,
        "branch": branch,
        "seed": int(seed),
        "outer_fold": int(fold),
        "outer_train_index_sha256": index_hash(tr),
        "outer_val_index_sha256": index_hash(va),
        "scientific_spec": SCIENTIFIC_SPEC[branch],
    })


def _state_paths(d: Path) -> tuple[Path, Path]:
    return d / "TRAIN_STATE.npz", d / "TRAIN_STATE.json"


def _save_branch_state(d: Path, fp: str, state: dict, metadata: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    npz_p, js_p = _state_paths(d)
    tmp = npz_p.with_name(npz_p.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        fingerprint=np.asarray(fp),
        inner_oof=np.asarray(state["inner_oof"], dtype=float),
        inner_done=np.asarray(state["inner_done"], dtype=np.int8),
        outer_prob=np.asarray(state["outer_prob"], dtype=float),
        outer_done=np.asarray(state["outer_done"], dtype=np.int8),
    )
    os.replace(tmp, npz_p)
    raw = {
        "fingerprint": fp,
        "status": "PARTIAL",
        "npz_sha256": sha256_file(npz_p),
        "metadata": metadata,
    }
    tmpj = js_p.with_name(js_p.name + f".tmp.{os.getpid()}")
    tmpj.write_text(
        json.dumps(raw, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmpj, js_p)


def _load_branch_state(d: Path, fp: str, ntr: int, nva: int) -> tuple[dict, dict]:
    npz_p, js_p = _state_paths(d)
    empty = {
        "inner_oof": np.full(ntr, np.nan),
        "inner_done": np.zeros(3, dtype=np.int8),
        "outer_prob": np.full(nva, np.nan),
        "outer_done": np.zeros(1, dtype=np.int8),
    }
    meta = {"inner": [], "outer": {}}
    if not npz_p.exists():
        if js_p.exists():
            raise GateError(f"Orphan state JSON without NPZ: {js_p}")
        return empty, meta
    with np.load(npz_p, allow_pickle=False) as z:
        if str(z["fingerprint"].item()) != fp:
            raise GateError(f"Checkpoint fingerprint mismatch: {npz_p}")
        state = {
            "inner_oof": np.asarray(z["inner_oof"], dtype=float),
            "inner_done": np.asarray(z["inner_done"], dtype=np.int8),
            "outer_prob": np.asarray(z["outer_prob"], dtype=float),
            "outer_done": np.asarray(z["outer_done"], dtype=np.int8),
        }
    if (
        state["inner_oof"].shape != (ntr,)
        or state["inner_done"].shape != (3,)
        or state["outer_prob"].shape != (nva,)
        or state["outer_done"].shape != (1,)
    ):
        raise GateError(f"Checkpoint shape mismatch: {npz_p}")
    for j in range(3):
        if state["inner_done"][j] == 1:
            # Full inner vector is only guaranteed finite after all 3 folds.
            pass
    if state["outer_done"][0] == 1 and not np.isfinite(state["outer_prob"]).all():
        raise GateError("Outer state marked complete with nonfinite probabilities")
    if js_p.exists():
        try:
            jo = read_json(js_p)
            if jo.get("fingerprint") == fp and jo.get("npz_sha256") == sha256_file(npz_p):
                md = jo.get("metadata", {})
                if isinstance(md, dict):
                    meta = {
                        "inner": list(md.get("inner", [])) if isinstance(md.get("inner", []), list) else [],
                        "outer": dict(md.get("outer", {})) if isinstance(md.get("outer", {}), dict) else {},
                    }
        except Exception:
            meta = {"inner": [], "outer": {}}
    return state, meta


def _final_paths(d: Path) -> tuple[Path, Path]:
    return d / "FOLD_FINAL.npz", d / "FOLD_FINAL.json"


def load_candidate_final(
    root: Path,
    lock: dict,
    phase: str,
    branch: str,
    seed: int,
    fold: int,
    tr: np.ndarray,
    va: np.ndarray,
    y: np.ndarray,
) -> dict | None:
    d = candidate_fold_dir(root, phase, branch, seed, fold)
    npz_p, js_p = _final_paths(d)
    if not npz_p.exists() and not js_p.exists():
        return None
    if not npz_p.is_file() or not js_p.is_file():
        raise GateError(f"Incomplete final result pair: {d}")
    meta = read_json(js_p)
    fp = candidate_fingerprint(lock, phase, branch, seed, fold, tr, va)
    if meta.get("status") != "PASS" or meta.get("fingerprint") != fp:
        raise GateError(f"Stale/incompatible candidate result: {d}")
    if meta.get("final_npz_sha256") != sha256_file(npz_p):
        raise GateError(f"Candidate final NPZ hash mismatch: {d}")
    with np.load(npz_p, allow_pickle=False) as z:
        rid = np.asarray(z["row_index"], dtype=np.int64)
        yy = np.asarray(z["label"], dtype=np.int8)
        p = np.asarray(z["candidate_probability"], dtype=float)
    if not np.array_equal(rid, va) or not np.array_equal(yy, y[va]):
        raise GateError(f"Candidate final row/label mismatch: {d}")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise GateError(f"Invalid candidate probabilities: {d}")
    return meta


def evaluate_candidate_fold(
    root: Path,
    lock: dict,
    stage: StageBundle,
    ckpt: Path,
    phase: str,
    branch: str,
    seed: int,
    fold: int,
    tr: np.ndarray,
    va: np.ndarray,
    pause_check=lambda: None,
) -> tuple[dict, bool]:
    d = candidate_fold_dir(root, phase, branch, seed, fold)
    fp = candidate_fingerprint(lock, phase, branch, seed, fold, tr, va)
    old = load_candidate_final(root, lock, phase, branch, seed, fold, tr, va, stage.base.y)
    if old is not None:
        return old, True

    state, meta = _load_branch_state(d, fp, len(tr), len(va))
    inner = StratifiedKFold(
        N_INNER,
        shuffle=True,
        random_state=int(seed) + int(fold) * 10000 + 17,
    )
    inner_splits = list(inner.split(np.zeros(len(tr)), stage.base.y[tr]))

    for j, (itl, ivl) in enumerate(inner_splits, 1):
        if int(state["inner_done"][j - 1]) == 1:
            continue
        tg = tr[itl]
        vg = tr[ivl]
        mi_seed = bio.stable_seed(seed, fold, j, 4402)
        model_seed = bio.stable_seed(seed, fold, j, 8801)
        mix_seed = bio.stable_seed(seed, fold, j, 7301)
        view = candidate_view(stage, tg, stage.base.y[tg], vg, branch, mi_seed)
        prob, fit_meta = bio.fit_predict(
            view.train, stage.base.y[tg], view.val, ckpt, model_seed, mix_seed
        )
        state["inner_oof"][ivl] = prob
        state["inner_done"][j - 1] = 1
        meta["inner"] = [
            x for x in meta["inner"]
            if not (int(x.get("fold", -1)) == j)
        ]
        meta["inner"].append({
            "fold": j,
            "selected_indices": view.selected.tolist(),
            "selected_feature_names": view.names,
            "fit": fit_meta,
        })
        _save_branch_state(d, fp, state, meta)
        pause_check()

    if not np.all(state["inner_done"] == 1) or not np.isfinite(state["inner_oof"]).all():
        raise GateError(f"Inner OOF incomplete seed={seed} fold={fold} branch={branch}")

    threshold, threshold_meta = bio.target_threshold(
        stage.base.y[tr], state["inner_oof"], TARGET_PRIOR
    )

    mi_seed = bio.stable_seed(seed, fold, 7701)
    model_seed = bio.stable_seed(seed, fold, 9901)
    mix_seed = bio.stable_seed(seed, fold, 9902)
    if int(state["outer_done"][0]) == 0:
        view = candidate_view(stage, tr, stage.base.y[tr], va, branch, mi_seed)
        prob, fit_meta = bio.fit_predict(
            view.train, stage.base.y[tr], view.val, ckpt, model_seed, mix_seed
        )
        state["outer_prob"][:] = prob
        state["outer_done"][0] = 1
        meta["outer"] = {
            "selected_indices": view.selected.tolist(),
            "selected_feature_names": view.names,
            "fit": fit_meta,
        }
        _save_branch_state(d, fp, state, meta)
        pause_check()

    # Resume metadata repair is selector-only; never refit a completed TabPFN branch.
    if int(state["outer_done"][0]) == 1 and not meta.get("outer", {}).get("selected_feature_names"):
        view = candidate_view(stage, tr, stage.base.y[tr], va, branch, mi_seed)
        meta["outer"] = {
            "selected_indices": view.selected.tolist(),
            "selected_feature_names": view.names,
            "fit": {
                "resume_metadata_recovery":
                    "selector-only; no TabPFN fit; persisted probabilities unchanged"
            },
        }
        _save_branch_state(d, fp, state, meta)

    anchor = load_anchor_fold(root, seed, fold, va, stage.base.y)
    cm = bio.metrics(stage.base.y[va], state["outer_prob"], threshold)
    selected_names = list(meta["outer"]["selected_feature_names"])
    selected_idx = [int(x) for x in meta["outer"]["selected_indices"]]
    family_counts: dict[str, int] = {}
    for idx, name in zip(selected_idx, selected_names):
        fam = branch_family(name, idx if idx < EXPECTED_FUSION_DIM else None)
        family_counts[fam] = family_counts.get(fam, 0) + 1
    if len(selected_names) != FINAL_DIM:
        raise GateError("Outer selected-feature count is not 700")

    result = {
        "status": "PASS",
        "stage": STAGE,
        "version": VERSION,
        "phase": phase,
        "branch": branch,
        "fingerprint": fp,
        "seed": int(seed),
        "outer_fold": int(fold),
        "metrics": {
            HIST_REFERENCE: anchor["HIST_metrics"],
            PRIMARY_REFERENCE: anchor["G0_metrics"],
            branch: cm,
        },
        "candidate_threshold_meta": threshold_meta,
        "selected_indices": selected_idx,
        "selected_feature_names": selected_names,
        "selected_family_counts": family_counts,
        "dimension": FINAL_DIM,
        "protected_benchmark_accessed": False,
    }

    npz_p, js_p = _final_paths(d)
    tmp = npz_p.with_name(npz_p.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        row_index=va,
        label=stage.base.y[va],
        hist_probability=anchor["HIST_probability"],
        hist_prediction=(anchor["HIST_probability"] >= anchor["HIST_threshold"]).astype(np.int8),
        g0_probability=anchor["G0_probability"],
        g0_prediction=(anchor["G0_probability"] >= anchor["G0_threshold"]).astype(np.int8),
        candidate_probability=state["outer_prob"],
        candidate_prediction=(state["outer_prob"] >= threshold).astype(np.int8),
    )
    os.replace(tmp, npz_p)
    result["final_npz_sha256"] = sha256_file(npz_p)
    atomic_json(js_p, result)
    return result, False


def collect_phase(
    root: Path,
    lock: dict,
    stage: StageBundle,
    phase: str,
    seeds: list[int],
    branches: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = make_outer_splits(stage.base.y, seeds)
    fold_rows = []
    pred_by_key: dict[tuple[int, int], dict] = {}
    feat_rows = []

    for seed in seeds:
        for fold in range(1, N_OUTER + 1):
            tr, va = splits[(seed, fold)]
            row = {"seed": seed, "outer_fold": fold}
            for branch in branches:
                meta = load_candidate_final(
                    root, lock, phase, branch, seed, fold, tr, va, stage.base.y
                )
                if meta is None:
                    raise GateError(f"Missing {phase} final seed={seed} fold={fold} branch={branch}")
                for br in (HIST_REFERENCE, PRIMARY_REFERENCE, branch):
                    for k, v in meta["metrics"][br].items():
                        row[f"{br}_{k}"] = v
                d = candidate_fold_dir(root, phase, branch, seed, fold)
                npz_p, _ = _final_paths(d)
                with np.load(npz_p, allow_pickle=False) as z:
                    for q, rid in enumerate(np.asarray(z["row_index"], dtype=int)):
                        key = (seed, int(rid))
                        rec = pred_by_key.setdefault(key, {
                            "seed": seed,
                            "outer_fold": fold,
                            "row_index": int(rid),
                            "row_id": str(stage.base.manifest.iloc[int(rid)].row_id),
                            "label": int(z["label"][q]),
                            f"{HIST_REFERENCE}_probability": float(z["hist_probability"][q]),
                            f"{HIST_REFERENCE}_prediction": int(z["hist_prediction"][q]),
                            f"{PRIMARY_REFERENCE}_probability": float(z["g0_probability"][q]),
                            f"{PRIMARY_REFERENCE}_prediction": int(z["g0_prediction"][q]),
                        })
                        if int(rec["outer_fold"]) != fold or int(rec["label"]) != int(z["label"][q]):
                            raise GateError("Cross-branch OOF alignment drift")
                        rec[f"{branch}_probability"] = float(z["candidate_probability"][q])
                        rec[f"{branch}_prediction"] = int(z["candidate_prediction"][q])
                for idx, name in zip(meta["selected_indices"], meta["selected_feature_names"]):
                    feat_rows.append({
                        "phase": phase,
                        "seed": seed,
                        "outer_fold": fold,
                        "branch": branch,
                        "selected_index": int(idx),
                        "feature_name": str(name),
                        "family": branch_family(str(name), int(idx) if int(idx) < EXPECTED_FUSION_DIM else None),
                    })
            fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows).sort_values(["seed", "outer_fold"]).reset_index(drop=True)
    pred = pd.DataFrame(list(pred_by_key.values())).sort_values(["seed", "row_index"]).reset_index(drop=True)
    expected = EXPECTED_ROWS * len(seeds)
    if len(pred) != expected or pred.duplicated(["seed", "row_index"]).any():
        raise GateError(f"OOF aggregate cardinality failure: {len(pred)} expected {expected}")
    all_branches = [HIST_REFERENCE, PRIMARY_REFERENCE] + branches
    for br in all_branches:
        if f"{br}_probability" not in pred or f"{br}_prediction" not in pred:
            raise GateError(f"Missing OOF branch columns: {br}")
    seed_df = seed_summary_from_predictions(pred, all_branches)
    feat = pd.DataFrame(feat_rows)
    freq = (
        feat.groupby(["phase", "branch", "feature_name", "family"], as_index=False)
        .size()
        .rename(columns={"size": "selected_folds"})
        .sort_values(["branch", "selected_folds", "feature_name"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    return fold_df, pred, seed_df, freq
