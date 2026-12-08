#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

STAGE = "attempt5_asymmetric_fusion_readiness_v1"
VERSION = "1.0.0"

EXPECTED_ROWS = 7121
EXPECTED_POS = 341
EXPECTED_NEG = 6780
SEEDS = [101, 202, 303]
N_OUTER = 5
N_INNER = 3
SELECTED_SEQUENCE_EXPERT = "E2_150"

EXPECTED_SEQCOMP_LOCK_PAYLOAD_SHA256 = "c749fef9a17af0d8b1f01d856c40df61f4e65d9c9dbe055613bb6d4022b71a1d"
EXPECTED_STAGE5A1_LOCK_FILE_SHA256 = "9b2bf8b43d9236a910f141e01458853856c6d215d10c1a101960dd320224ff7b"

RESULT_REL = Path("results/attempt5_asymmetric_fusion_readiness_v1")
AUDIT_REL = Path("audits/attempt5_asymmetric_fusion_readiness_v1")

SEQCOMP_AUDIT_REL = Path(
    "audits/attempt5_sequence_complementarity_v1/"
    "ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json"
)
SEQCOMP_LOCK_REL = Path(
    "locks/attempt5_sequence_complementarity_v1/"
    "ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json"
)

STAGE5A_ROOT_REL = Path("results/stage5a_sequence_peft_v1")
STAGE5A_AUDIT_REL = Path("audits/stage5a_sequence_peft_v1")
STAGE5A_LOCK_REL = Path(
    "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json"
)
STAGE5A_MANIFEST_REL = Path("cache/stage5a_sequence_peft_v1/DEV_MANIFEST.csv")
STAGE5A_SUMMARY_REL = Path(
    "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_SUMMARY.csv"
)
STAGE5A_OUTER_REL = Path(
    "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OUTER_METRICS.csv"
)
STAGE5A_OOF_REL = Path(
    "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OOF_PREDICTIONS.csv"
)

T4_OOF_REL = Path(
    "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv"
)
D1_PAIRED_REL = Path(
    "results/attempt5_t4_target_prior_v1/"
    "TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv"
)
D1_AUDIT_REL = Path(
    "audits/attempt5_t4_target_prior_v1/"
    "ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json"
)
BIOVIEW_LOCK_REL = Path(
    "locks/attempt5_bioview_expert_repr_v1/"
    "ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"
)

STAGE5A_RUNNER_CANDIDATES = [
    "code/44_stage5a_frozen_screen_v1.py",
    "code/43_stage5a_lock_frozen_screen_v1.py",
    "code/stage5a_common_v1.py",
]

PROTECTED_NAME_RE = re.compile(
    r"(test_pos\.fasta|test_neg\.fasta|protected|85[_x-]?85|heldout|external)",
    re.I,
)

PROB_ALIASES = (
    "probability", "prob", "pred_prob", "positive_probability", "score", "inner_oof",
)
INDEX_ALIASES = (
    "row_index", "row_indices", "indices", "index", "val_indices",
    "validation_indices", "inner_val_indices", "oof_indices",
)
SEED_ALIASES = ("seed", "outer_seed")
FOLD_ALIASES = ("outer_fold", "fold")
BACKBONE_ALIASES = ("backbone", "expert", "model")
LABEL_ALIASES = ("label", "true_label", "y", "target")


class ReadinessError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path: Path, obj: Any) -> None:
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    os.replace(tmp, path)


def require_file(root: Path, rel: Path, label: str) -> Path:
    p = root / rel
    if not p.is_file():
        raise ReadinessError(f"Missing {label}: {p}")
    return p


def first_col(columns: Iterable[str], aliases: Sequence[str]) -> Optional[str]:
    cols = list(columns)
    for a in aliases:
        if a in cols:
            return a
    low = {str(c).lower(): c for c in cols}
    for a in aliases:
        if a.lower() in low:
            return str(low[a.lower()])
    return None


def safe_json(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise ReadinessError(f"Could not parse JSON {path}: {e}") from e
    if not isinstance(obj, dict):
        raise ReadinessError(f"Expected JSON object at {path}")
    return obj


def verify_canonical_lock(path: Path, expected_payload_sha: Optional[str] = None) -> dict:
    obj = safe_json(path)
    stored = obj.get("lock_payload_sha256")
    if not stored:
        raise ReadinessError(f"Lock has no lock_payload_sha256: {path}")
    body = dict(obj)
    body.pop("lock_payload_sha256", None)
    actual = canonical_json_sha256(body)
    if stored != actual:
        raise ReadinessError(f"Lock self-integrity failed: {path}")
    if expected_payload_sha is not None and stored != expected_payload_sha:
        raise ReadinessError(
            f"Unexpected lock payload SHA for {path}: {stored} != {expected_payload_sha}"
        )
    return obj


def normalize_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    ic = first_col(df.columns, ("row_index", "index"))
    lc = first_col(df.columns, LABEL_ALIASES)
    if ic is None or lc is None:
        raise ReadinessError(f"Manifest missing row_index/label columns: {list(df.columns)}")
    out = df.rename(columns={ic: "row_index", lc: "label"}).copy()
    out["row_index"] = pd.to_numeric(out["row_index"], errors="raise").astype(int)
    out["label"] = pd.to_numeric(out["label"], errors="raise").astype(int)
    if len(out) != EXPECTED_ROWS or out["row_index"].nunique() != EXPECTED_ROWS:
        raise ReadinessError(f"Manifest rows/unique mismatch: {len(out)}")
    if sorted(out["row_index"].tolist()) != list(range(EXPECTED_ROWS)):
        raise ReadinessError("Manifest row_index is not exactly 0..7120")
    if int(out["label"].sum()) != EXPECTED_POS:
        raise ReadinessError("Manifest positive count changed")
    if int((out["label"] == 0).sum()) != EXPECTED_NEG:
        raise ReadinessError("Manifest negative count changed")
    return out.sort_values("row_index").reset_index(drop=True)


def outer_splits(y: np.ndarray) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import StratifiedKFold

    result: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    xdummy = np.zeros(len(y), dtype=np.int8)
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=int(seed))
        for fold, (tr, va) in enumerate(skf.split(xdummy, y), start=1):
            result[(seed, fold)] = (
                np.asarray(tr, dtype=np.int64),
                np.asarray(va, dtype=np.int64),
            )
    return result


def t4_state_path(root: Path, seed: int, fold: int) -> Path:
    # Seeds 101/202/303 are the original Stage4B3C historical T4 states.
    return (
        root
        / "results/stage4b3c_tabpfn26_v1/checkpoints"
        / f"seed_{seed:04d}"
        / f"fold_{fold:02d}"
        / "T4_STATE.npz"
    )


def verify_t4_inner_states(
    root: Path,
    splits: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
) -> Tuple[List[dict], bool]:
    bioview_lock_path = require_file(root, BIOVIEW_LOCK_REL, "BioView scientific lock")
    bioview_lock = verify_canonical_lock(bioview_lock_path)
    bound_hashes = bioview_lock.get("t4_state_sha256")
    if not isinstance(bound_hashes, dict):
        raise ReadinessError("BioView lock does not bind t4_state_sha256")

    rows: List[dict] = []
    all_ok = True
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            tr, _ = splits[(seed, fold)]
            p = t4_state_path(root, seed, fold)
            key = f"seed_{seed:04d}_fold_{fold:02d}"
            if not p.is_file():
                rows.append({
                    "family": "T4",
                    "seed": seed,
                    "fold": fold,
                    "path": str(p.relative_to(root)),
                    "exists": False,
                    "sha256": "",
                    "hash_bound_by_bioview_lock": False,
                    "inner_oof_shape": "",
                    "inner_done": "",
                    "finite": False,
                    "status": "MISSING",
                })
                all_ok = False
                continue
            actual_sha = sha256_file(p)
            hash_ok = bound_hashes.get(key) == actual_sha
            try:
                with np.load(p, allow_pickle=False) as z:
                    files = list(z.files)
                    if "inner_oof" not in files or "inner_done" not in files:
                        raise ReadinessError(f"{p} lacks inner_oof/inner_done")
                    oof = np.asarray(z["inner_oof"], dtype=float)
                    done = np.asarray(z["inner_done"], dtype=np.int8)
                shape_ok = oof.shape == (len(tr),)
                done_ok = done.shape == (N_INNER,) and bool(np.all(done == 1))
                finite = bool(np.isfinite(oof).all())
                ok = bool(hash_ok and shape_ok and done_ok and finite)
                rows.append({
                    "family": "T4",
                    "seed": seed,
                    "fold": fold,
                    "path": str(p.relative_to(root)),
                    "exists": True,
                    "sha256": actual_sha,
                    "hash_bound_by_bioview_lock": bool(hash_ok),
                    "inner_oof_shape": str(tuple(oof.shape)),
                    "inner_done": ",".join(map(str, done.tolist())),
                    "finite": finite,
                    "status": "VERIFIED" if ok else "INVALID",
                })
                all_ok = all_ok and ok
            except Exception as e:
                rows.append({
                    "family": "T4",
                    "seed": seed,
                    "fold": fold,
                    "path": str(p.relative_to(root)),
                    "exists": True,
                    "sha256": actual_sha,
                    "hash_bound_by_bioview_lock": bool(hash_ok),
                    "inner_oof_shape": "",
                    "inner_done": "",
                    "finite": False,
                    "status": "ERROR:" + repr(e),
                })
                all_ok = False
    return rows, all_ok


def validate_stage5a_outer_oof(
    path: Path,
    manifest: pd.DataFrame,
    splits: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
) -> dict:
    df = pd.read_csv(path)
    bc = first_col(df.columns, BACKBONE_ALIASES)
    sc = first_col(df.columns, SEED_ALIASES)
    fc = first_col(df.columns, FOLD_ALIASES)
    ic = first_col(df.columns, INDEX_ALIASES)
    pc = first_col(df.columns, PROB_ALIASES)
    lc = first_col(df.columns, LABEL_ALIASES)
    if None in (bc, sc, fc, ic, pc, lc):
        raise ReadinessError(
            "Stage5A1 OOF schema incomplete. "
            f"backbone={bc}, seed={sc}, fold={fc}, index={ic}, prob={pc}, label={lc}"
        )

    x = df.rename(
        columns={
            bc: "backbone",
            sc: "seed",
            fc: "fold",
            ic: "row_index",
            pc: "probability",
            lc: "label",
        }
    ).copy()
    x["backbone"] = x["backbone"].astype(str)
    for c in ["seed", "fold", "row_index", "label"]:
        x[c] = pd.to_numeric(x[c], errors="raise").astype(int)
    x["probability"] = pd.to_numeric(x["probability"], errors="raise").astype(float)

    x = x[(x.backbone == SELECTED_SEQUENCE_EXPERT) & x.seed.isin(SEEDS)].copy()
    if len(x) != EXPECTED_ROWS * len(SEEDS):
        raise ReadinessError(
            f"E2_150 matched outer OOF row count={len(x)}, expected={EXPECTED_ROWS * len(SEEDS)}"
        )
    if x.duplicated(["seed", "row_index"]).any():
        raise ReadinessError("Duplicate E2_150 seed/row outer OOF records")
    if not np.isfinite(x["probability"]).all():
        raise ReadinessError("Non-finite E2_150 outer OOF probability")
    if not ((x["probability"] >= 0) & (x["probability"] <= 1)).all():
        raise ReadinessError("E2_150 outer OOF probability outside [0,1]")

    mlabel = manifest.set_index("row_index")["label"]
    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            _, va = splits[(seed, fold)]
            g = x[(x.seed == seed) & (x.fold == fold)]
            if len(g) != len(va):
                raise ReadinessError(
                    f"E2_150 outer fold count mismatch seed={seed} fold={fold}: "
                    f"{len(g)} != {len(va)}"
                )
            if set(g.row_index.astype(int)) != set(map(int, va)):
                raise ReadinessError(
                    f"E2_150 outer fold index mismatch seed={seed} fold={fold}"
                )
            for r in g.itertuples(index=False):
                if int(r.label) != int(mlabel.loc[int(r.row_index)]):
                    raise ReadinessError("E2_150 outer OOF label differs from manifest")
    return {
        "rows": int(len(x)),
        "seeds": SEEDS,
        "fold_alignment": "EXACT",
        "probabilities_finite": True,
        "selected_expert": SELECTED_SEQUENCE_EXPERT,
        "sha256": sha256_file(path),
    }


def inspect_npz(path: Path) -> dict:
    out: dict = {
        "format": "npz",
        "keys": [],
        "arrays": {},
        "parse_status": "PASS",
    }
    try:
        with np.load(path, allow_pickle=False) as z:
            out["keys"] = list(z.files)
            for k in z.files:
                try:
                    a = np.asarray(z[k])
                    out["arrays"][k] = {
                        "shape": list(a.shape),
                        "dtype": str(a.dtype),
                    }
                except Exception as e:
                    out["arrays"][k] = {"error": repr(e)}
    except Exception as e:
        out["parse_status"] = "FAIL:" + repr(e)
    return out


def inspect_csv(path: Path) -> dict:
    try:
        df = pd.read_csv(path)
        return {
            "format": "csv",
            "columns": [str(c) for c in df.columns],
            "rows": int(len(df)),
            "parse_status": "PASS",
        }
    except Exception as e:
        return {"format": "csv", "parse_status": "FAIL:" + repr(e)}


def inspect_json(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            keys = list(obj.keys())
        elif isinstance(obj, list):
            keys = ["<LIST>"]
        else:
            keys = [f"<{type(obj).__name__}>"]
        return {
            "format": "json",
            "top_level_keys": keys,
            "parse_status": "PASS",
        }
    except Exception as e:
        return {"format": "json", "parse_status": "FAIL:" + repr(e)}


def path_mentions_seed_fold(path: Path, seed: int, fold: int) -> bool:
    s = str(path).lower()
    seed_tokens = [
        f"seed_{seed:04d}", f"seed{seed:04d}", f"seed_{seed}", f"seed{seed}",
        f"s{seed}",
    ]
    fold_tokens = [
        f"fold_{fold:02d}", f"fold{fold:02d}", f"fold_{fold}", f"fold{fold}",
        f"f{fold}",
    ]
    return any(t in s for t in seed_tokens) and any(t in s for t in fold_tokens)


def path_mentions_expert(path: Path, expert: str) -> bool:
    s = str(path).lower()
    e = expert.lower()
    return e in s or e.replace("_", "") in s.replace("_", "")


def safe_candidate_files(root: Path) -> List[Path]:
    stage_root = root / STAGE5A_ROOT_REL
    if not stage_root.is_dir():
        raise ReadinessError(f"Stage5A result root missing: {stage_root}")
    candidates: List[Path] = []
    for p in stage_root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if PROTECTED_NAME_RE.search(str(rel)):
            continue
        low = str(rel).lower()
        # Focus on artifacts that could plausibly contain the original inner-OOF
        # probabilities, while still inventorying threshold/task state.
        if (
            "inner" in low
            or "oof" in low
            or "threshold" in low
            or "task" in low
            or "checkpoint" in low
        ):
            if p.suffix.lower() in {".npz", ".csv", ".json", ".pt", ".pth"}:
                candidates.append(p)
    return sorted(set(candidates))


def inspect_stage5a_candidates(root: Path) -> pd.DataFrame:
    rows: List[dict] = []
    for p in safe_candidate_files(root):
        rel = p.relative_to(root)
        suffix = p.suffix.lower()
        meta: dict
        if suffix == ".npz":
            meta = inspect_npz(p)
        elif suffix == ".csv":
            meta = inspect_csv(p)
        elif suffix == ".json":
            meta = inspect_json(p)
        else:
            # Deliberately do not torch.load arbitrary historical state. Hash and
            # inventory it; source code / adjacent JSON must establish semantics.
            meta = {
                "format": suffix.lstrip("."),
                "parse_status": "NOT_DESERIALIZED_BY_DESIGN",
            }

        text = json.dumps(meta, sort_keys=True)
        has_prob_alias = any(a.lower() in text.lower() for a in PROB_ALIASES)
        has_idx_alias = any(a.lower() in text.lower() for a in INDEX_ALIASES)
        rows.append({
            "path": str(rel),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "suffix": suffix,
            "mentions_inner": "inner" in str(rel).lower(),
            "mentions_e2_150": path_mentions_expert(rel, SELECTED_SEQUENCE_EXPERT),
            "has_probability_alias_in_schema": bool(has_prob_alias),
            "has_index_alias_in_schema": bool(has_idx_alias),
            "schema_json": json.dumps(meta, sort_keys=True),
        })
    return pd.DataFrame(rows)


def _normalized_csv_inner(
    path: Path,
    seed: int,
    fold: int,
    outer_tr: np.ndarray,
) -> Optional[dict]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    sc = first_col(df.columns, SEED_ALIASES)
    fc = first_col(df.columns, FOLD_ALIASES)
    bc = first_col(df.columns, BACKBONE_ALIASES)
    ic = first_col(df.columns, INDEX_ALIASES)
    pc = first_col(df.columns, PROB_ALIASES)
    if ic is None or pc is None:
        return None

    x = df.copy()
    if sc is not None:
        x = x[pd.to_numeric(x[sc], errors="coerce") == seed]
    elif not path_mentions_seed_fold(path, seed, fold):
        return None
    if fc is not None:
        x = x[pd.to_numeric(x[fc], errors="coerce") == fold]
    elif not path_mentions_seed_fold(path, seed, fold):
        return None
    if bc is not None:
        x = x[x[bc].astype(str) == SELECTED_SEQUENCE_EXPERT]
    elif not path_mentions_expert(path, SELECTED_SEQUENCE_EXPERT):
        return None
    if len(x) != len(outer_tr):
        return None
    idx = pd.to_numeric(x[ic], errors="raise").astype(int).to_numpy()
    prob = pd.to_numeric(x[pc], errors="raise").astype(float).to_numpy()
    if len(np.unique(idx)) != len(idx):
        return None
    if set(map(int, idx)) != set(map(int, outer_tr)):
        return None
    if not np.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all():
        return None
    # Canonicalize to the exact outer_tr order.
    by = {int(i): float(p) for i, p in zip(idx, prob)}
    ordered = np.asarray([by[int(i)] for i in outer_tr], dtype=float)
    return {
        "mode": "EXPLICIT_INDEXED_CSV",
        "path": str(path),
        "probability": ordered,
    }


def _npz_array(z, aliases: Sequence[str]) -> Tuple[Optional[str], Optional[np.ndarray]]:
    low = {k.lower(): k for k in z.files}
    for a in aliases:
        if a in z.files:
            return a, np.asarray(z[a])
        if a.lower() in low:
            k = low[a.lower()]
            return k, np.asarray(z[k])
    return None, None


def _normalized_npz_inner(
    path: Path,
    seed: int,
    fold: int,
    outer_tr: np.ndarray,
) -> Optional[dict]:
    if not path_mentions_seed_fold(path, seed, fold):
        return None
    if not path_mentions_expert(path, SELECTED_SEQUENCE_EXPERT):
        # Do not infer expert identity from array shape alone.
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            pk, prob = _npz_array(z, PROB_ALIASES)
            ik, idx = _npz_array(z, INDEX_ALIASES)
            if pk is None or prob is None:
                return None
            prob = np.asarray(prob, dtype=float).reshape(-1)
            if ik is None or idx is None:
                # An unindexed ordered array is useful evidence but insufficient
                # for automatic READY status. The original runner must prove order.
                if prob.shape == (len(outer_tr),) and np.isfinite(prob).all():
                    return {
                        "mode": "UNINDEXED_ORDERED_NPZ_REQUIRES_SOURCE_PROOF",
                        "path": str(path),
                        "probability": prob,
                        "prob_key": pk,
                    }
                return None
            idx = np.asarray(idx, dtype=int).reshape(-1)
            if len(prob) != len(outer_tr) or len(idx) != len(outer_tr):
                return None
            if len(np.unique(idx)) != len(idx):
                return None
            if set(map(int, idx)) != set(map(int, outer_tr)):
                return None
            if not np.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all():
                return None
            by = {int(i): float(p) for i, p in zip(idx, prob)}
            ordered = np.asarray([by[int(i)] for i in outer_tr], dtype=float)
            return {
                "mode": "EXPLICIT_INDEXED_NPZ",
                "path": str(path),
                "probability": ordered,
                "prob_key": pk,
                "index_key": ik,
            }
    except Exception:
        return None


def find_verified_stage5a_inner(
    root: Path,
    splits: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
) -> Tuple[pd.DataFrame, bool, List[dict]]:
    candidates = safe_candidate_files(root)
    mapping_rows: List[dict] = []
    selected: List[dict] = []
    ready = True

    for seed in SEEDS:
        for fold in range(1, N_OUTER + 1):
            outer_tr, _ = splits[(seed, fold)]
            explicit_hits: List[dict] = []
            unindexed_hits: List[dict] = []
            for p in candidates:
                if p.suffix.lower() == ".csv":
                    hit = _normalized_csv_inner(p, seed, fold, outer_tr)
                elif p.suffix.lower() == ".npz":
                    hit = _normalized_npz_inner(p, seed, fold, outer_tr)
                else:
                    hit = None
                if hit is None:
                    continue
                if hit["mode"].startswith("EXPLICIT_INDEXED"):
                    explicit_hits.append(hit)
                else:
                    unindexed_hits.append(hit)

            # Avoid silently choosing between multiple incompatible explicit sources.
            status = "MISSING"
            chosen = None
            if explicit_hits:
                # All explicit candidates must encode identical probabilities after
                # canonicalization. Otherwise readiness fails loudly.
                first = explicit_hits[0]["probability"]
                equivalent = [
                    h for h in explicit_hits
                    if np.array_equal(first, h["probability"])
                ]
                if len(equivalent) != len(explicit_hits):
                    status = "CONFLICTING_EXPLICIT_CANDIDATES"
                    ready = False
                else:
                    explicit_hits.sort(key=lambda h: h["path"])
                    chosen = explicit_hits[0]
                    status = "VERIFIED_EXPLICIT_INDEXED_INNER_OOF"
                    selected.append({
                        "seed": seed,
                        "fold": fold,
                        "path": chosen["path"],
                        "mode": chosen["mode"],
                    })
            elif unindexed_hits:
                status = "UNINDEXED_CANDIDATE_REQUIRES_RUNNER_PROOF"
                ready = False
                unindexed_hits.sort(key=lambda h: h["path"])
                chosen = unindexed_hits[0]
            else:
                ready = False

            mapping_rows.append({
                "seed": seed,
                "fold": fold,
                "outer_train_rows": int(len(outer_tr)),
                "status": status,
                "chosen_path": "" if chosen is None else chosen["path"],
                "explicit_candidate_count": len(explicit_hits),
                "unindexed_candidate_count": len(unindexed_hits),
            })

    return pd.DataFrame(mapping_rows), ready, selected


def source_hits(root: Path) -> Tuple[List[dict], str]:
    hit_rows: List[dict] = []
    rendered: List[str] = []
    candidates = []
    for rel in STAGE5A_RUNNER_CANDIDATES:
        p = root / rel
        if p.is_file():
            candidates.append(p)
    # Also discover Stage5A code files by content/name, but only under project code.
    code_dir = root / "code"
    if code_dir.is_dir():
        for p in code_dir.glob("*stage5a*.py"):
            if p.is_file():
                candidates.append(p)
    candidates = sorted(set(candidates))

    patterns = [
        "inner_oof", "inner", "np.savez", "np.savez_compressed", "torch.save",
        "THRESHOLD", "choose_threshold_mcc", "FROZEN_HEAD_CONFIG",
        "STAGE5A1_FROZEN_OOF_PREDICTIONS", "RaggedEmbeddingStore",
    ]
    for p in candidates:
        rel = p.relative_to(root)
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            continue
        rendered.append(f"\n===== {rel} | sha256={sha256_file(p)} =====")
        for i, line in enumerate(lines, start=1):
            if any(q.lower() in line.lower() for q in patterns):
                lo = max(1, i - 2)
                hi = min(len(lines), i + 2)
                snippet = "\n".join(
                    f"{j:05d}: {lines[j-1]}" for j in range(lo, hi + 1)
                )
                rendered.append(snippet)
                hit_rows.append({
                    "path": str(rel),
                    "sha256": sha256_file(p),
                    "line": i,
                    "text": line.strip(),
                })
    return hit_rows, "\n".join(rendered) + "\n"


def validate_seqcomp(root: Path) -> dict:
    audit_p = require_file(root, SEQCOMP_AUDIT_REL, "sequence complementarity audit")
    lock_p = require_file(root, SEQCOMP_LOCK_REL, "sequence complementarity lock")
    lock = verify_canonical_lock(
        lock_p, expected_payload_sha=EXPECTED_SEQCOMP_LOCK_PAYLOAD_SHA256
    )
    aud = safe_json(audit_p)
    if aud.get("status") != "PASS":
        raise ReadinessError("Sequence complementarity audit is not PASS")
    if aud.get("decision") != "COMPLEMENTARITY_AUDIT_COMPLETE_NO_FUSION_PROMOTION":
        raise ReadinessError("Unexpected sequence complementarity decision")
    if aud.get("highest_complementarity_candidate") != SELECTED_SEQUENCE_EXPERT:
        raise ReadinessError(
            "Predeclared selected sequence expert is no longer E2_150; refusing post-hoc switch"
        )
    if aud.get("protected_benchmark_accessed") is not False:
        raise ReadinessError("Sequence complementarity provenance guard failed")
    if aud.get("new_model_training_performed") is not False:
        raise ReadinessError("Complementarity audit unexpectedly performed model training")
    return {
        "audit_sha256": sha256_file(audit_p),
        "lock_file_sha256": sha256_file(lock_p),
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "selected_sequence_expert": SELECTED_SEQUENCE_EXPERT,
    }


def validate_stage5a_lock(root: Path) -> dict:
    p = require_file(root, STAGE5A_LOCK_REL, "Stage5A1 frozen screen lock")
    fsha = sha256_file(p)
    if fsha != EXPECTED_STAGE5A1_LOCK_FILE_SHA256:
        raise ReadinessError(
            "Stage5A1 lock file SHA drift: "
            f"{fsha} != {EXPECTED_STAGE5A1_LOCK_FILE_SHA256}"
        )
    return {
        "path": str(STAGE5A_LOCK_REL),
        "sha256": fsha,
    }


def validate_d1(root: Path) -> dict:
    p = require_file(root, D1_AUDIT_REL, "D1 target-prior audit")
    aud = safe_json(p)
    if aud.get("status") != "PASS":
        raise ReadinessError("D1 audit is not PASS")
    if aud.get("decision") != "PROMOTE_D1_TARGET_PRIOR_POLICY":
        raise ReadinessError("D1 target-prior policy is not promoted")
    if aud.get("model_training_performed") is not False:
        raise ReadinessError("D1 audit says model_training_performed != False")
    if aud.get("protected_test_loaded") is not False:
        raise ReadinessError("D1 audit says protected_test_loaded != False")
    return {
        "audit_sha256": sha256_file(p),
        "decision": aud["decision"],
    }


def self_test() -> int:
    # Parser / strict-ready logic self-test with a synthetic indexed NPZ.
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        p = d / "E2_150_seed_0101_fold_01_inner_oof.npz"
        idx = np.asarray([1, 3, 5, 7], dtype=np.int64)
        prob = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=float)
        np.savez_compressed(p, row_index=idx, probability=prob)
        hit = _normalized_npz_inner(
            p, seed=101, fold=1, outer_tr=np.asarray([7, 1, 5, 3], dtype=np.int64)
        )
        if hit is None or hit["mode"] != "EXPLICIT_INDEXED_NPZ":
            raise ReadinessError("Synthetic explicit-indexed NPZ parser failed")
        if not np.allclose(hit["probability"], [0.4, 0.1, 0.3, 0.2]):
            raise ReadinessError("Synthetic canonical reordering failed")

        q = d / "E2_150_seed_0101_fold_01_inner_oof_unindexed.npz"
        np.savez_compressed(q, inner_oof=prob)
        hit2 = _normalized_npz_inner(
            q, seed=101, fold=1, outer_tr=np.asarray([7, 1, 5, 3], dtype=np.int64)
        )
        if hit2 is None or hit2["mode"] != "UNINDEXED_ORDERED_NPZ_REQUIRES_SOURCE_PROOF":
            raise ReadinessError("Synthetic unindexed NPZ guard failed")

    print("ATTEMPT5 ASYMMETRIC FUSION READINESS SELF-TEST: PASS")
    print("Explicit indexed inner-OOF parser : PASS")
    print("Unindexed-array fail-closed guard : PASS")
    print("Model training                     : NONE")
    print("Protected benchmark                : NOT ACCESSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Fail-closed readiness audit before any learned T4×E2_150 asymmetric fusion. "
            "No model training and no threshold fitting."
        )
    )
    ap.add_argument("--root", type=Path, default=Path.home() / "BioB3P_Trust")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Project root missing: {root}")

    result_root = root / RESULT_REL
    audit_root = root / AUDIT_REL
    result_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)

    print("=" * 108)
    print("ATTEMPT-5 T4 × E2_150 ASYMMETRIC FUSION — INNER-OOF READINESS GATE")
    print("=" * 108)
    print("Purpose             : prove inputs before coding/locking learned fusion")
    print("New model training  : NONE")
    print("Threshold fitting   : NONE")
    print("Protected benchmark : NOT ACCESSED")
    print()

    seqcomp = validate_seqcomp(root)
    stage5a_lock = validate_stage5a_lock(root)
    d1 = validate_d1(root)

    manifest_p = require_file(root, STAGE5A_MANIFEST_REL, "Stage5A1 DEV_MANIFEST")
    summary_p = require_file(root, STAGE5A_SUMMARY_REL, "Stage5A1 summary")
    outer_p = require_file(root, STAGE5A_OUTER_REL, "Stage5A1 outer metrics")
    seq_oof_p = require_file(root, STAGE5A_OOF_REL, "Stage5A1 OOF predictions")
    t4_oof_p = require_file(root, T4_OOF_REL, "T4 five-seed OOF")
    d1_pair_p = require_file(root, D1_PAIRED_REL, "D1 paired outer table")

    manifest = normalize_manifest(manifest_p)
    y = manifest["label"].to_numpy(dtype=np.int8)
    splits = outer_splits(y)

    seq_outer = validate_stage5a_outer_oof(seq_oof_p, manifest, splits)
    t4_rows, t4_ready = verify_t4_inner_states(root, splits)

    inventory = inspect_stage5a_candidates(root)
    inner_map, seq_inner_ready, chosen_seq = find_verified_stage5a_inner(root, splits)
    source_rows, source_text = source_hits(root)

    atomic_csv(result_root / "TABLE_T4_INNER_STATE_VERIFICATION.csv", pd.DataFrame(t4_rows))
    atomic_csv(result_root / "TABLE_STAGE5A1_INNER_ARTIFACT_INVENTORY.csv", inventory)
    atomic_csv(result_root / "TABLE_E2_150_INNER_OOF_MAPPING.csv", inner_map)
    atomic_csv(result_root / "TABLE_STAGE5A1_SOURCE_HITS.csv", pd.DataFrame(source_rows))
    atomic_text(result_root / "STAGE5A1_SOURCE_REFERENCE_HITS.txt", source_text)

    if t4_ready and seq_inner_ready:
        readiness_status = "READY_PRESERVED_INNER_OOF"
        next_action = (
            "Exact indexed E2_150 inner-OOF artifacts and all 15 hash-bound T4 inner states are "
            "verified. A separate pre-result scientific fusion lock can now be generated from "
            "these exact artifacts."
        )
    elif t4_ready:
        readiness_status = "NEEDS_MINIMAL_E2_150_INNER_OOF_RECONSTRUCTION"
        next_action = (
            "T4 inner-OOF is fully verified, but E2_150 preserved inner-OOF could not be proven "
            "with explicit row indices for all 15 folds. Do not fit a fusion on outer OOF. "
            "Use the packaged Stage5A1 runner/source inventory to implement the minimum exact "
            "E2_150 inner-OOF reconstruction before any fusion lock."
        )
    else:
        readiness_status = "NOT_READY_T4_PROVENANCE_FAILURE"
        next_action = (
            "At least one historical T4 inner state is missing, invalid, or no longer matches "
            "the immutable BioView-bound SHA. Stop before fusion."
        )

    authoritative = {
        str(STAGE5A_MANIFEST_REL): sha256_file(manifest_p),
        str(STAGE5A_SUMMARY_REL): sha256_file(summary_p),
        str(STAGE5A_OUTER_REL): sha256_file(outer_p),
        str(STAGE5A_OOF_REL): sha256_file(seq_oof_p),
        str(T4_OOF_REL): sha256_file(t4_oof_p),
        str(D1_PAIRED_REL): sha256_file(d1_pair_p),
        str(D1_AUDIT_REL): sha256_file(root / D1_AUDIT_REL),
        str(SEQCOMP_AUDIT_REL): sha256_file(root / SEQCOMP_AUDIT_REL),
        str(SEQCOMP_LOCK_REL): sha256_file(root / SEQCOMP_LOCK_REL),
        str(STAGE5A_LOCK_REL): sha256_file(root / STAGE5A_LOCK_REL),
        str(BIOVIEW_LOCK_REL): sha256_file(root / BIOVIEW_LOCK_REL),
    }

    audit = {
        "stage": STAGE,
        "version": VERSION,
        "status": "PASS",
        "readiness_status": readiness_status,
        "scientific_result_created": False,
        "new_model_training_performed": False,
        "new_threshold_fitting_performed": False,
        "protected_benchmark_accessed": False,
        "selected_sequence_expert": SELECTED_SEQUENCE_EXPERT,
        "sequence_complementarity_parent": seqcomp,
        "stage5a1_lock": stage5a_lock,
        "d1_parent": d1,
        "dataset": {
            "rows": EXPECTED_ROWS,
            "positive": EXPECTED_POS,
            "negative": EXPECTED_NEG,
            "seeds": SEEDS,
            "outer_folds": N_OUTER,
        },
        "e2_150_outer_oof": seq_outer,
        "t4_inner_state_ready": bool(t4_ready),
        "e2_150_inner_oof_ready": bool(seq_inner_ready),
        "e2_150_verified_inner_artifacts": chosen_seq,
        "stage5a_candidate_artifacts_scanned": int(len(inventory)),
        "stage5a_source_hits": int(len(source_rows)),
        "authoritative_input_sha256": authoritative,
        "output_files": {},
        "next_action": next_action,
        "guardrail": (
            "This stage is only a readiness/provenance gate. It must never train a fusion model. "
            "A learned fusion may be evaluated only after its exact inner-OOF inputs are proven "
            "and a separate pre-result scientific lock freezes its formulation and promotion rule."
        ),
    }

    out_files = [
        result_root / "TABLE_T4_INNER_STATE_VERIFICATION.csv",
        result_root / "TABLE_STAGE5A1_INNER_ARTIFACT_INVENTORY.csv",
        result_root / "TABLE_E2_150_INNER_OOF_MAPPING.csv",
        result_root / "TABLE_STAGE5A1_SOURCE_HITS.csv",
        result_root / "STAGE5A1_SOURCE_REFERENCE_HITS.txt",
    ]
    for p in out_files:
        audit["output_files"][str(p.relative_to(root))] = sha256_file(p)

    audit_p = audit_root / "ATTEMPT5_ASYMFUSION_READINESS_AUDIT.json"
    atomic_json(audit_p, audit)

    print("Parent complementarity     : VERIFIED")
    print("Selected sequence partner  : E2_150 (frozen)")
    print("Stage5A1 outer OOF         : EXACT 3-seed / 15-fold alignment")
    print("T4 inner OOF states        :", "15/15 VERIFIED" if t4_ready else "FAILED")
    print(
        "E2_150 preserved inner OOF :",
        "15/15 EXPLICITLY INDEXED" if seq_inner_ready else "NOT YET PROVEN",
    )
    print("Candidate artifacts scanned:", len(inventory))
    print()
    print("ATTEMPT5 ASYMMETRIC FUSION READINESS AUDIT: PASS")
    print("Readiness:", readiness_status)
    print("New model training : NONE")
    print("Threshold fitting  : NONE")
    print("Protected benchmark: NOT ACCESSED")
    print()
    print("Next:", next_action)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReadinessError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        raise SystemExit(2)
