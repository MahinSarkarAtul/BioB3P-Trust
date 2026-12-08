#!/usr/bin/env python3
from __future__ import annotations
import os, json, hashlib, tempfile, signal, time
from pathlib import Path

VERSION = "1.0"
SEEDS = [101, 202, 303, 404, 505]
FOLDS = [1,2,3,4,5]
RESULT_REL = Path("results/attempt5_frozen_surrogate_interpretability_v1_0")
AUDIT_REL = Path("audits/attempt5_frozen_surrogate_interpretability_v1_0")
LOCK_REL = Path("locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_INTERVENTION_CLOSURE_v220.json")
FUSION_REL = Path("cache/stage4b3b_fusion2121_v1/FUSED_RICHREP841_ESM650_1280_RAW_FLOAT32.npy")
FEATURE_NAMES_REL = Path("cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json")
CENSUS_DIR_REL = Path("audits/attempt5_xai_faithfulness_v1_1/historical_fidelity_census_v219")

class FinalInterpError(RuntimeError):
    pass

STOP_REQUESTED = False

def request_stop(signum=None, frame=None):
    global STOP_REQUESTED
    if not STOP_REQUESTED:
        STOP_REQUESTED = True
        print("\n[SAFE STOP REQUESTED] Current fold will finish and commit atomically, then the run will exit.", flush=True)

def install_signal_handlers():
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

def sha256_file(path: Path, chunk=1024*1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def atomic_json(path: Path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")

def locate_fold_dir(root: Path, seed: int, fold: int) -> Path:
    cands = [
        root / f"results/stage4b3d_t4_5seed_v1/checkpoints/seed_{seed:04d}/fold_{fold:02d}",
        root / f"results/stage4b3c_tabpfn26_v1/checkpoints/seed_{seed:04d}/fold_{fold:02d}",
    ]
    good = []
    for d in cands:
        if all((d/x).exists() for x in ("T4.json","T4.npz","T4_STATE.npz")):
            good.append(d)
    if not good:
        raise FinalInterpError(f"Missing frozen T4 checkpoint files for seed={seed} fold={fold}")
    # Prefer Stage4B3D when present; else Stage4B3C.
    return good[0]

def read_feature_names(path: Path):
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        names = obj
    elif isinstance(obj, dict):
        # tolerate common wrappers
        for k in ("feature_names","names","columns"):
            if k in obj and isinstance(obj[k], list):
                names = obj[k]; break
        else:
            raise FinalInterpError(f"Could not identify feature-name list in {path}")
    else:
        raise FinalInterpError(f"Unsupported feature-name JSON type in {path}")
    if len(names) != 2121:
        raise FinalInterpError(f"Expected 2121 fused feature names, got {len(names)}")
    return [str(x) for x in names]

def family_from_source_index(idx: int, name: str) -> str:
    if idx >= 841:
        return "ESM2"
    s = name.lower()
    checks = [
        ("AAC", ["aac"]),
        ("DPC", ["dpc", "dipeptide"]),
        ("CTDC", ["ctdc"]),
        ("CTDT", ["ctdt"]),
        ("CTDD", ["ctdd"]),
        ("PAAC", ["paac"]),
        ("QSOrder", ["qsorder","qso"]),
        ("APAAC", ["apaac"]),
        ("GAAC", ["gaac"]),
        ("Moran", ["moran"]),
        ("Geary", ["geary"]),
    ]
    for fam, keys in checks:
        if any(k in s for k in keys):
            return fam
    # Fail closed rather than silently mislabeling a RichRep feature.
    raise FinalInterpError(f"Could not map RichRep feature to family: idx={idx} name={name!r}")

def load_census_summary(root: Path):
    d = root / CENSUS_DIR_REL
    cands = sorted(d.glob("ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219*.json"))
    finals = []
    for p in cands:
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        if obj.get("classification") == "D1_DECISION_FIDELITY_FAILURE":
            finals.append((p,obj))
    if not finals:
        raise FinalInterpError("Required completed 25-fold fidelity census with D1_DECISION_FIDELITY_FAILURE not found.")
    p,obj = finals[-1]
    return p,obj

def config_fingerprint(root: Path) -> str:
    census_path, _ = load_census_summary(root)
    payload = {
        "version": VERSION,
        "fusion_sha256": sha256_file(root/FUSION_REL),
        "feature_names_sha256": sha256_file(root/FEATURE_NAMES_REL),
        "census_sha256": sha256_file(census_path),
        "surrogate": {
            "model":"XGBRegressor",
            "n_estimators":220,
            "max_depth":4,
            "learning_rate":0.05,
            "min_child_weight":1.0,
            "subsample":1.0,
            "colsample_bytree":1.0,
            "reg_lambda":1.0,
            "reg_alpha":0.0,
            "tree_method":"hist",
            "n_jobs":1,
            "random_state_formula":"100000 + seed*10 + fold",
        },
        "semantics":"Cross-fitted surrogate of frozen teacher probabilities; not exact TabPFN intervention XAI."
    }
    return sha256_text(canonical_json(payload))
