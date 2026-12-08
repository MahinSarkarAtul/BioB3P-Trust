#!/usr/bin/env python3
from __future__ import annotations

"""BioB3P-Trust XAI v1.1.6.1 historical-reproduction contract correction layer.

This module is an additive post-lock engineering correction. It imports the
hash-locked v1.1 scientific definitions and changes no XAI cohort, feature
family, perturbation estimand, statistical hypothesis, predictor, threshold,
calibration, seed choice, ensemble weight, or protected-test policy.

Its purpose is to make the already-locked XAI protocol executable with the
actual historical Stage4B3C/D T4 lineage and to fail closed on every provenance,
schema, model-fidelity, or prediction-context issue before scientific XAI output.
"""

import gc
import hashlib
import importlib.metadata as md
import importlib.util
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import attempt5_xai_common_v1_1 as P
from attempt5_xai_common_v1_1 import *  # noqa: F401,F403 - frozen scientific definitions

VERSION = "1.1.6.1"
V114_CONSOLIDATED_AMEND_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.4.json"
)
V115_CONSOLIDATED_AMEND_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.5.json"
)
V116_CONSOLIDATED_AMEND_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.6.json"
)
CONSOLIDATED_AMEND_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.6.1.json"
)
# v1.1.6.1 reuses the already-PASS v1.1.5 exhaustive no-fit preflight. The
# correction changes only the model-reproduction eligibility criterion; it does
# not change split/MI700/D1/no-fit validation semantics.
PREFLIGHT_REL = Path(
    "audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_NOFIT_PREFLIGHT_v1.1.5.json"
)
PREFLIGHT_FOLD_REL = Path("audits/attempt5_xai_faithfulness_v1_1/preflight_v1_1_5/folds")
CANARY_REL = Path(
    "audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_HISTORICAL_RUNTIME_CANARY_v1.1.6.1.json"
)
HIST_FIDELITY_DIAG_REL = Path(
    "audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_HISTORICAL_FIDELITY_DIAGNOSTIC_v1.1.5.json"
)
ORIGINAL_RUNNER_DIAG_REL = Path(
    "audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_ORIGINAL_RUNNER_REPRO_DIAGNOSTIC_v1.1.5.json"
)
PRIMARY_Q1_V116_REL = P.REPORT_REL / "ATTEMPT5_XAI_PRIMARY_Q1_CLOSURE_v1.1.6.1.json"
PRIMARY_FREEZE_V116_REL = Path(f"locks/{P.STAGE}/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.6.1.json")
PROTECTED_AUDIT_V116_REL = P.AUDIT_REL / "ATTEMPT5_XAI_PROTECTED_CONFIRMATORY_AUDIT_v1.1.6.1.json"
FINAL_Q1_V116_REL = P.REPORT_REL / "ATTEMPT5_XAI_FINAL_Q1_CLOSURE_v1.1.6.1.json"

V112_AMEND_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.2.json"
)
V113_AMEND_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.3.json"
)
EXPECTED_PARENT_PROTOCOL_PAYLOAD = "04577f41f24cbef70754641fdfb008917070bc9d7b9865bb3ce9fe26d71654a9"
EXPECTED_V112_PAYLOAD = "8cd0682e1d36a33f70139a9e55c12f6748496e8aa114b2c6f1360f8c002f02c6"
EXPECTED_V113_PAYLOAD = "ffa900e5492a77b9b63e257f296f018252707811effb3dc721e5899bb9f57a52"
EXPECTED_V115_AMEND_PAYLOAD = "ee849cc832552e0ac2b00261c8e912859a78be101169e197897eeab3d22617f0"
EXPECTED_V116_AMEND_PAYLOAD = "5785e4917fe17923718556fdeadf25a06ecaf64f5f6a765bd763899f6c847d97"
EXPECTED_V115_PREFLIGHT_PAYLOAD = "e5e1a1c2c1b0271d31c6f483be34e49820c509c9ab328e84c24dec5523091fd5"
EXPECTED_HIST_FIDELITY_DIAG_PAYLOAD = "dad08898cf08ac8ab99d370be30dc1435742b79d52a66f9c2ab278398d221703"
EXPECTED_ORIGINAL_RUNNER_DIAG_PAYLOAD = "f4e6d39a28ab9299768bd92a87076109b5ef32a940f7b632e399bce866c7b138"

HIST_LOCK_REL = Path("locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json")
HIST_STAGE4B3C_LOCK_REL = Path("locks/stage4b3c_tabpfn_v1/STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json")
HIST_RUNNER29_REL = Path("code/29_stage4b3c_nested_tabpfn26_v1.py")
HIST_RUNNER32_REL = Path("code/32_stage4b3d_t4_5seed_confirm_v1.py")
EXPECTED_STAGE4B3C_EXEC_SHA = "8d059d6fcc75aaddcb451d42581fdb2b43bfb137f276793ecd700afaf5db8324"
EXPECTED_STAGE4B3D_EXEC_SHA = "9e040c661f2f26827d18c5050e68688845047f2441acef4ad3c5b9f2ea212e8e"
EXPECTED_RUNNER29_SHA = "81127e6d0d70c9612b1e5e131087aa39c88544069d1ea4ca0cad63e7e445d6ff"
EXPECTED_RUNNER32_SHA = "b43aab6f8d9507ff886f245e60db554d9b8b6000c3c6e66de629eb8c92d4cd9b"

HIST_TABPFN_VERSION = "7.1.1"
CURRENT_DEPLOY_TABPFN_VERSION = "8.4.0"
HIST_MI_TAG = 5201
HIST_INNER_MI_TAG = 4201
HIST_MODEL_TAG = 9101
HIST_INNER_MODEL_TAG = 7101
HIST_N_ESTIMATORS = 8
HIST_FIDELITY_LOCK_TOL = float(P.BASELINE_PROB_TOL)  # frozen historical contract = 0.005
# v1.1.5 introduced 1e-4 before XAI results. 191D/191E proved that even the
# exact original hash-locked Stage4B3D runner, with byte-identical MI700 matrices
# and matching constructor state, reproduces the same 0.00433488562703 offset
# under today's reconstructed historical runtime. Therefore 1e-4 is retired as
# unsupported by the historical execution contract; this is a pre-result
# technical correction, not a scientific estimand or predictor change.
RETIRED_UNSUPPORTED_XAI_TOL = 1e-4
HIST_PRIMARY_REQUIRED_TOL = HIST_FIDELITY_LOCK_TOL
QUERY_CONTEXT_TOL = 1e-6  # unchanged technical validity gate for XAI invocation equivalence
XAI_PREDICT_BATCH_MAX = 900  # used only after query-context invariance PASS

# Exact Stage4B3D software schema from the immutable historical lock.
HIST_LOCK_SOFTWARE_FIELDS = {
    "python", "numpy", "pandas", "platform", "scikit_learn",
    "tabpfn_distribution", "torch", "cuda_runtime",
}
# Historically recorded values that must also match the compatibility runtime.
# The historical platform string is provenance-bound by the lock self-hash, but a
# later kernel build is not required for numerical reconstruction.
HIST_RUNTIME_MATCH_EXPECTED = {
    "python": "3.10.19",
    "numpy": "1.26.4",
    "pandas": "2.3.3",
    "scikit_learn": "1.7.2",
    "torch": "2.7.0+cu128",
    "cuda_runtime": "12.8",
    "tabpfn_distribution": "7.1.1",
}
# SciPy is required by the current XAI runtime but was NOT a Stage4B3D lock field.
CURRENT_HIST_XAI_COMPAT_EXPECTED = {
    **HIST_RUNTIME_MATCH_EXPECTED,
    "scipy": "1.15.2",
}

D1_EXACT_REL = P.INPUT_REL / "XAI_EXACT_D1_THRESHOLDS_25FOLD.csv"


def historical_stable_seed(*parts: int) -> int:
    text = "|".join(str(int(x)) for x in parts)
    v = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    return int(v % 2_000_000_000 + 1)


def historical_index_hash(idx: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def safe_dynamic_import(path: Path, name: str):
    """File import with Python-3.10 @dataclass-safe sys.modules semantics."""
    path = require(path, name)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise XAIError(f"Cannot import project module: {path}")
    mod = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return mod


def _canonical_tree_hash(root: Path) -> str:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise XAIError(f"Runtime overlay directory missing: {root}")
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    if not files:
        raise XAIError(f"Runtime overlay is empty: {root}")
    for p in files:
        rel = p.relative_to(root).as_posix().encode()
        h.update(len(rel).to_bytes(8, "big")); h.update(rel)
        h.update(bytes.fromhex(sha256_file(p)))
    return h.hexdigest()


def overlay_metadata(overlay: Path) -> dict[str, Any]:
    overlay = overlay.expanduser().resolve()
    tab_dir = overlay / "tabpfn"
    if not (tab_dir / "__init__.py").is_file():
        raise XAIError(f"Historical overlay does not contain tabpfn package: {overlay}")
    infos = sorted(overlay.glob("tabpfn-*.dist-info/METADATA"))
    if len(infos) != 1:
        raise XAIError(f"Expected one tabpfn dist-info METADATA in overlay, found {len(infos)}")
    version = None
    for line in infos[0].read_text(errors="replace").splitlines():
        if line.startswith("Version:"):
            version = line.split(":", 1)[1].strip(); break
    if version != HIST_TABPFN_VERSION:
        raise XAIError(f"Historical overlay version drift: {version!r} != {HIST_TABPFN_VERSION!r}")
    return {
        "path": str(overlay),
        "tabpfn_version": version,
        "tree_sha256": _canonical_tree_hash(overlay),
        "size_bytes": int(sum(p.stat().st_size for p in overlay.rglob("*") if p.is_file())),
    }


def verify_prior_amendment_file(root: Path, rel: Path, expected_payload: str, status: str) -> dict:
    obj = read_json(require(root / rel, str(rel)))
    verify_self_hash(obj, "amendment_payload_sha256")
    if obj.get("amendment_payload_sha256") != expected_payload:
        raise XAIError(f"Prior amendment payload drift: {rel}")
    if obj.get("status") != status:
        raise XAIError(f"Prior amendment status drift: {rel}: {obj.get('status')!r}")
    return obj


def verify_parent_chain(root: Path) -> tuple[dict, dict, dict]:
    parent = P.load_protocol(root)
    if parent.get("lock_payload_sha256") != EXPECTED_PARENT_PROTOCOL_PAYLOAD:
        raise XAIError("Unexpected parent XAI v1.1 protocol payload")
    a112 = verify_prior_amendment_file(
        root, V112_AMEND_REL, EXPECTED_V112_PAYLOAD,
        "XAI_RUNTIME_LINEAGE_TECHNICAL_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS",
    )
    a113 = verify_prior_amendment_file(
        root, V113_AMEND_REL, EXPECTED_V113_PAYLOAD,
        "XAI_DYNAMIC_IMPORT_TECHNICAL_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS",
    )
    return parent, a112, a113


def verify_historical_reproduction_diagnostics(root: Path) -> dict:
    d1 = read_json(require(root / HIST_FIDELITY_DIAG_REL, "191D historical-fidelity diagnostic"))
    verify_self_hash(d1, "payload_sha256")
    if d1.get("payload_sha256") != EXPECTED_HIST_FIDELITY_DIAG_PAYLOAD:
        raise XAIError("191D diagnostic payload drift")
    if d1.get("status") != "DIAGNOSTIC_COMPLETE" or d1.get("diagnostic_classification") != "STABLE_SYSTEMATIC_HISTORICAL_OFFSET":
        raise XAIError("191D diagnostic classification/status drift")
    if float(d1.get("across_fresh_refits", {}).get("max_pairwise_abs_delta", math.inf)) != 0.0:
        raise XAIError("191D no longer proves exact fresh-refit determinism")
    if d1.get("scientific_xai_outputs_written") is not False or d1.get("protected_benchmark_accessed") is not False:
        raise XAIError("191D diagnostic safety boundary drift")

    d2 = read_json(require(root / ORIGINAL_RUNNER_DIAG_REL, "191E original-runner reproduction diagnostic"))
    verify_self_hash(d2, "payload_sha256")
    if d2.get("payload_sha256") != EXPECTED_ORIGINAL_RUNNER_DIAG_PAYLOAD:
        raise XAIError("191E diagnostic payload drift")
    if d2.get("status") != "DIAGNOSTIC_COMPLETE" or d2.get("classification") != "ORIGINAL_RUNNER_SAME_OFFSET_TODAY":
        raise XAIError("191E diagnostic classification/status drift")
    ie = d2.get("input_equivalence", {})
    if ie.get("selected_indices_exact") is not True or ie.get("train_array_exact") is not True or ie.get("val_array_exact") is not True:
        raise XAIError("191E does not prove exact original-vs-XAI MI700 matrix equivalence")
    if d2.get("constructor", {}).get("equal") is not True:
        raise XAIError("191E original-vs-XAI TabPFN constructor mismatch")
    rr = d2.get("original_runner_vs_authoritative", {})
    mx = float(rr.get("max_abs_delta", math.inf))
    if not (mx <= HIST_FIDELITY_LOCK_TOL and mx > RETIRED_UNSUPPORTED_XAI_TOL):
        raise XAIError("191E probability offset no longer supports the pre-result gate correction")
    if rr.get("d1_hard_mismatch_count") != 0:
        raise XAIError("191E original runner does not preserve exact D1 hard decisions")
    if d2.get("prior_191d", {}).get("payload_sha256") != d1.get("payload_sha256"):
        raise XAIError("191E -> 191D diagnostic binding drift")
    if d2.get("scientific_xai_outputs_written") is not False or d2.get("protected_benchmark_accessed") is not False:
        raise XAIError("191E diagnostic safety boundary drift")
    return {"191D": d1, "191E": d2}


def _verified_inherited_v116_parent(root: Path) -> dict:
    """Return v1.1.6 with the v1.1.4 runtime/provenance fields inherited through v1.1.5.

    v1.1.5 is an additive amendment and intentionally does not duplicate the
    v1.1.4 historical_runtime_overlay object. v1.1.6.0 accidentally merged the
    raw v1.1.5 JSON directly, which dropped that inherited field. This helper
    reconstructs the authoritative read-only chain explicitly: v1.1.4 ->
    v1.1.5 -> v1.1.6.
    """
    a114 = read_json(require(root / V114_CONSOLIDATED_AMEND_REL, "v1.1.4 consolidated amendment"))
    verify_self_hash(a114, "amendment_payload_sha256")

    a115 = read_json(require(root / V115_CONSOLIDATED_AMEND_REL, "v1.1.5 pre-result hardening amendment"))
    verify_self_hash(a115, "amendment_payload_sha256")
    if a115.get("amendment_payload_sha256") != EXPECTED_V115_AMEND_PAYLOAD:
        raise XAIError("Unexpected v1.1.5 parent amendment payload")
    if a115.get("parent_v1_1_4_amendment_payload_sha256") != a114.get("amendment_payload_sha256"):
        raise XAIError("v1.1.5 -> v1.1.4 amendment binding drift")

    merged115 = dict(a114)
    merged115.update(a115)
    merged115["parent_v1_1_4"] = a114
    if not isinstance(merged115.get("historical_runtime_overlay"), dict):
        raise XAIError("Inherited v1.1.4 historical runtime overlay missing after v1.1.5 merge")

    a116 = read_json(require(root / V116_CONSOLIDATED_AMEND_REL, "v1.1.6 historical-reproduction contract amendment"))
    verify_self_hash(a116, "amendment_payload_sha256")
    if a116.get("amendment_payload_sha256") != EXPECTED_V116_AMEND_PAYLOAD:
        raise XAIError("Unexpected v1.1.6 parent amendment payload")
    if a116.get("parent_v1_1_5_amendment_payload_sha256") != a115.get("amendment_payload_sha256"):
        raise XAIError("v1.1.6 -> v1.1.5 amendment binding drift")

    merged116 = dict(merged115)
    merged116.update(a116)
    merged116["parent_v1_1_5"] = a115
    merged116["parent_v1_1_4"] = a114
    return merged116


def verify_consolidated_amendment(root: Path) -> dict:
    obj = read_json(require(root / CONSOLIDATED_AMEND_REL, "v1.1.6.1 runtime-overlay inheritance hotfix amendment"))
    verify_self_hash(obj, "amendment_payload_sha256")
    if obj.get("status") != "XAI_PRERESULT_RUNTIME_OVERLAY_INHERITANCE_HOTFIX_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS":
        raise XAIError("v1.1.6.1 hotfix amendment status invalid")

    parent = _verified_inherited_v116_parent(root)
    if obj.get("parent_v1_1_6_amendment_payload_sha256") != EXPECTED_V116_AMEND_PAYLOAD:
        raise XAIError("v1.1.6.1 -> v1.1.6 amendment binding drift")
    if obj.get("scientific_estimand_changed") is not False or obj.get("predictor_changed") is not False:
        raise XAIError("v1.1.6.1 hotfix illegally changes scientific estimand/predictor")
    if obj.get("historical_reproduction_contract_changed") is not False:
        raise XAIError("v1.1.6.1 illegally changes the v1.1.6 reproduction contract")
    if obj.get("runtime_overlay_inheritance_fixed") is not True:
        raise XAIError("v1.1.6.1 runtime-overlay inheritance fix flag missing")

    diags = verify_historical_reproduction_diagnostics(root)
    if obj.get("historical_fidelity_diagnostic_payload_sha256") != diags["191D"].get("payload_sha256"):
        raise XAIError("v1.1.6.1 amendment -> 191D binding drift")
    if obj.get("original_runner_diagnostic_payload_sha256") != diags["191E"].get("payload_sha256"):
        raise XAIError("v1.1.6.1 amendment -> 191E binding drift")

    merged = dict(parent)
    merged.update(obj)
    merged["parent_v1_1_6"] = parent
    merged["historical_reproduction_diagnostics"] = diags
    ov = merged.get("historical_runtime_overlay")
    if not isinstance(ov, dict) or not str(ov.get("path", "")).strip():
        raise XAIError("Historical runtime overlay was not preserved through the v1.1.6.1 amendment chain")
    return merged


def load_protocol(root: Path) -> dict:
    parent, a112, a113 = verify_parent_chain(root)
    a1161 = verify_consolidated_amendment(root)
    out = dict(parent)
    out["technical_amendment_v1_1_2"] = a112
    out["technical_amendment_v1_1_3"] = a113
    out["technical_amendment_v1_1_6_1"] = a1161
    return out

def load_historical_lock(root: Path) -> dict:
    obj = read_json(require(root / HIST_LOCK_REL, "Stage4B3D historical execution lock"))
    stored = obj.get("execution_lock_sha256")
    body = dict(obj); body.pop("execution_lock_sha256", None)
    if stored != canonical_hash(body) or stored != EXPECTED_STAGE4B3D_EXEC_SHA:
        raise XAIError("Historical Stage4B3D execution-lock self-hash drift")
    sw = obj.get("software", {})
    if set(sw) != HIST_LOCK_SOFTWARE_FIELDS:
        raise XAIError(f"Historical Stage4B3D software schema drift: {sorted(sw)} != {sorted(HIST_LOCK_SOFTWARE_FIELDS)}")
    for key, expected in HIST_RUNTIME_MATCH_EXPECTED.items():
        if str(sw[key]) != str(expected):
            raise XAIError(f"Historical software lineage drift for {key}: {sw[key]!r} != {expected!r}")
    # Platform is still historically bound by the immutable lock self-hash, but is
    # deliberately not required to equal the current kernel/platform string.
    tp = obj.get("tabpfn", {})
    expected_tab = {
        "package_version": "7.1.1",
        "model_version": "v2.6",
        "scientific_device": "cuda",
        "scientific_n_estimators": 8,
        "scientific_fit_mode": "low_memory",
        "scientific_memory_saving_mode": True,
        "scientific_inference_precision": "auto",
        "ignore_pretraining_limits": False,
        "balance_probabilities": False,
        "average_before_softmax": False,
        "validation_prediction_batching": "FORBIDDEN",
        "checkpoint_sha256": EXPECTED_V26_SHA,
    }
    for key, expected in expected_tab.items():
        if tp.get(key) != expected:
            raise XAIError(f"Historical T4 TabPFN lock drift for {key}: {tp.get(key)!r} != {expected!r}")
    if obj.get("survivor") != {"id": "T4", "k": 700, "representation": "Fusion2121", "sampling": "full"}:
        raise XAIError("Historical T4 survivor definition drift")
    if obj.get("dataset", {}).get("dataset_signature_sha256") != "a958c71c2907572b6607d78d4a4a1322b386a44333223bf4b77c546f2638c96d":
        raise XAIError("Historical Stage4B3D dataset signature drift")
    return obj


def historical_runtime_versions(root: Path) -> dict[str, Any]:
    import scipy
    import sklearn
    import torch
    import tabpfn

    out = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "tabpfn_distribution": md.version("tabpfn"),
        "tabpfn_import_path": str(Path(tabpfn.__file__).resolve()),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for key, expected in CURRENT_HIST_XAI_COMPAT_EXPECTED.items():
        if str(out.get(key)) != str(expected):
            raise XAIError(f"Historical-XAI compatibility runtime mismatch {key}: {out.get(key)!r} != {expected!r}")
    if not out["cuda_available"]:
        raise XAIError("Historical T4 reconstruction requires CUDA")
    amend = verify_consolidated_amendment(root)
    ov = amend.get("historical_runtime_overlay", {})
    overlay = Path(str(ov.get("path", ""))).expanduser().resolve()
    current_meta = overlay_metadata(overlay)
    if current_meta["tree_sha256"] != ov.get("tree_sha256"):
        raise XAIError("Historical TabPFN overlay tree hash drift")
    if not Path(out["tabpfn_import_path"]).is_relative_to(overlay):
        raise XAIError(
            f"tabpfn 7.1.1 is not being imported from the locked lightweight overlay: {out['tabpfn_import_path']}"
        )
    return out


def current_deployment_runtime_versions() -> dict[str, Any]:
    import torch
    import tabpfn
    version = md.version("tabpfn")
    path = str(Path(tabpfn.__file__).resolve())
    if version != CURRENT_DEPLOY_TABPFN_VERSION:
        raise XAIError(
            f"Protected confirmatory XAI must run under current deployment TabPFN {CURRENT_DEPLOY_TABPFN_VERSION}, found {version}. "
            "Run without the historical PYTHONPATH overlay."
        )
    if ".runtime_overlays/tabpfn_7_1_1" in path:
        raise XAIError("Historical TabPFN overlay is active during protected confirmatory XAI")
    if not torch.cuda.is_available():
        raise XAIError("CUDA unavailable for protected confirmatory XAI")
    return {"tabpfn_distribution": version, "tabpfn_import_path": path, "torch": str(torch.__version__), "cuda": str(torch.version.cuda), "gpu": torch.cuda.get_device_name(0)}


def load_bio_historical(root: Path):
    load_protocol(root)
    bio = safe_dynamic_import(root / BIO_COMMON_REL, "attempt5_biofusion_common_v1_2_for_xai_v115_hist")
    bundle = bio.load_data(root, True)  # deliberately do NOT call helper check_env(): it encodes current 8.4 deployment env
    env = historical_runtime_versions(root)
    ck = bio.find_v26_checkpoint()
    if sha256_file(ck) != EXPECTED_V26_SHA:
        raise XAIError("Frozen TabPFN V2.6 checkpoint drift")
    load_historical_lock(root)
    return bio, bundle, env, ck


def load_bio_current(root: Path):
    load_protocol(root)
    current_deployment_runtime_versions()
    bio = safe_dynamic_import(root / BIO_COMMON_REL, "attempt5_biofusion_common_v1_2_for_xai_v115_current")
    bundle = bio.load_data(root, True)
    env = bio.check_env()
    ck = bio.find_v26_checkpoint()
    if sha256_file(ck) != EXPECTED_V26_SHA:
        raise XAIError("Frozen TabPFN V2.6 checkpoint drift")
    return bio, bundle, env, ck


def historical_final_paths(root: Path, seed: int, fold: int) -> tuple[Path, Path]:
    stage = "stage4b3c_tabpfn26_v1" if int(seed) in HISTORICAL_SEEDS else "stage4b3d_t4_5seed_v1"
    base = root / f"results/{stage}/checkpoints/seed_{int(seed):04d}/fold_{int(fold):02d}"
    return require(base / "T4.json", "historical T4 final JSON"), require(base / "T4.npz", "historical T4 final NPZ")


def historical_state_paths(root: Path, seed: int, fold: int) -> tuple[Path, Path]:
    stage = "stage4b3c_tabpfn26_v1" if int(seed) in HISTORICAL_SEEDS else "stage4b3d_t4_5seed_v1"
    base = root / f"results/{stage}/checkpoints/seed_{int(seed):04d}/fold_{int(fold):02d}"
    return require(base / "T4_STATE.json", "historical T4 state JSON"), require(base / "T4_STATE.npz", "historical T4 state NPZ")


def _expected_exec_sha(seed: int) -> str:
    return EXPECTED_STAGE4B3C_EXEC_SHA if int(seed) in HISTORICAL_SEEDS else EXPECTED_STAGE4B3D_EXEC_SHA


def historical_fusion_view(bio, bundle, tr: np.ndarray, va: np.ndarray, seed: int, fold: int):
    tr = np.asarray(tr, dtype=int); va = np.asarray(va, dtype=int)
    xtr_raw = np.asarray(bundle.X_fusion[tr])
    xva_raw = np.asarray(bundle.X_fusion[va])
    ytr = np.asarray(bundle.y[tr], np.int8)
    imp = SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)
    xtr = imp.fit_transform(xtr_raw); xva = imp.transform(xva_raw)
    if not np.isfinite(xtr).all() or not np.isfinite(xva).all():
        raise XAIError("Non-finite values remain after historical NaN->0")
    var = VarianceThreshold(threshold=0.0)
    xtr = var.fit_transform(xtr); xva = var.transform(xva)
    kept = np.flatnonzero(var.get_support())
    if xtr.shape[1] < 700:
        raise XAIError("Historical variance filter left fewer than 700 features")
    scaler = StandardScaler()
    xtr = scaler.fit_transform(xtr); xva = scaler.transform(xva)
    mi_seed = historical_stable_seed(seed, fold, HIST_MI_TAG)
    mi = mutual_info_classif(xtr, ytr, random_state=int(mi_seed))
    if not np.isfinite(mi).all():
        raise XAIError("Historical mutual_info_classif produced non-finite values")
    order_local = np.lexsort((kept, -mi))
    top_local = order_local[:700]
    top_original = kept[top_local].astype(int)
    names = [str(bundle.fusion_names[i]) for i in top_original]
    view = bio.View(
        np.asarray(xtr[:, top_local], dtype=np.float32),
        np.asarray(xva[:, top_local], dtype=np.float32),
        top_original,
        names,
        int(len(kept)),
    )
    return view, int(mi_seed)


def target_threshold_exact(y: np.ndarray, p: np.ndarray, pi: float = 0.5) -> tuple[float, dict[str, Any]]:
    y = np.asarray(y, np.int8); p = np.asarray(p, float)
    if y.shape != p.shape or y.ndim != 1:
        raise XAIError("Threshold arrays must be same-shape 1D")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise XAIError("Invalid threshold probabilities")
    if set(np.unique(y)) != {0, 1}:
        raise XAIError("Threshold selection requires both classes")
    order = np.argsort(-p, kind="mergesort"); ps = p[order]; ys = y[order]
    cum_tp = np.cumsum(ys == 1, dtype=np.int64); cum_fp = np.cumsum(ys == 0, dtype=np.int64)
    total_pos = int((y == 1).sum()); total_neg = int((y == 0).sum())
    group_end = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    thresholds = ps[group_end].astype(float)
    tp = cum_tp[group_end].astype(float); fp = cum_fp[group_end].astype(float)
    fn = float(total_pos) - tp; tn = float(total_neg) - fp
    sens = tp / float(total_pos); spec = tn / float(total_neg)
    thresholds = np.r_[np.nextafter(float(ps[0]), math.inf), thresholds]
    sens = np.r_[0.0, sens]; spec = np.r_[1.0, spec]
    ttp = pi * sens; tfn = pi * (1.0 - sens); ttn = (1.0 - pi) * spec; tfp = (1.0 - pi) * (1.0 - spec)
    num = ttp * ttn - tfp * tfn
    den = np.sqrt((ttp + tfp) * (ttp + tfn) * (ttn + tfp) * (ttn + tfn))
    tmcc = np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)
    best_i = None; best_key = None
    for i, t in enumerate(thresholds):
        key = (float(tmcc[i]), -abs(float(t) - 0.5), -float(t))
        if best_key is None or key > best_key:
            best_key = key; best_i = i
    if best_i is None:
        raise XAIError("Target-prior threshold selection failed")
    return float(thresholds[best_i]), {
        "candidate_count": int(len(thresholds)),
        "target_mcc": float(tmcc[best_i]),
        "sensitivity": float(sens[best_i]),
        "specificity": float(spec[best_i]),
        "boundary_rule": "exact observed score boundaries; >max all-negative sentinel",
        "tie_break": "higher target-MCC, then closer to 0.5, then lower threshold",
    }


def _read_exact_d1_lock(root: Path) -> pd.DataFrame:
    """Read the exact D1 lock without allowing a CSV parser to quantize binary64 decimals.

    The hexadecimal column is authoritative.  Decimal text is retained as text and
    independently round-tripped with Python float() as an integrity check.
    """
    path = require(root / D1_EXACT_REL, "locked exact D1 threshold table")
    locked = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"seed", "outer_fold", "threshold_full_precision", "threshold_hex"}
    missing = required - set(locked.columns)
    if missing:
        raise XAIError(f"Locked exact D1 threshold schema missing {sorted(missing)}")
    return locked


def _validate_locked_binary64_decimal(decimal_text: str, locked_hex: str, *, seed: int, fold: int) -> float:
    try:
        from_hex = float.fromhex(str(locked_hex))
        from_decimal = float(str(decimal_text))
    except (TypeError, ValueError) as e:
        raise XAIError(f"Invalid locked D1 threshold representation seed={seed} fold={fold}: {e}") from e
    if from_hex.hex() != str(locked_hex):
        raise XAIError(f"Non-canonical locked D1 hexadecimal threshold seed={seed} fold={fold}: {locked_hex}")
    if from_decimal.hex() != str(locked_hex):
        raise XAIError(
            f"Locked D1 decimal/hex disagreement seed={seed} fold={fold}: "
            f"decimal={decimal_text!r} -> {from_decimal.hex()} hex={locked_hex}"
        )
    return from_hex

def exact_d1_threshold(bundle, root: Path, seed: int, fold: int, tr: np.ndarray) -> tuple[float, str, dict]:
    js, npz = historical_state_paths(root, seed, fold)
    state = read_json(js)
    if state.get("outer_train_hash") != historical_index_hash(tr):
        raise XAIError(f"Historical T4 state outer-train hash mismatch seed={seed} fold={fold}")
    if state.get("execution_lock_sha256") != _expected_exec_sha(seed):
        raise XAIError(f"Historical T4 state execution-lock mismatch seed={seed} fold={fold}")
    if state.get("branch", {}).get("id") != "T4":
        raise XAIError(f"Historical T4 state branch mismatch seed={seed} fold={fold}")
    with np.load(npz, allow_pickle=False) as z:
        if set(z.files) < {"inner_oof", "inner_done"}:
            raise XAIError(f"Historical T4 state NPZ schema missing arrays seed={seed} fold={fold}")
        inner_oof = np.asarray(z["inner_oof"], float)
        inner_done = np.asarray(z["inner_done"], np.int8)
    if inner_oof.shape != (len(tr),) or inner_done.shape != (3,) or not np.array_equal(inner_done, np.ones(3, np.int8)):
        raise XAIError(f"Historical T4 inner state incomplete seed={seed} fold={fold}")
    if not np.isfinite(inner_oof).all() or np.any((inner_oof < 0) | (inner_oof > 1)):
        raise XAIError(f"Historical T4 inner probabilities invalid seed={seed} fold={fold}")
    threshold, meta = target_threshold_exact(bundle.y[tr], inner_oof, TARGET_PRIOR)
    locked = _read_exact_d1_lock(root)
    try:
        seed_col = locked["seed"].map(int)
        fold_col = locked["outer_fold"].map(int)
    except ValueError as e:
        raise XAIError(f"Locked exact D1 threshold seed/fold columns are not integral: {e}") from e
    row = locked[(seed_col == int(seed)) & (fold_col == int(fold))]
    if len(row) != 1:
        raise XAIError(f"Locked exact D1 threshold row missing/duplicate seed={seed} fold={fold}")
    decimal_text = str(row.iloc[0]["threshold_full_precision"]).strip()
    locked_hex = str(row.iloc[0]["threshold_hex"]).strip()
    locked_t = _validate_locked_binary64_decimal(decimal_text, locked_hex, seed=seed, fold=fold)
    if float(threshold).hex() != locked_hex:
        raise XAIError(
            f"Exact D1 full-precision threshold drift seed={seed} fold={fold}: "
            f"reconstructed={threshold.hex()} locked={locked_hex}"
        )
    return float(threshold), locked_hex, meta


def authoritative_t4_prob(bundle, seed: int, fold: int, rows: np.ndarray, require_full_fold: bool = False) -> np.ndarray:
    q = bundle.t4_oof[(bundle.t4_oof.seed.astype(int) == int(seed)) & (bundle.t4_oof.outer_fold.astype(int) == int(fold))].copy()
    if q.duplicated("row_index").any():
        raise XAIError("Authoritative T4 OOF duplicate row_index within fold")
    g = q.set_index(q.row_index.astype(int))
    requested = list(map(int, np.asarray(rows, int).tolist()))
    if len(requested) != len(set(requested)):
        raise XAIError("Requested T4 OOF rows contain duplicates")
    available = set(map(int, g.index.tolist()))
    if require_full_fold and set(requested) != available:
        raise XAIError("Authoritative T4 OOF full-fold coverage drift")
    if not set(requested).issubset(available):
        raise XAIError("Requested T4 OOF rows escape authoritative outer fold")
    return np.asarray([float(g.loc[i, "probability"]) for i in requested], float)


def load_historical_final(root: Path, bundle, seed: int, fold: int, tr: np.ndarray, va: np.ndarray) -> dict[str, Any]:
    amendment = verify_consolidated_amendment(root)
    js, npz = historical_final_paths(root, seed, fold)
    for p in (js, npz):
        rel = str(p.relative_to(root))
        wanted = amendment.get("historical_final_sha256", {}).get(rel)
        if wanted is None or sha256_file(p) != wanted:
            raise XAIError(f"Historical final hash binding missing/drifted: {rel}")
    obj = read_json(js)
    if obj.get("status") != "PASS" or obj.get("branch", {}).get("id") != "T4":
        raise XAIError(f"Historical T4 final metadata invalid seed={seed} fold={fold}")
    if obj.get("execution_lock_sha256") != _expected_exec_sha(seed):
        raise XAIError(f"Historical T4 final execution-lock mismatch seed={seed} fold={fold}")
    if obj.get("outer_train_hash") != historical_index_hash(tr) or obj.get("outer_val_hash") != historical_index_hash(va):
        raise XAIError(f"Historical T4 final split hash mismatch seed={seed} fold={fold}")
    model_seed = historical_stable_seed(seed, fold, HIST_MODEL_TAG)
    if int(obj.get("model_seed", -1)) != model_seed:
        raise XAIError(f"Historical T4 outer model seed mismatch seed={seed} fold={fold}")
    if int(obj.get("feature_count_model", -1)) != 700 or int(obj.get("outer_train_rows_model", -1)) != len(tr):
        raise XAIError(f"Historical T4 final model size/training rows drift seed={seed} fold={fold}")
    with np.load(npz, allow_pickle=False) as z:
        required = {"outer_val_indices", "outer_probabilities", "outer_pred_labels", "selected_source_indices"}
        if not required.issubset(z.files):
            raise XAIError(f"Historical T4 final NPZ schema missing {sorted(required-set(z.files))} seed={seed} fold={fold}")
        va_saved = np.asarray(z["outer_val_indices"], np.int64)
        p_saved = np.asarray(z["outer_probabilities"], float)
        pred_saved = np.asarray(z["outer_pred_labels"], np.int8)
        selected_saved = np.asarray(z["selected_source_indices"], np.int64)
        npz_arrays = tuple(sorted(z.files))
    if not np.array_equal(va_saved, np.asarray(va, np.int64)):
        raise XAIError(f"Historical T4 final validation indices drift seed={seed} fold={fold}")
    if p_saved.shape != (len(va),) or pred_saved.shape != (len(va),) or selected_saved.shape != (700,):
        raise XAIError(f"Historical T4 final NPZ shape drift seed={seed} fold={fold}")
    if not np.isfinite(p_saved).all() or np.any((p_saved < 0) | (p_saved > 1)):
        raise XAIError(f"Historical T4 saved probabilities invalid seed={seed} fold={fold}")
    names = [str(bundle.fusion_names[i]) for i in selected_saved]
    if list(map(str, obj.get("selected_feature_names", []))) != names:
        raise XAIError(f"Historical selected feature-name mapping drift seed={seed} fold={fold}")
    ref = authoritative_t4_prob(bundle, seed, fold, va, require_full_fold=True)
    saved_delta = np.abs(p_saved - ref)
    if float(saved_delta.max()) > 1e-12:
        raise XAIError(f"Historical final NPZ vs authoritative OOF mismatch seed={seed} fold={fold}: {saved_delta.max():.6g}")
    hist_threshold = float(obj.get("inner_threshold"))
    if not np.array_equal((p_saved >= hist_threshold).astype(np.int8), pred_saved):
        raise XAIError(f"Historical final stored prediction labels drift seed={seed} fold={fold}")
    return {
        "json": obj, "prob": p_saved, "pred": pred_saved, "selected": selected_saved,
        "model_seed": model_seed, "npz_arrays": npz_arrays, "saved_vs_oof_max_abs_delta": float(saved_delta.max()),
    }


def preflight_fold_lineage(bio, bundle, root: Path, seed: int, fold: int, tr: np.ndarray, va: np.ndarray, reconstruct_mi: bool = True) -> dict[str, Any]:
    tr = np.asarray(tr, int); va = np.asarray(va, int)
    saved = load_historical_final(root, bundle, seed, fold, tr, va)
    threshold, threshold_hex, threshold_meta = exact_d1_threshold(bundle, root, seed, fold, tr)
    observed = bundle.t4_oof[(bundle.t4_oof.seed.astype(int) == seed) & (bundle.t4_oof.outer_fold.astype(int) == fold)]
    if set(observed.row_index.astype(int)) != set(map(int, va)):
        raise XAIError(f"Authoritative OOF outer split mismatch seed={seed} fold={fold}")
    out = {
        "seed": int(seed), "outer_fold": int(fold), "outer_train_rows": int(len(tr)), "outer_val_rows": int(len(va)),
        "outer_train_hash": historical_index_hash(tr), "outer_val_hash": historical_index_hash(va),
        "historical_execution_lock_sha256": _expected_exec_sha(seed),
        "historical_model_seed": int(saved["model_seed"]), "d1_threshold_full_precision": float(threshold),
        "d1_threshold_hex": threshold_hex, "d1_threshold_candidate_count": int(threshold_meta["candidate_count"]),
        "saved_final_vs_authoritative_oof_max_abs_delta": saved["saved_vs_oof_max_abs_delta"],
        "historical_final_npz_arrays": list(saved["npz_arrays"]),
        "selected_source_indices_sha256": hashlib.sha256(np.asarray(saved["selected"], np.int64).tobytes()).hexdigest(),
        "mi700_reconstructed": False,
    }
    if reconstruct_mi:
        view, mi_seed = historical_fusion_view(bio, bundle, tr, va, seed, fold)
        selected = np.asarray(view.selected, np.int64)
        if not np.array_equal(selected, saved["selected"]):
            mismatch = int(np.sum(selected != saved["selected"]))
            raise XAIError(f"Historical MI700 reconstruction drift seed={seed} fold={fold}: {mismatch}/700 positions differ")
        out.update({"mi700_reconstructed": True, "historical_mi_seed": int(mi_seed), "variance_kept": int(view.kept)})
    return out


def historical_make_tabpfn(ckpt: Path, model_seed: int, hist_lock: dict):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    if md.version("tabpfn") != HIST_TABPFN_VERSION:
        raise XAIError(f"Historical reconstruction requires tabpfn=={HIST_TABPFN_VERSION}")
    tp = hist_lock["tabpfn"]
    if sha256_file(ckpt) != tp["checkpoint_sha256"]:
        raise XAIError("Historical T4 checkpoint SHA drift")
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_6,
        model_path=Path(ckpt),
        device="cuda",
        n_estimators=int(tp["scientific_n_estimators"]),
        random_state=int(model_seed),
        fit_mode=tp["scientific_fit_mode"],
        memory_saving_mode=bool(tp["scientific_memory_saving_mode"]),
        inference_precision=tp["scientific_inference_precision"],
        ignore_pretraining_limits=bool(tp["ignore_pretraining_limits"]),
        balance_probabilities=bool(tp["balance_probabilities"]),
        average_before_softmax=bool(tp["average_before_softmax"]),
        n_preprocessing_jobs=1,
    )


def predict_intact(model, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or x.shape[1] != 700:
        raise XAIError(f"TabPFN XAI query matrix must be 2D x 700, got {x.shape}")
    p = np.asarray(model.predict_proba(x)[:, 1], float)
    if p.shape != (len(x),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise XAIError("TabPFN produced invalid XAI probabilities")
    return p


def predict_context_safe(model, x: np.ndarray, *, max_batch: int = XAI_PREDICT_BATCH_MAX) -> np.ndarray:
    """Bounded batching allowed only after the v1.1.6.1 query-context canary PASS.

    All full primary runs verify the canary hash before entering scientific XAI.
    Individual batches are never larger than the historical outer-validation scale.
    """
    x = np.asarray(x, np.float32)
    if len(x) == 0:
        return np.empty(0, float)
    if len(x) <= max_batch:
        return predict_intact(model, x)
    parts = [predict_intact(model, x[i:i+max_batch]) for i in range(0, len(x), max_batch)]
    return np.concatenate(parts)


def fit_historical_fold_model(bio, bundle, ckpt: Path, root: Path, seed: int, fold: int, tr: np.ndarray, va: np.ndarray):
    tr = np.asarray(tr, int); va = np.asarray(va, int)
    hist_lock = load_historical_lock(root)
    lineage = preflight_fold_lineage(bio, bundle, root, seed, fold, tr, va, reconstruct_mi=True)
    full_view, mi_seed = historical_fusion_view(bio, bundle, tr, va, seed, fold)
    saved = load_historical_final(root, bundle, seed, fold, tr, va)
    model_seed = int(saved["model_seed"])
    model = historical_make_tabpfn(ckpt, model_seed, hist_lock)
    try:
        model.fit(full_view.train, np.asarray(bundle.y[tr], np.int8))  # exact historical full-row order; no permutation
        p_full = predict_intact(model, full_view.val)
    except Exception:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
        raise
    ref = authoritative_t4_prob(bundle, seed, fold, va, require_full_fold=True)
    delta = np.abs(p_full - ref)
    threshold, threshold_hex, _ = exact_d1_threshold(bundle, root, seed, fold, tr)
    hard_ref = (ref >= threshold).astype(np.int8); hard_rebuilt = (p_full >= threshold).astype(np.int8)
    if float(delta.max()) > HIST_FIDELITY_LOCK_TOL:
        del model
        raise XAIError(
            f"Historical T4 reproduction drift seed={seed} fold={fold}: max|delta p|={delta.max():.6g} > frozen historical reproduction ceiling {HIST_FIDELITY_LOCK_TOL}"
        )
    if not np.array_equal(hard_ref, hard_rebuilt):
        mismatch = int(np.sum(hard_ref != hard_rebuilt)); del model
        raise XAIError(f"Historical D1 hard decisions not reproduced seed={seed} fold={fold}: {mismatch}/{len(va)}")
    fidelity_grade = "HISTORICAL_LOCK_PLUS_EXACT_D1_FIDELITY_PASS"
    meta = {
        **lineage,
        "runtime_lineage": "historical_stage4b3c_d_tabpfn_7.1.1",
        "tabpfn_distribution": md.version("tabpfn"),
        "checkpoint_sha256": sha256_file(ckpt),
        "mi_seed": int(mi_seed), "model_seed": model_seed,
        "training_row_policy": "historical_full_distribution_original_order_no_permutation",
        "validation_prediction_policy": "intact full outer fold",
        "max_abs_probability_delta": float(delta.max()), "mean_abs_probability_delta": float(delta.mean()),
        "hard_decision_agreement_n": int(len(va)), "fidelity_grade": fidelity_grade,
        "parent_locked_probability_tolerance": HIST_FIDELITY_LOCK_TOL,
        "active_xai_historical_probability_tolerance": HIST_PRIMARY_REQUIRED_TOL,
        "retired_unsupported_pre_result_tolerance": RETIRED_UNSUPPORTED_XAI_TOL,
        "exact_d1_hard_decisions_required": True,
    }
    return full_view, model, p_full, ref, threshold, threshold_hex, meta


def query_context_invariance_gate(model, full_val: np.ndarray, p_full: np.ndarray, selected: np.ndarray, probe_positions: Iterable[int]) -> dict[str, Any]:
    """Fail-closed numerical equivalence audit for the exact perturbation invocation forms.

    TabPFN v2 structurally restricts test-row attention to training rows, but production
    preprocessing / batching / device kernels can still introduce numerical differences.
    This audit therefore verifies the actual installed runtime rather than assuming
    equivalence from architecture alone.
    """
    positions = np.asarray(sorted(set(int(x) for x in probe_positions)), int)
    if len(positions) < 2:
        raise XAIError("Query-context canary needs at least two probe rows")
    if np.any(positions < 0) or np.any(positions >= len(full_val)):
        raise XAIError("Query-context probe position escapes validation fold")

    xsub = np.asarray(full_val[positions], np.float32)
    expected = np.asarray(p_full[positions], float)
    subset = predict_intact(model, xsub)
    reverse = predict_intact(model, xsub[::-1])[::-1]
    single = np.asarray([predict_intact(model, xsub[i:i+1])[0] for i in range(len(xsub))], float)

    checks: dict[str, float] = {
        "baseline_full_vs_subset": float(np.max(np.abs(expected - subset))),
        "baseline_subset_vs_reverse": float(np.max(np.abs(subset - reverse))),
        "baseline_subset_vs_singletons": float(np.max(np.abs(subset - single))),
    }

    groups = local_group_columns(np.asarray(selected, int))
    family_checks = {}
    # Every family is checked in four invocation forms:
    # full-context focal perturbation, compact focal perturbation, singleton focal
    # perturbation, and simultaneous compact perturbation.
    focal_local = 0
    focal_full = int(positions[focal_local])
    for gn in GROUP_NAMES:
        cols = groups[gn]
        if len(cols) == 0:
            family_checks[gn] = {"selected_features": 0, "skipped": True, "max_abs_delta": 0.0}
            continue
        full_mut = np.array(full_val, copy=True)
        full_mut[focal_full, cols] = 0.0
        pf = float(predict_intact(model, full_mut)[focal_full])

        sub_focal = np.array(xsub, copy=True)
        sub_focal[focal_local, cols] = 0.0
        ps = float(predict_intact(model, sub_focal)[focal_local])
        po = float(predict_intact(model, sub_focal[focal_local:focal_local+1])[0])

        sub_all = np.array(xsub, copy=True)
        sub_all[:, cols] = 0.0
        pa = np.asarray(predict_intact(model, sub_all), float)
        # Compare every simultaneously perturbed row against its own singleton state.
        singleton_all = np.asarray(
            [predict_intact(model, sub_all[i:i+1])[0] for i in range(len(sub_all))], float
        )
        simult_delta = float(np.max(np.abs(pa - singleton_all)))

        mx = float(max(abs(pf-ps), abs(ps-po), abs(pf-po), simult_delta))
        checks[f"family_{gn}"] = mx
        family_checks[gn] = {
            "selected_features": int(len(cols)),
            "full_focal_probability": pf,
            "subset_focal_probability": ps,
            "singleton_focal_probability": po,
            "simultaneous_vs_singletons_max_abs_delta": simult_delta,
            "max_abs_delta": mx,
            "skipped": False,
        }

    # Exact supergroup/empty states used by the two-player Shapley calculation.
    supergroups = local_supergroup_columns(np.asarray(selected, int))
    representation_checks = {}
    for state_name in ("all_zero", "rich_only", "esm_only"):
        sub_state = np.zeros_like(xsub, dtype=np.float32)
        if state_name == "rich_only":
            sub_state[:, supergroups["RichRep"]] = xsub[:, supergroups["RichRep"]]
        elif state_name == "esm_only":
            sub_state[:, supergroups["ESM2"]] = xsub[:, supergroups["ESM2"]]
        pb = np.asarray(predict_intact(model, sub_state), float)
        ps = np.asarray([predict_intact(model, sub_state[i:i+1])[0] for i in range(len(sub_state))], float)
        mx = float(np.max(np.abs(pb-ps)))
        checks[f"representation_{state_name}"] = mx
        representation_checks[state_name] = {"batch_vs_singletons_max_abs_delta": mx}

    max_delta = float(max(checks.values()))
    if max_delta > QUERY_CONTEXT_TOL:
        raise XAIError(
            f"TabPFN prediction-context invariance failed: max delta {max_delta:.6g} > {QUERY_CONTEXT_TOL}. "
            "The vectorized XAI execution path is not eligible under this runtime."
        )
    return {
        "status": "PASS",
        "tolerance": QUERY_CONTEXT_TOL,
        "probe_positions": positions.tolist(),
        "architecture_note": "runtime verification; no claim that TabPFN v2 test rows attend to one another",
        "baseline_checks": {k:v for k,v in checks.items() if k.startswith("baseline_")},
        "family_intervention_checks": family_checks,
        "representation_state_checks": representation_checks,
        "max_abs_delta": max_delta,
    }


def load_verified_preflight(root: Path) -> dict:
    obj = read_json(require(root / PREFLIGHT_REL, "v1.1.5 exhaustive no-fit preflight reused by v1.1.6.1"))
    verify_self_hash(obj, "preflight_payload_sha256")
    if obj.get("status") != "PASS" or obj.get("preflight_payload_sha256") != EXPECTED_V115_PREFLIGHT_PAYLOAD:
        raise XAIError("v1.1.5 no-fit preflight is not the expected reusable PASS")
    if obj.get("amendment_payload_sha256") != EXPECTED_V115_AMEND_PAYLOAD:
        raise XAIError("v1.1.5 preflight parent-amendment binding drift")
    verify_consolidated_amendment(root)
    return obj


def load_verified_canary(root: Path) -> dict:
    obj = read_json(require(root / CANARY_REL, "v1.1.6.1 historical-runtime canary"))
    verify_self_hash(obj, "canary_payload_sha256")
    amendment = verify_consolidated_amendment(root)
    preflight = load_verified_preflight(root)
    diags = verify_historical_reproduction_diagnostics(root)
    if obj.get("status") != "PASS":
        raise XAIError("v1.1.6.1 canary is not PASS")
    if obj.get("amendment_payload_sha256") != amendment.get("amendment_payload_sha256"):
        raise XAIError("v1.1.6.1 canary amendment binding drift")
    if obj.get("preflight_payload_sha256") != preflight.get("preflight_payload_sha256"):
        raise XAIError("v1.1.6.1 canary preflight binding drift")
    if obj.get("original_runner_diagnostic_payload_sha256") != diags["191E"].get("payload_sha256"):
        raise XAIError("v1.1.6.1 canary original-runner diagnostic binding drift")
    q = obj.get("query_context_invariance", {})
    if q.get("status") != "PASS" or float(q.get("max_abs_delta", math.inf)) > QUERY_CONTEXT_TOL:
        raise XAIError("v1.1.6.1 query-context canary gate not satisfied")
    f = obj.get("historical_model_fidelity", {})
    if float(f.get("max_abs_probability_delta", math.inf)) > HIST_FIDELITY_LOCK_TOL:
        raise XAIError("v1.1.6.1 historical reproduction ceiling not satisfied")
    return obj


def load_primary_freeze_v116(root: Path) -> dict:
    obj = read_json(require(root / PRIMARY_FREEZE_V116_REL, "v1.1.6.1 primary XAI conclusions freeze"))
    verify_self_hash(obj, "lock_payload_sha256")
    if obj.get("status") != "PRIMARY_XAI_CONCLUSIONS_FROZEN_BEFORE_PROTECTED_CONFIRMATION":
        raise XAIError("v1.1.6.1 primary XAI conclusions are not frozen")
    for rel, wanted in obj.get("bound_primary_q1_artifact_sha256", {}).items():
        if sha256_file(require(root / rel, rel)) != wanted:
            raise XAIError(f"Primary XAI artifact drift after freeze: {rel}")
    return obj


def primary_fold_output_paths(root: Path, seed: int, fold: int) -> dict[str, Path]:
    return P.xai_fold_output_paths(root, seed, fold)


def scientific_primary_outputs_present(root: Path) -> list[Path]:
    candidates = [
        root / P.PRIMARY_ATTR_REL, root / P.PRIMARY_SUPER_REL, root / P.PRIMARY_FAITH_REL,
        root / P.PRIMARY_DONOR_REL, root / P.PRIMARY_DONOR_FAITH_REL, root / P.PRIMARY_SHAP_REL,
        root / P.PRIMARY_Q1_REL, root / P.PRIMARY_FREEZE_REL,
        root / P.PROTECTED_ATTR_REL, root / P.PROTECTED_SUPER_REL, root / P.PROTECTED_FAITH_REL,
        root / P.PROTECTED_SEED_ATTR_REL, root / P.PROTECTED_AUDIT_REL, root / P.FINAL_Q1_REL,
        root / PRIMARY_Q1_V116_REL, root / PRIMARY_FREEZE_V116_REL, root / PROTECTED_AUDIT_V116_REL, root / FINAL_Q1_V116_REL,
        root / P.REPORT_REL / "ATTEMPT5_XAI_PRIMARY_Q1_CLOSURE_v1.1.6.json",
        root / Path(f"locks/{P.STAGE}/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.6.json"),
        root / P.AUDIT_REL / "ATTEMPT5_XAI_PROTECTED_CONFIRMATORY_AUDIT_v1.1.6.json",
        root / P.REPORT_REL / "ATTEMPT5_XAI_FINAL_Q1_CLOSURE_v1.1.6.json",
        root / P.REPORT_REL / "ATTEMPT5_XAI_PRIMARY_Q1_CLOSURE_v1.1.5.json", root / Path(f"locks/{P.STAGE}/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.5.json"),
    ]
    fold_root = root / P.PRIMARY_FOLD_DIR
    if fold_root.exists():
        candidates.extend(p for p in fold_root.rglob("*") if p.is_file())
    return sorted({p for p in candidates if p.exists()})


def configure_plot():
    # Slightly stronger publication typography; scientific values unchanged.
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 13, "axes.titlesize": 17, "axes.titleweight": "bold",
        "axes.labelsize": 14, "axes.labelweight": "bold", "xtick.labelsize": 11,
        "ytick.labelsize": 11, "legend.fontsize": 11, "figure.dpi": 160,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_fig(fig, stem: Path):
    """Atomic 600-DPI PNG + vector PDF/SVG, resume-safe."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    targets = [stem.with_suffix(s) for s in (".png", ".pdf", ".svg")]
    existing = [p.exists() for p in targets]
    if any(existing):
        if not all(existing) or any(p.stat().st_size < 1024 for p in targets):
            raise XAIError(f"Partial/corrupt publication figure set exists: {stem}")
        return
    fig.tight_layout()
    for target in targets:
        tmp = target.with_name(target.stem + f".tmp.{os.getpid()}" + target.suffix)
        if target.suffix == ".png":
            fig.savefig(tmp, dpi=600, bbox_inches="tight")
        elif target.suffix == ".pdf":
            fig.savefig(tmp, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
        else:
            fig.savefig(tmp, bbox_inches="tight", metadata={"Date": None})
        os.replace(tmp, target)


def self_test():
    P.self_test()
    assert historical_stable_seed(101, 1, 5201) == 1626889661
    assert historical_stable_seed(101, 1, 9101) == 1677832841
    assert historical_stable_seed(101, 1, 1, 7101) == 146016422
    assert historical_stable_seed(101, 1, 1, 4201) == 1260262673
    assert HIST_FIDELITY_LOCK_TOL == 0.005
    assert RETIRED_UNSUPPORTED_XAI_TOL == 1e-4
    assert HIST_PRIMARY_REQUIRED_TOL == HIST_FIDELITY_LOCK_TOL == 0.005
    dangerous = "0.044178668409585953"
    dangerous_hex = "0x1.69e9620000000p-5"
    assert float(dangerous).hex() == dangerous_hex
    # Regression target: exact decimal text and authoritative binary64 hex agree.
    assert _validate_locked_binary64_decimal(dangerous, dangerous_hex, seed=101, fold=1).hex() == dangerous_hex
    assert QUERY_CONTEXT_TOL == 1e-6
    # Regression target for the v1.1.6.0 bug: additive child JSONs must not
    # erase a runtime-overlay field inherited from their parent.
    _p = {"historical_runtime_overlay": {"path": "/tmp/tabpfn_7_1_1", "tree_sha256": "abc"}}
    _c = {"technical_execution_gate_changed": True}
    _m = dict(_p); _m.update(_c)
    assert _m["historical_runtime_overlay"]["path"] == "/tmp/tabpfn_7_1_1"
    # Exact threshold algorithm deterministic fixture.
    y = np.asarray([0, 0, 1, 1], np.int8); p = np.asarray([0.1, 0.4, 0.6, 0.9])
    t1, _ = target_threshold_exact(y, p); t2, _ = target_threshold_exact(y, p.copy())
    assert t1.hex() == t2.hex()
    print("ATTEMPT5 XAI v1.1.6.1 RUNTIME-OVERLAY INHERITANCE HOTFIX COMMON SELF-TEST: PASS")
    print("Historical lock SciPy requirement : ABSENT BY DESIGN (not historically recorded)")
    print("Current XAI SciPy compatibility   : 1.15.2")
    print("Historical MI/model tags          : 5201 / 9101")
    print("Query-context technical gate      : enabled")
    print("Scientific XAI definitions changed: FALSE")
    print("Unsupported 1e-4 gate retired     : TRUE (pre-result evidence correction)")
    print("Active historical ceiling        : 0.005 + exact D1 decisions")


if __name__ == "__main__":
    self_test()
