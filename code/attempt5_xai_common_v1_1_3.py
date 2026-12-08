#!/usr/bin/env python3
from __future__ import annotations

"""BioB3P-Trust XAI v1.1.3 — dynamic-import technical hotfix.

This module is an additive, post-lock engineering repair layered on top of the
already-locked v1.1 scientific protocol and the v1.1.2 historical-runtime
lineage amendment.  It changes no XAI cohort, estimand, feature group,
perturbation rule, statistic, threshold, calibration setting, predictor, or
protected-test policy.

The only repaired behavior is Python's dynamic import registration semantics:
when a project module containing @dataclass classes is loaded with
importlib.util.spec_from_file_location(), the module must be registered in
sys.modules *before* exec_module().  Without that registration Python 3.10
`dataclasses` can fail while resolving cls.__module__, even though the imported
source itself is valid.
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import attempt5_xai_common_v1_1_2 as P2
from attempt5_xai_common_v1_1_2 import *  # noqa: F401,F403 -- frozen science/runtime lineage

VERSION = "1.1.3"
PATCH_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/"
    "ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.3.json"
)
EXPECTED_V1_1_2_AMENDMENT_PAYLOAD = (
    "8cd0682e1d36a33f70139a9e55c12f6748496e8aa114b2c6f1360f8c002f02c6"
)


def _import_project_module(path: Path, name: str):
    """Import a file-backed module with correct sys.modules registration.

    Python's dataclass machinery consults ``sys.modules[cls.__module__]`` while
    the class body is being processed.  Therefore the module must be inserted
    before ``exec_module``.  On failure, restore the prior registry state so a
    partial module cannot poison subsequent runs.
    """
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


def verify_patch(root: Path) -> dict:
    patch = read_json(require(root / PATCH_REL, "XAI v1.1.3 technical amendment"))
    verify_self_hash(patch, "amendment_payload_sha256")
    if patch.get("status") != "XAI_DYNAMIC_IMPORT_TECHNICAL_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS":
        raise XAIError("XAI v1.1.3 technical amendment status drift")
    if patch.get("parent_v1_1_2_amendment_payload_sha256") != EXPECTED_V1_1_2_AMENDMENT_PAYLOAD:
        raise XAIError("XAI v1.1.3 parent v1.1.2 amendment payload drift")
    for rel, wanted in patch.get("code_sha256", {}).items():
        got = sha256_file(require(root / rel, rel))
        if got != wanted:
            raise XAIError(
                f"XAI v1.1.3 amended code drift: {rel}\n"
                f"locked={wanted}\ncurrent={got}"
            )
    return patch


def load_protocol(root: Path) -> dict:
    parent = P2.load_protocol(root)
    parent_amend = parent.get("technical_amendment_v1_1_2", {})
    if parent_amend.get("amendment_payload_sha256") != EXPECTED_V1_1_2_AMENDMENT_PAYLOAD:
        raise XAIError("Unexpected v1.1.2 runtime-lineage amendment payload")
    patch = verify_patch(root)
    out = dict(parent)
    out["technical_amendment_v1_1_3"] = patch
    return out


def load_bio(root: Path):
    """Load BioFusion helper with repaired import registration only.

    All scientific/runtime checks remain exactly those from v1.1.2.
    """
    # Verify the complete immutable v1.1 + v1.1.2 + v1.1.3 chain first.
    load_protocol(root)
    bio = _import_project_module(
        root / BIO_COMMON_REL,
        "attempt5_biofusion_common_v1_2_for_xai_hist",
    )
    bundle = bio.load_data(root, True)
    env = P2.historical_runtime_versions()
    ck = bio.find_v26_checkpoint()
    if sha256_file(ck) != EXPECTED_V26_SHA:
        raise XAIError("Frozen TabPFN V2.6 checkpoint drift")
    P2.load_historical_lock(root)
    return bio, bundle, env, ck


def reconstruct_fold_model(
    bio,
    bundle,
    ck,
    root: Path,
    seed: int,
    fold: int,
    tr,
    outer_va,
    explain_rows,
):
    """Delegate unchanged historical reconstruction and bind v1.1.3 provenance."""
    # Fail closed on the v1.1.3 amendment before any model fit.
    patch = verify_patch(root)
    view, model, p, ref, threshold, threshold_hex, meta = P2.reconstruct_fold_model(
        bio, bundle, ck, root, seed, fold, tr, outer_va, explain_rows
    )
    meta = dict(meta)
    meta["dynamic_import_hotfix_version"] = VERSION
    meta["dynamic_import_amendment_payload_sha256"] = patch[
        "amendment_payload_sha256"
    ]
    meta["dynamic_import_semantics"] = (
        "module registered in sys.modules before exec_module; scientific runtime unchanged"
    )
    return view, model, p, ref, threshold, threshold_hex, meta


def _dynamic_import_dataclass_self_test() -> None:
    """Reproduce the exact Python failure mode with a tiny temporary module."""
    src = (
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Demo:\n"
        "    value: int\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "demo_dynamic_dataclass.py"
        p.write_text(src, encoding="utf-8")
        name = "_biob3p_xai_dynamic_dataclass_selftest"
        sys.modules.pop(name, None)
        mod = _import_project_module(p, name)
        try:
            obj = mod.Demo(7)
            assert obj.value == 7
            assert sys.modules.get(name) is mod
        finally:
            sys.modules.pop(name, None)


def self_test():
    # Run the v1.1.2 frozen-lineage self-test first.
    P2.self_test()
    _dynamic_import_dataclass_self_test()
    print("ATTEMPT5 XAI v1.1.3 DYNAMIC-IMPORT COMMON SELF-TEST: PASS")
    print("sys.modules pre-registration        : PASS")
    print("dataclass dynamic-import fixture    : PASS")
    print("Scientific XAI definitions changed : FALSE")


if __name__ == "__main__":
    self_test()
