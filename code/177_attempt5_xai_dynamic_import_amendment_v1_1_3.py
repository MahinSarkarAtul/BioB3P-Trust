#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import attempt5_xai_common_v1_1_2 as C

VERSION = "1.1.3"
PARENT_V1_1_2_PAYLOAD = "8cd0682e1d36a33f70139a9e55c12f6748496e8aa114b2c6f1360f8c002f02c6"
PATCH_REL = Path(
    "locks/attempt5_xai_faithfulness_v1_1/"
    "ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.3.json"
)
NEW_CODE_RELS = [
    Path("code/attempt5_xai_common_v1_1_3.py"),
    Path("code/177_attempt5_xai_dynamic_import_amendment_v1_1_3.py"),
    Path("code/178_attempt5_xai_primary_crossfitted_v1_1_3.py"),
    Path("code/179_attempt5_xai_primary_analyze_q1_v1_1_3.py"),
]
PARENT_CODE_RELS = [
    Path("code/attempt5_xai_common_v1_1_2.py"),
    Path("code/175_attempt5_xai_primary_crossfitted_v1_1_2.py"),
]


def scientific_outputs(root: Path) -> list[Path]:
    out: list[Path] = []
    foldroot = root / C.PRIMARY_FOLD_DIR
    if foldroot.exists():
        out.extend(foldroot.rglob("FOLD_XAI_AUDIT.json"))
    for p in [
        root / C.PRIMARY_Q1_REL,
        root / C.PRIMARY_FREEZE_REL,
        root / C.PROTECTED_AUDIT_REL,
        root / C.FINAL_Q1_REL,
    ]:
        if p.exists():
            out.append(p)
    return sorted(set(out))


def self_test() -> int:
    a = {"a": 1, "b": 2}
    assert C.canonical_hash(a) == C.canonical_hash({"b": 2, "a": 1})
    print("ATTEMPT5 XAI v1.1.3 DYNAMIC-IMPORT AMENDMENT SELF-TEST: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=C.ROOT_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    root = args.root.expanduser().resolve()

    # v1.1.2 itself remains immutable and must already be formally amended.
    parent = C.verify_amendment(root)
    if parent.get("amendment_payload_sha256") != PARENT_V1_1_2_PAYLOAD:
        raise C.XAIError("Unexpected parent v1.1.2 runtime-lineage amendment payload")

    out = root / PATCH_REL
    if out.exists():
        old = C.read_json(out)
        C.verify_self_hash(old, "amendment_payload_sha256")
        if old.get("status") != "XAI_DYNAMIC_IMPORT_TECHNICAL_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS":
            raise C.XAIError("Existing v1.1.3 amendment has unexpected status")
        print("ATTEMPT5 XAI v1.1.3 DYNAMIC-IMPORT TECHNICAL AMENDMENT: REUSE PASS")
        print(out)
        return 0

    offenders = scientific_outputs(root)
    if offenders:
        raise C.XAIError(
            "Refusing dynamic-import amendment after scientific XAI outputs exist:\n"
            + "\n".join(map(str, offenders))
        )

    # Verify the exact parent failure mode rather than applying a generic patch.
    old_common = C.require(root / "code/attempt5_xai_common_v1_1_2.py", "v1.1.2 common")
    src_old = old_common.read_text(encoding="utf-8")
    if "mod = importlib.util.module_from_spec(spec)" not in src_old or "spec.loader.exec_module(mod)" not in src_old:
        raise C.XAIError("Expected v1.1.2 dynamic-import implementation not found")
    import_block = src_old[src_old.find("def _import_project_module"):src_old.find("def historical_index_hash")]
    if "sys.modules[name] = mod" in import_block:
        raise C.XAIError("v1.1.2 already appears to contain sys.modules pre-registration; inspect manually")

    new_common = C.require(root / "code/attempt5_xai_common_v1_1_3.py", "v1.1.3 common")
    src_new = new_common.read_text(encoding="utf-8")
    if "sys.modules[name] = mod" not in src_new or "spec.loader.exec_module(mod)" not in src_new:
        raise C.XAIError("v1.1.3 dynamic-import repair is incomplete")
    if src_new.find("sys.modules[name] = mod") > src_new.find("spec.loader.exec_module(mod)"):
        raise C.XAIError("v1.1.3 module registration occurs after exec_module; repair invalid")

    code_sha = {
        str(rel): C.sha256_file(C.require(root / rel, rel))
        for rel in NEW_CODE_RELS
    }
    parent_code_sha = {
        str(rel): C.sha256_file(C.require(root / rel, rel))
        for rel in PARENT_CODE_RELS
    }

    obj = {
        "stage": C.STAGE,
        "version": VERSION,
        "status": "XAI_DYNAMIC_IMPORT_TECHNICAL_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "parent_protocol_lock_payload_sha256": C.EXPECTED_PARENT_PROTOCOL_PAYLOAD,
        "parent_v1_1_2_amendment_path": str(C.AMEND_REL),
        "parent_v1_1_2_amendment_file_sha256": C.sha256_file(root / C.AMEND_REL),
        "parent_v1_1_2_amendment_payload_sha256": PARENT_V1_1_2_PAYLOAD,
        "observed_failure": {
            "phase": "mandatory historical-runtime canary before scientific XAI outputs",
            "exception": "AttributeError in Python 3.10 dataclasses while dynamically importing attempt5_biofusion_common_v1_2.py",
            "root_cause": "file-backed module was executed before being registered in sys.modules; dataclasses resolves cls.__module__ through sys.modules during class processing",
        },
        "repair": {
            "scope": "Python dynamic-import registry semantics only",
            "implementation": "insert module into sys.modules before exec_module; restore prior registry state if execution fails",
            "historical_TabPFN_runtime": "unchanged from v1.1.2: distribution 7.1.1 overlay, MI tag 5201, model tag 9101, original training-row order",
        },
        "locked_science_unchanged": {
            "primary_cohort": True,
            "feature_families_and_supergroups": True,
            "faithfulness_semantics": True,
            "donor_protocol": True,
            "permutation_shapley_protocol": True,
            "support_aware_analysis": True,
            "statistics": True,
            "D1_policy": True,
            "predictive_model": True,
            "threshold": True,
            "calibration": True,
        },
        "scientific_outputs_before_amendment": False,
        "new_predictive_training_or_selection": False,
        "protected_benchmark_accessed_by_amendment": False,
        "parent_code_sha256": parent_code_sha,
        "code_sha256": code_sha,
        "amendment_payload_sha256": None,
    }
    obj["amendment_payload_sha256"] = C.canonical_hash(
        {k: v for k, v in obj.items() if k != "amendment_payload_sha256"}
    )
    C.atomic_json(out, obj)
    C.verify_self_hash(C.read_json(out), "amendment_payload_sha256")

    print("=" * 112)
    print("ATTEMPT5 XAI v1.1.3 DYNAMIC-IMPORT TECHNICAL AMENDMENT: PASS")
    print(out)
    print("payload_sha256:", obj["amendment_payload_sha256"])
    print("Scientific XAI settings changed: FALSE")
    print("Scientific XAI results before amendment: FALSE")
    print("Predictive model/threshold/calibration changed: FALSE/FALSE/FALSE")
    print("Protected benchmark accessed: FALSE")
    print("Next: run the v1.1.3 historical-runtime canary with the existing 2.7 MB TabPFN 7.1.1 overlay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
