#!/usr/bin/env python3
from __future__ import annotations

import argparse, json
from datetime import datetime
from pathlib import Path

import attempt5_xai_common_v1_1_4 as C

CODE_RELS = [
    "code/attempt5_xai_common_v1_1_4.py",
    "code/attempt5_xai_methods_v1_1_4.py",
    "code/180_attempt5_xai_consolidated_amendment_v1_1_4.py",
    "code/181_attempt5_xai_nofit_preflight_v1_1_4.py",
    "code/182_attempt5_xai_historical_t4_canary_v1_1_4.py",
    "code/183_attempt5_xai_primary_crossfitted_v1_1_4.py",
    "code/184_attempt5_xai_primary_analyze_q1_v1_1_4.py",
    "code/185_attempt5_freeze_xai_primary_conclusions_v1_1_4.py",
    "code/186_attempt5_xai_protected_confirmatory_v1_1_4.py",
    "code/187_attempt5_xai_final_q1_v1_1_4.py",
    "code/188_pack_attempt5_xai_evidence_v1_1_4.sh",
]


def build(root: Path, overlay: Path) -> dict:
    parent, a112, a113 = C.verify_parent_chain(root)
    if C.scientific_primary_outputs_present(root):
        raise C.XAIError(
            "Scientific XAI outputs already exist. Refusing to create a post-result technical amendment.\n" +
            "\n".join(str(p) for p in C.scientific_primary_outputs_present(root)[:30])
        )

    hist = C.load_historical_lock(root)
    if C.sha256_file(C.require(root/C.HIST_RUNNER29_REL)) != C.EXPECTED_RUNNER29_SHA:
        raise C.XAIError("Historical runner 29 hash drift")
    if C.sha256_file(C.require(root/C.HIST_RUNNER32_REL)) != C.EXPECTED_RUNNER32_SHA:
        raise C.XAIError("Historical runner 32 hash drift")
    stage4c_lock = C.require(root/C.HIST_STAGE4B3C_LOCK_REL, "Stage4B3C execution lock")
    expected_stage4c_file_sha = hist["artifact_sha256"][str(C.HIST_STAGE4B3C_LOCK_REL)]
    if C.sha256_file(stage4c_lock) != expected_stage4c_file_sha:
        raise C.XAIError("Stage4B3C execution-lock file hash drift")

    ov = C.overlay_metadata(overlay)
    finals = {}
    for seed in C.SEEDS:
        for fold in range(1, C.N_OUTER+1):
            for p in C.historical_final_paths(root, seed, fold):
                rel = str(p.relative_to(root)); finals[rel] = C.sha256_file(p)

    code_hash = {rel: C.sha256_file(C.require(root/rel, rel)) for rel in CODE_RELS}
    obj = {
        "stage": C.P.STAGE,
        "version": C.VERSION,
        "status": "XAI_CONSOLIDATED_RUNTIME_PROVENANCE_AMENDMENT_LOCKED_BEFORE_SCIENTIFIC_XAI_RESULTS",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "parent_protocol_lock_payload_sha256": parent["lock_payload_sha256"],
        "parent_v1_1_2_amendment_payload_sha256": a112["amendment_payload_sha256"],
        "parent_v1_1_3_amendment_payload_sha256": a113["amendment_payload_sha256"],
        "scientific_change": False,
        "predictive_model_changed": False,
        "threshold_changed": False,
        "calibration_changed": False,
        "protected_benchmark_accessed": False,
        "scientific_xai_results_before_amendment": False,
        "reason": (
            "Consolidated pre-result correction of historical runtime/schema integration after mandatory canaries exposed "
            "feature-name, historical-runtime, dynamic-import, and non-existent historical-SciPy-field assumptions. "
            "No scientific XAI output existed when this amendment was frozen."
        ),
        "superseded_failed_runtime_attempts": [
            {"version":"v1.1/v1.1.1","failure":"historical T4 reconstructed with later current/deployment runtime semantics; canary stopped before XAI outputs"},
            {"version":"v1.1.2","failure":"dynamic file import omitted sys.modules pre-registration for @dataclass module; stopped before model fit"},
            {"version":"v1.1.3","failure":"validator required scipy field absent from historical Stage4B3D lock; stopped before model fit"},
        ],
        "historical_authority": {
            "stage4b3d_execution_lock_path": str(C.HIST_LOCK_REL),
            "stage4b3d_execution_lock_payload_sha256": C.EXPECTED_STAGE4B3D_EXEC_SHA,
            "stage4b3c_execution_lock_path": str(C.HIST_STAGE4B3C_LOCK_REL),
            "stage4b3c_execution_lock_payload_sha256": C.EXPECTED_STAGE4B3C_EXEC_SHA,
            "runner29_sha256": C.EXPECTED_RUNNER29_SHA,
            "runner32_sha256": C.EXPECTED_RUNNER32_SHA,
            "historically_locked_software_fields": sorted(C.HIST_LOCK_SOFTWARE_FIELDS),
            "historically_unbound_software_fields": ["scipy"],
            "current_xai_compatibility_scipy": "1.15.2",
            "historical_tabpfn_distribution": C.HIST_TABPFN_VERSION,
            "historical_model_version": "V2.6",
            "historical_outer_mi_seed": "stable_seed(seed, fold, 5201)",
            "historical_outer_model_seed": "stable_seed(seed, fold, 9101)",
            "historical_full_row_policy": "original training-partition order; no permutation",
            "historical_validation_prediction_batching": "FORBIDDEN",
        },
        "historical_runtime_overlay": ov,
        "historical_final_sha256": dict(sorted(finals.items())),
        "query_context_validity_gate": {
            "required": True,
            "tolerance": C.QUERY_CONTEXT_TOL,
            "checks": ["full_vs_compact_subset","subset_order_reversal","subset_vs_singletons","DPC intervention contexts","ESM2 intervention contexts"],
            "failure_policy": "fail closed before scientific XAI outputs",
        },
        "scientific_protocol_preserved": {
            "primary_cohort": "341 BBBP+ + deterministic 341 BBBP-; five held-out seed explanations",
            "groups": C.GROUP_NAMES,
            "supergroups": ["RichRep","ESM2"],
            "centered_attribution": "unchanged from v1.1",
            "faithfulness": "MoDSF / four Random controls / LRF; MOF diagnostic",
            "donor_replacement": "four deterministic outer-training donors; same donor along cumulative path",
            "permutation_shapley": "32 antithetic paths on frozen 64-peptide subset",
            "support_primary": "support similarity vs cross-seed cosine explanation stability",
            "protected_role": "confirmatory only after primary conclusions freeze",
        },
        "code_sha256": dict(sorted(code_hash.items())),
    }
    obj["amendment_payload_sha256"] = C.canonical_hash(obj)
    return obj


def self_test():
    assert "scipy" not in C.HIST_LOCK_SOFTWARE_FIELDS
    assert C.CURRENT_HIST_XAI_COMPAT_EXPECTED["scipy"] == "1.15.2"
    assert C.HIST_MI_TAG == 5201 and C.HIST_MODEL_TAG == 9101
    print("ATTEMPT5 XAI v1.1.4 CONSOLIDATED AMENDMENT SELF-TEST: PASS")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=C.ROOT_DEFAULT)
    ap.add_argument("--overlay",type=Path,default=Path.home()/"BioB3P_Trust/.runtime_overlays/tabpfn_7_1_1")
    ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return 0
    root=a.root.expanduser().resolve(); out=root/C.CONSOLIDATED_AMEND_REL
    if out.exists():
        existing=C.verify_consolidated_amendment(root)
        print("ATTEMPT5 XAI v1.1.4 CONSOLIDATED AMENDMENT: REUSE PASS")
        print(out); print("payload_sha256:",existing["amendment_payload_sha256"]); return 0
    obj=build(root,a.overlay); C.atomic_json(out,obj)
    print("="*120)
    print("ATTEMPT5 XAI v1.1.4 CONSOLIDATED RUNTIME/PROVENANCE AMENDMENT: PASS")
    print(out); print("payload_sha256:",obj["amendment_payload_sha256"])
    print("Historical SciPy lock field required : FALSE")
    print("Current SciPy compatibility recorded : 1.15.2")
    print("Scientific XAI settings changed      : FALSE")
    print("Scientific XAI results before amend. : FALSE")
    print("Protected benchmark accessed         : FALSE")
    print("Next: run 181 under the 2.7 MB TabPFN 7.1.1 overlay (NO model fit).")
    return 0

if __name__=="__main__": raise SystemExit(main())
