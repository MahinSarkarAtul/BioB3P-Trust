#!/usr/bin/env python3
"""BioB3P-Trust — immutable RAIC/RAG development protocol lock v1.0."""
from __future__ import annotations
import argparse, json
from datetime import datetime
from pathlib import Path
import numpy as np

import attempt5_raic_common_v1 as R

CODE_RELS = [
    "code/149_attempt5_raic_common_v1.py",
    "code/attempt5_raic_common_v1.py",
    "code/150_attempt5_lock_raic_protocol_v1.py",
    "code/151_attempt5_raic_geometry_preflight_v1.py",
    "code/152_attempt5_raic_runtime_canary_v1.py",
    "code/153_attempt5_raic_seed101_gate_v1.py",
    "code/154_attempt5_raic_full_crossfitted_v1.py",
    "code/155_attempt5_raic_final_analyze_q1_v1.py",
    "code/156_pack_attempt5_raic_evidence_v1.sh",
]


def state_files(root: Path, bio):
    out=[]
    for seed in R.SEEDS:
        for fold in range(1,6):
            npz=Path(bio.resolve_t4_state(root,seed,fold))
            out.append(npz)
            js=npz.with_suffix('.json')
            if js.is_file(): out.append(js)
    return out


def build_lock(root: Path) -> dict:
    bio,b,env,ckpt=R.load_bio(root)
    for rel in CODE_RELS: R.require(root/rel, "RAIC code")
    code_sha={rel:R.sha256_file(root/rel) for rel in CODE_RELS}
    authoritative={
        str(R.BIO_COMMON_REL): R.sha256_file(root/R.BIO_COMMON_REL),
        str(R.D1_LOCK_REL): R.sha256_file(root/R.D1_LOCK_REL),
        str(R.D1_AUDIT_REL): R.sha256_file(root/R.D1_AUDIT_REL),
        str(R.T4_OOF_REL): R.sha256_file(root/R.T4_OOF_REL),
    }
    for p in state_files(root,bio): authoritative[str(p.relative_to(root))]=R.sha256_file(p)
    # Bind every load_data source, including the frozen Fusion2121 cache.
    for k,v in b.input_hashes.items(): authoritative[f"load_data::{k}"]=v

    lock={
        "stage":R.STAGE,"version":R.VERSION,
        "status":"RAIC_PROTOCOL_LOCKED_DEVELOPMENT_ONLY",
        "created_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "protected_benchmark_accessed":False,
        "protected_rule":"The already-opened 85+85 result is immutable and forbidden for RAIC selection/tuning/promotion.",
        "scientific_question":"Does relevant class-balanced local evidence add information beyond balance/prior effects and complement the frozen full-distribution T4, especially in low-support S1/S2 development peptides?",
        "dataset":{
            "rows":R.EXPECTED_ROWS,"positive":R.EXPECTED_POS,"negative":R.EXPECTED_NEG,
            "dataset_signature":R.EXPECTED_DATASET_SIGNATURE,
            "retrieval_memory":"active training partition only; no external database",
        },
        "evaluation":{
            "seeds":R.SEEDS,"outer_folds":5,"inner_folds":3,
            "outer_split":"StratifiedKFold(5, shuffle=True, random_state=seed); identical to frozen T4 paired contract",
            "inner_split":"StratifiedKFold(3, shuffle=True, random_state=seed + outer_fold*10000 + 17)",
            "seed101_early_gate":R.SEED101_GATE_RULE,
            "full_promotion_rule":R.FULL_PROMOTION_RULE,
            "bootstrap_replicates":R.BOOT_REPS,"bootstrap_seed":R.BOOT_SEED,
        },
        "retrieval":{
            "k_per_class":R.LOCAL_K_PER_CLASS,"context_n":R.LOCAL_CONTEXT_N,
            "positive_and_negative_candidate_pools_searched_separately":True,
            "esm_view":{"slice":"Fusion2121 columns 841:2121","dim":1280,"normalization":"row L2","similarity":"cosine"},
            "mi_view":{"source":"fold-local authoritative Fusion2121 -> impute(0) -> variance -> StandardScaler -> MI700","distance":"Euclidean in standardized selected MI700"},
            "view_fusion":"fixed equal-weight percentile/Borda rank fusion; deterministic row-index tie break",
            "learned_retriever":False,"external_memory":False,"tabpfn_finetuning":False,
            "natural_neighborhood":"diagnostic only, 32 fused-rank nearest rows without forced class balance",
            "random_balanced_control":"16 random positive + 16 random negative from same training partition; deterministic per query",
        },
        "predictors":{
            "global":"frozen historical T4 OOF predictions; no T4 refit",
            "local":"same frozen TabPFN V2.6 settings applied to query-specific 32-row MI700 contexts",
            "local_semantics":"evidence score; not assumed to be a calibrated source-population probability",
            "tabpfn_checkpoint_sha256":R.EXPECTED_V26_SHA,
            "tabpfn_package":env["versions"].get("tabpfn"),
        },
        "fusion":{
            "model":"StandardScaler + LogisticRegression(C=1.0, L2, liblinear, no class weights)",
            "features":R.META_FEATURES,
            "selection":"none; no hyperparameter search",
            "stacking":"second-level 3-fold cross-fitting inside each outer-training set before R2 D1 threshold selection",
        },
        "decision_policy":{
            "target_prior":R.TARGET_PRIOR,
            "rule":"authoritative exact D1 score-boundary target-MCC threshold function inherited unchanged",
            "thresholds":"separate leakage-free inner-OOF D1 threshold for RANDOM, R1, and cross-fitted R2; T4 uses frozen historical D1 threshold",
        },
        "distpfn":{
            "role":"diagnostic/control only; does not replace D1",
            "implementation":"official binary translation of test-time posterior adjustment",
            "selection_role":"none",
        },
        "homology_similarity":{
            "primary_outer_cv":"unchanged paired frozen contract",
            "current_diagnostic":"normalized edit similarity is recorded for selected neighbors and explicitly is NOT sequence identity",
            "post_success_requirement":"prespecified high-similarity-neighbor exclusion sensitivity before any strong retrieval-generalization claim",
        },
        "arms":{
            "A0":"T4_D1 frozen anchor",
            "A1":"T4_DISTPFN_DIAGNOSTIC cheap prior-effect diagnostic",
            "C_BALANCED_RANDOM":"random 16+16 local TabPFN; balance-only causal control",
            "R1_BALANCED_NEAREST":"rank-fused nearest 16+16 local TabPFN",
            "R2_FUSION":"cross-fitted small global+local+retrieval reliability fusion",
        },
        "code_sha256":code_sha,
        "authoritative_input_sha256":authoritative,
    }
    lock["lock_payload_sha256"]=R.canonical_hash(lock)
    return lock


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=R.ROOT_DEFAULT); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: R.pure_self_test(); print('ATTEMPT5 RAIC PROTOCOL LOCK SELF-TEST: PASS'); return 0
    root=a.root.expanduser().resolve()
    if (root/R.LOCK_REL).is_file():
        lock=R.load_protocol(root); print('ATTEMPT5 RAIC PROTOCOL LOCK: ALREADY PRESENT AND VERIFIED'); print(root/R.LOCK_REL); print('payload_sha256:',lock['lock_payload_sha256']); return 0
    lock=build_lock(root)
    R.atomic_json(root/R.LOCK_REL,lock)
    print('='*100); print('ATTEMPT5 RAIC PROTOCOL LOCK: PASS'); print(root/R.LOCK_REL); print('payload_sha256:',lock['lock_payload_sha256']); print('protected benchmark accessed: FALSE'); return 0
if __name__=='__main__': raise SystemExit(main())
