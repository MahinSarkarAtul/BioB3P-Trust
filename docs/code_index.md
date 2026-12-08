# Code index

Use the descriptive commands below for routine verification. Historical script names are kept unchanged to maintain compatibility with the original locks, hashes, imports and recorded output paths.

## Distributed numerical evidence

| Task | Command from repository root |
| --- | --- |
| Verify the release and saved results | `python reproduce.py verify` |
| Verify file integrity only | `python reproduce.py check-integrity` |
| Recalculate point metrics and thresholds | `python reproduce.py check-results` |
| Independently recompute grouped confidence intervals | `python reproduce.py bootstrap --out ./bootstrap_replay` |
| Export verified prediction/selector arrays from the original local project | `python reproduce.py export-checkpoints --project /path/to/original --out /path/to/new_export` |

## Historical research implementation

The files below document the executed research; they are not a single automated training pipeline. See the [reproduction guide](../REPRODUCTION.md) before execution.

| Workflow | Original source |
| --- | --- |
| Dataset census | [`01_dataset_census.py`](../code/01_dataset_census.py) |
| Exact-disjointness audit | [`02_exact_integrity_audit.py`](../code/02_exact_integrity_audit.py) |
| Dataset genealogy | [`16_stage4a_resolution_v1.py`](../code/16_stage4a_resolution_v1.py) |
| Physicochemical features | [`20_stage4b1_build_richrep_cache_v1_1.py`](../code/20_stage4b1_build_richrep_cache_v1_1.py) |
| Frozen ESM2 embeddings | [`25_stage4b3b_esm650_maskedsum_cache_v1.py`](../code/25_stage4b3b_esm650_maskedsum_cache_v1.py) |
| Feature fusion | [`26_stage4b3b_build_raw_fusion_v1.py`](../code/26_stage4b3b_build_raw_fusion_v1.py) |
| Historical nested XGBoost evaluation | [`22_stage4b2_nested_xgb_funnel_v1.py`](../code/22_stage4b2_nested_xgb_funnel_v1.py) |
| Historical nested TabPFN evaluation | [`29_stage4b3c_nested_tabpfn26_v1.py`](../code/29_stage4b3c_nested_tabpfn26_v1.py) |
| Calibration and reliability | [`92_attempt5_calibration_reliability_v1.py`](../code/92_attempt5_calibration_reliability_v1.py) |
| Conformal prediction sets | [`98_attempt5_selective_conformal_uncertainty_v1.py`](../code/98_attempt5_selective_conformal_uncertainty_v1.py) |
| Training-support robustness | [`104_attempt5_similarity_stratified_robustness_v1.py`](../code/104_attempt5_similarity_stratified_robustness_v1.py) |
| Deployment freeze | [`132_attempt5_create_final_preprotected_freeze_lock_v1.py`](../code/132_attempt5_create_final_preprotected_freeze_lock_v1.py) |
| Frozen protected analysis | [`137_attempt5_analyze_protected_85x85_v1.py`](../code/137_attempt5_analyze_protected_85x85_v1.py) |
| Surrogate attribution | [`221_run_frozen_output_surrogate_xai_v1_0.py`](../code/221_run_frozen_output_surrogate_xai_v1_0.py) |
| Surrogate fidelity analysis | [`222_analyze_frozen_output_surrogate_xai_v1_0.py`](../code/222_analyze_frozen_output_surrogate_xai_v1_0.py) |
| Similarity-grouped partitions | [`biob3p_gate02_group_feasibility.py`](../scripts/biob3p_gate02_group_feasibility.py) |
| Grouped inference pilot | [`biob3p_gate03_pilot_v2.py`](../scripts/biob3p_gate03_pilot_v2.py) |
| Grouped matched controls | [`biob3p_gate04_grouped_v1.py`](../scripts/biob3p_gate04_grouped_v1.py) |
| Additional CPU audits | [`biob3p_gate05_remaining_cpu_v1.py`](../scripts/BioB3P_Gate05_CPU_Closure_v1/biob3p_gate05_remaining_cpu_v1.py) |

The one-time protected scorer and unsuccessful research branches are archived for transparency, not exposed as routine commands. The current release does not authorize protected rescoring or threshold selection from protected labels. Code formatting changes are limited to the independent reproduction utilities, not the executed experimental sources.
