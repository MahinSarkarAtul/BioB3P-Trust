# Reproduction guide

## 1. Evidence replay versus fresh model fitting

The complete numerical evidence can be checked without any GPU via `reproduction/verify_saved_results.py`. The original historical runners intentionally refuse many input, environment and lock mismatches. This candidate is not a self-contained end-to-end training distribution: a clean clone cannot regenerate every cached feature or replay every original stage without obtaining the exact original inputs, model artifacts, and local binary evidence. The historical archive did not include the full cache or serialized historical fitted states. The current package preserves exact available source code rather than silently bypassing locks.

## 2. Historical execution references

See `protocols/` for the original phase specifications and environment snapshots; `locks/` for the frozen stage policies. Important original source entry points:

- Data genealogy and integrity: `code/01_dataset_census.py`, `code/02_exact_integrity_audit.py`, `code/03_relationship_lock_audit.py`, `code/16_stage4a_resolution_v1.py` and `code/run_stage4a_v1_4.sh`.
- RichRep and ESM2 features: `code/20_stage4b1_build_richrep_cache_v1_1.py`, `code/25_stage4b3b_esm650_maskedsum_cache_v1.py`, `code/26_stage4b3b_build_raw_fusion_v1.py`.
- Development selection: `code/22_stage4b2_nested_xgb_funnel_v1.py`, `code/29_stage4b3c_nested_tabpfn26_v1.py`, and T4 five-seed and D0/D1 scripts. Historical development used TabPFN 7.1.1 in its runner, while the deployment and December grouped comparison used the archived 8.4.0 constructor. Consult the corresponding locks and code rather than applying one package version to all historical stages.
- Reliability, uncertainty, similarity-support and failed retrieval extensions: `code/92*`, `code/98*`, `code/104*`, `code/149*`–`code/167*`; use stage-specific locked protocols.
- Protected one-time freeze: `code/132*`, `code/134*`–`code/138*`. These are archived for transparency; **do not rerun the one-time protected scorer or select thresholds from protected labels**.
- Surrogate attribution: `code/221_run_frozen_output_surrogate_xai_v1_0.py`, `code/222_analyze_frozen_output_surrogate_xai_v1_0.py`; the direct attribution/fidelity investigation and its negative evidence are retained. Row-level surrogate errors were unavailable in the recovered archive.

The exact local development manifest SHA-256, fusion matrix and feature-name JSON hash are recorded in `evidence/replay_input_requirements.csv`. Additional binary artifact hashes are recorded in the original binary manifest. The ESM cache lock, model checkpoint, upstream datasets and feature-extraction dependencies must be recovered locally; the ESM2 original cache uses attended-token sum including special tokens. No ESM2 fine-tuning is necessary for the December evaluation.

## 3. December executed scripts

The original successful run used Ubuntu, Python 3.10.19, torch 2.7.0+cu128, numpy 1.26.4, pandas 2.3.3, scipy 1.15.2, scikit-learn 1.7.2, TabPFN 8.4.0, Parasail 1.3.4, RTX 5070 Ti, and the original V2.6 checkpoint. The recorded GPU lock also contains model and seed configuration. The existing conda environment on the authors' workstation is `fedssp_gpu`; it is not a prerequisite name for reviewers.

The following are historical execution forms, intended for the original complete project or a separate verified copy, not the incomplete public clone. Set `ROOT` to that copy. Preserve historical outputs. The original runner is resumable only with its exact original pilot and checkpoint binaries; copying just JSON metadata will not allow it to resume.

```bash
# Development-only grouping: creates a new output directory.
CUDA_VISIBLE_DEVICES='' python scripts/biob3p_gate02_group_feasibility.py --root "$ROOT"
# Original pilot: creates a new output directory. Use actual grouping directory.
python scripts/biob3p_gate03_pilot_v2.py --root "$ROOT" --gate02 "$ROOT/results/BioB3P_Gate02_mpkwhd3b"
# Historical resume form: requires the exact original saved pilot NPZ and lock.
python -u scripts/biob3p_gate04_grouped_v1.py --root "$ROOT" --gate02 "$ROOT/results/BioB3P_Gate02_mpkwhd3b" --pilot "$ROOT/results/BioB3P_Gate03_pilot_safc3le1"
# Original post-hoc CPU audit: requires the exact full original data and 100 job NPZs.
CUDA_VISIBLE_DEVICES='' python -u scripts/BioB3P_Gate05_CPU_Closure_v1/biob3p_gate05_remaining_cpu_v1.py --root "$ROOT"
```

Gate04 source contains the exact historical pilot hash and is not a generic fresh-run launcher. A newly generated pilot has a different timestamp and lock hash; a separate, transparently amended protocol is necessary for new fitting. Do not modify archived code or overwrite historical results. The public clone includes all 100 JSON job receipts but not their 100 original NPZs or the pilot NPZ. The authors may export the 101 hash-verified binary prediction/selector files from the original project with `reproduction/collect_local_grouped_checkpoints.py --project "$ROOT" --out /path/to/new_export`. This exports no model weights or raw sequences; review the export before adding its `results/` tree to GitHub. Update the release manifest after any approved additions.

## 4. Statistical evidence

`evidence/gate05/prior_grouped_bootstrap/` contains the saved conditional paired percentile intervals, using 10,000 resamples of the 5,331 development similarity components (seed 20261208); the same draws were used for every branch. Fixed OOF probabilities, decisions and thresholds were retained. The original transient analysis implementation was not preserved as a separate historical script; the December CPU audit source is included, and an independent verifier checks the reported point metrics. The intervals do not capture variation across repeated fitted models or alternative grouped partitions, and no multiplicity adjustment was applied.

`evidence/gate05/protected_cluster_ci.csv`, `protected_similarity_strata.csv`, and `protected_similarity_neighbors.csv` record the new protected-only component bootstrap and exhaustive pairwise alignment diagnostics. The original CPU audit code implements 10,000 replicates with seed 20261208, sparse-stratum interval rules, and a fixed source-prior correction, without model fitting. Alignment uses global NW BLOSUM62, open 10, extend 1, one score-optimal traceback per pair, identity = exact matches/all alignment columns; coverage = nongap paired columns divided by respective sequence lengths. It is not maximum identity over every possible alternative alignment. Gate02 uses Parasail's stats-selected alignment and the Gate05 audit uses its traceback-selected alignment; both are defined separately.

## 5. Exactness and release scope

Original code and included original evidence are byte-preserved. Historical records may reference absent inputs, figures, older artifacts or local paths. The inventory identifies files excluded by the release policy; `numeric_projections` intentionally have different hashes. This package is a release candidate with data-license, code-license and privacy approval outstanding. Do not claim independent external validation, universal homology separation, or full end-to-end reproducibility until the required sources and dependencies are made available under appropriate terms.

An independently reconstructed bootstrap implementation is included and was executed for all 10,000 draws. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduction/recompute_grouped_bootstrap.py --out /path/to/new_bootstrap` to repeat it. It uses multinomial component counts rather than claiming recovery of the original transient random-number draw stream. Its reference outputs are in `evidence/independent_bootstrap_replay/`; archived intervals remain unchanged. Maximum absolute endpoint differences versus the historical bootstrap tables were approximately 0.00255 for branch intervals and 0.00249 for paired intervals. These are independent numerical checks, not byte-identical reproductions of the original resamples.
