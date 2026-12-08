# BioB3P-Trust XAI / Faithfulness v1.1 FINAL

**Scientific role:** final non-predictive interpretation/faithfulness phase for the already-frozen BioB3P-Trust T4+D1 system. This phase must not alter the predictive model, MI700 configuration, threshold, calibration, seeds, ensemble weights, or official 85+85 result.

## Why v1.1 supersedes v1

v1.1 retains the strong cross-fitted design from v1 but prospectively hardens it before any XAI result is produced. It revalidates every lock-bound code/input/state hash on every scientific run; refuses retrospective protocol locking if any XAI result already exists; freezes exact feature-group sentinels from the authoritative Fusion2121 ordering; reconstructs full-precision D1 thresholds from hash-bound inner OOF states; reproduces historical T4 probabilities and hard decisions before explanation; corrects the old signed-LeRF semantic problem; averages four deterministic random faithfulness controls; adds exact RichRep-vs-ESM2 two-player Shapley decomposition; adds cumulative empirical-donor faithfulness with fixed donor trajectories; adds Shapley convergence; adds class-conditional attribution; makes support-vs-cosine-stability the single primary support-XAI association; and freezes all primary development conclusions before any protected confirmatory XAI.

## Frozen XAI architecture

- **Primary cohort:** 682 unique development peptides = all 341 BBBP+ plus deterministic SHA-selected 341 BBBP−.
- **Cross-fitting:** each of those same 682 peptides is explained only by its held-out outer-fold model for all five seeds = 3,410 held-out explanation instances.
- **Supergroups:** RichRep841 vs ESM2-650M1280, direct occlusion plus exact two-player Shapley on decision logit.
- **Families:** AAC, DPC, CTDC, CTDT, CTDD, PAAC, QSOrder, APAAC, GAAC, Moran, Geary, ESM2.
- **Centered attribution:** selected standardized coordinates are replaced by zero = outer-training mean after fold-local scaling.
- **Primary faithfulness:** MoDSF (most decision-supporting first), RandomMean (four deterministic random orders), LRF (least absolute-relevance first), plus MOF (most-opposing first) as a diagnostic.
- **Donor robustness:** 136 prespecified peptides; four deterministic outer-training donor rows; the same donor is retained along each cumulative replacement trajectory.
- **Permutation-Shapley:** 64 prespecified peptides nested inside the donor cohort; 32 antithetic paths; convergence compares 16 versus 32 paths.
- **Stability:** five-seed Spearman, cosine, Top-3 Jaccard, attribution entropy, effective explanatory groups and Top-3 concentration.
- **Support-aware explanation reliability:** primary association = mean training-support similarity vs cross-seed cosine explanation stability. Secondary associations receive Holm correction. Error difficulty uses fraction of five seeds misclassifying the peptide.
- **Protected XAI:** only after the primary development XAI results are complete and cryptographically frozen. It directly explains the official arithmetic-mean five-seed protected ensemble; it cannot change any method or predictor.
- **External XAI:** not performed because no strict compatible independent external panel was established.

## Q1 outputs

The phase writes CSV plus LaTeX Q1 tables for supergroup importance, family importance, class-conditional family importance, centered faithfulness, empirical-donor faithfulness, cross-method agreement, Shapley convergence, explanation stability, support strata, support associations, selection-vs-attribution, development-to-protected family transfer, supergroup transfer, protected ensemble faithfulness and protected stability.

Figures are emitted as **600-dpi PNG + vector PDF + SVG** and are explicitly labeled X1-X15: supergroup exact Shapley, family attribution, class-conditional attribution, centered faithfulness, donor faithfulness, method agreement, Shapley convergence, support-vs-stability, faithfulness-by-support, instability-vs-error-frequency, selection-vs-attribution, development-protected transfer, supergroup transfer, protected ensemble faithfulness and protected stability.

## Execution order

From `~/BioB3P_Trust` in `fedssp_gpu`:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/biob3p_xai_matplotlib
```

Install:

```bash
python ~/Downloads/BioB3P_Trust_XAI_Faithfulness_v1_1_FINAL_2026-09-01/INSTALL_BioB3P_XAI_Faithfulness_v1_1.py --root ~/BioB3P_Trust
```

1. **Lock before scientific XAI:**

```bash
python code/167_attempt5_lock_xai_protocol_v1_1.py
```

2. **Runtime/reproduction canary only:**

```bash
time taskset -c 0-7 \
  PYTHONWARNINGS='ignore:auto_scale_n_estimators is deprecated:FutureWarning' \
  python code/168_attempt5_xai_primary_crossfitted_v1_1.py --canary
```

**STOP after the canary and inspect its full output.** The canary produces no scientific XAI conclusion.

3. After canary approval, full 25-fold cross-fitted primary XAI (restart-safe at completed-fold granularity):

```bash
time taskset -c 0-7 \
  PYTHONWARNINGS='ignore:auto_scale_n_estimators is deprecated:FutureWarning' \
  python code/168_attempt5_xai_primary_crossfitted_v1_1.py
```

4. Aggregate primary Q1 analysis:

```bash
python code/169_attempt5_xai_primary_analyze_q1_v1_1.py
```

5. **Freeze the development XAI conclusions before protected XAI:**

```bash
python code/170_attempt5_freeze_xai_primary_conclusions_v1_1.py
```

6. Protected confirmatory XAI only:

```bash
time taskset -c 0-7 \
  PYTHONWARNINGS='ignore:auto_scale_n_estimators is deprecated:FutureWarning' \
  python code/171_attempt5_xai_protected_confirmatory_v1_1.py
```

The protected runner uses per-seed checkpointed pass-1 and pass-2 states so an interrupted confirmatory analysis can resume without changing methodology.

7. Final Q1 transfer/stability closure:

```bash
python code/172_attempt5_xai_final_q1_v1_1.py
```

8. Evidence package:

```bash
bash code/173_pack_attempt5_xai_evidence_v1_1.sh ~/BioB3P_Trust
```

## Mandatory interpretation boundary

A feature family can be important to the frozen model without being a causal determinant of BBB penetration. Perturbation faithfulness tests whether the explanation tracks model behavior under the prespecified interventions; it does not establish a biological mechanism. MI-selection frequency is reported separately and is never equated with predictive attribution.

If any lock, reconstruction, hash, exact D1 decision, cardinality, or artifact-integrity check fails, **stop instead of editing outputs or loosening tolerances after seeing scientific results.**
