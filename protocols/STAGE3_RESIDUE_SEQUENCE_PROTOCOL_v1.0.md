# BioB3P-Trust — Stage 3 Residue-Aware Sequence Protocol v1.0

**Status:** Frozen before Stage 3 execution.

## Current locked development leader

Stage 2B ESM2 mean-pool + PhysChem + XGBoost:
- MCC: 0.4783 ± 0.0446
- AUPRC: 0.5062 ± 0.0432
- AUROC: 0.9008 ± 0.0148

This result establishes that frozen ESM2 and compact physicochemistry contain complementary nonlinear signal.

## Stage 3 question

Does preserving residue order and learning residue-level aggregation improve on fixed mean pooling?

## Data

Only B-PRIMARY training pool:
- 341 positives
- 6780 negatives

Protected B3BPFN 85+85 test remains unopened.
Track A-LIT is not used for model selection.

## Frozen residue representation

- source: cached `esm2_t30_150M_UR50D` layer-30 residue embeddings
- dimension: 640 per residue
- ESM2 remains frozen
- true sequence lengths are retained
- padded positions are masked and never pooled as residues

## Experiment 1 — learned attention pooling

Per residue:
- 640 -> 128 projection
- LayerNorm
- GELU
- dropout 0.30

Attention:
- 128 -> 64 -> 1
- masked softmax over true residue positions
- weighted residue sum

Classifier:
- LayerNorm
- dropout 0.30
- linear binary logit

Attention weights are model aggregation weights, not treated as causal explanations.

## Experiment 2 — tiny BiGRU

Per residue:
- 640 -> 128 projection
- LayerNorm
- GELU
- dropout 0.30

Sequence encoder:
- 1-layer bidirectional GRU
- hidden size 64 per direction

Pooling:
- learned masked attention over 128-dimensional bidirectional states

Classifier:
- LayerNorm
- dropout 0.30
- linear binary logit

## Training

- optimizer: AdamW
- weighted BCE, with positive weight computed from the current training partition only
- full B-PRIMARY training pool retained; no undersampling
- outer CV: stratified 5-fold
- seeds: 101, 202, 303
- inner CV: stratified 3-fold within each outer-training partition
- inner models use early stopping on inner validation AUPRC
- inner OOF probabilities select the MCC threshold
- median inner best epoch is used to refit on the complete outer-training partition
- outer validation is touched only after epoch count and threshold are fixed

## Progress reporting

The script reports:
- active experiment
- seed
- outer fold
- inner fold
- current training epoch
- best inner AUPRC
- outer-fold completion
- percent complete
- elapsed time
- empirical ETA

## Decision

Stage 3 is a representation/sequence-head screen.

No PhysChem fusion is added to these sequence heads yet. The better residue-aware sequence head will later be compared fairly with BiMamba. Only the surviving sequence head is then fused with PhysChem.

The protected test remains unopened throughout architecture selection.
