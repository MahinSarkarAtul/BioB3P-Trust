# BioB3P-Trust — ESM2 Stage 2 Protocol v1.0

**Status:** Frozen before Stage 2 execution.

## Purpose

Measure how much predictive signal is present in a frozen ESM2-150M representation before adding attention, recurrent/state-space layers, physicochemical fusion, or structure.

## Development data

Only the B-PRIMARY training pool is used:

- 341 positives
- 6780 negatives

The protected 85+85 B3BPFN test is not read.

Track A-LIT is not used for model selection.

## Foundation model

- model: `esm2_t30_150M_UR50D`
- representation layer: 30
- model frozen
- no gradient updates to ESM2
- mean pooling uses residue tokens only; BOS/EOS are excluded

## Cached outputs

The script stores:

1. residue-level embeddings in float16 for later sequence-head experiments
2. mean-pooled embeddings in float32
3. a sequence/hash manifest
4. cache metadata including model identity and embedding dimension

The cache is accepted only if sequence SHA-256 order matches the current B-PRIMARY training data exactly.

## Evaluation

- model: balanced logistic regression on mean-pooled ESM2 embeddings
- outer CV: stratified 5-fold
- seeds: 101, 202, 303
- threshold selection: inner 3-fold OOF predictions using outer-training data only
- threshold objective: MCC
- scaling: fitted inside each training fold only

## Metrics

Primary:
- MCC
- AUPRC

Secondary:
- AUROC
- balanced accuracy
- sensitivity
- specificity
- F1

## Decision

This is a representation baseline, not a final architecture.

The next planned experiment is learned pooling / compact sequence-head evaluation using the cached residue embeddings. No protected test is opened after Stage 2.
