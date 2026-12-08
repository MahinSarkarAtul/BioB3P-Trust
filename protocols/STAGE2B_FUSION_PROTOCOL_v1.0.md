# BioB3P-Trust — Stage 2B Fusion Protocol v1.0

**Status:** Frozen before execution.

## Why this stage exists

Stage 0/1 showed that compact physicochemical XGBoost is currently stronger than frozen ESM2-150M mean-pooling logistic regression on MCC and AUPRC, while ESM2 mean pooling is slightly stronger on AUROC. This creates a direct, testable question: are the two representations complementary, or is the ESM2 mean-pool signal redundant with physicochemistry?

This is deliberately tested before adding BiGRU/BiMamba so that architectural complexity is earned rather than assumed.

## Protected data rule

Only the B-PRIMARY training pool is used. The B3BPFN 85+85 protected test set is not parsed. Track A-LIT is not used for tuning.

## Frozen experiments

1. ESM2-150M mean pool + XGBoost
2. ESM2-150M mean pool + compact PhysChem + logistic regression
3. ESM2-150M mean pool + compact PhysChem + XGBoost

The Stage 0/1 PhysChem-XGBoost and Stage 2 ESM2-logistic numbers are retained as prior locked comparators and are not altered.

## Representation

ESM2:
- cached 640-dimensional mean-pooled representation from Stage 2

PhysChem:
- the same fixed 13-feature vector from Baseline Protocol v1.0

No new features and no feature selection are introduced here.

## CV and thresholding

- seeds: 101, 202, 303
- outer: stratified 5-fold
- threshold selection: inner 3-fold OOF predictions from outer-training data only
- threshold objective: MCC
- scaling for logistic regression: training-fold only
- XGBoost: same frozen Stage 0/1 parameterization

## Primary interpretation

Keep simple fusion if it improves the best component model in MCC or AUPRC by a practically useful amount (approximately 0.01 or more), or if a smaller gain is unusually consistent across folds/seeds.

If simple fusion does not improve the components, do not repeatedly tune it. Move to residue-aware pooling / BiGRU.

## Progress reporting

All BioB3P-Trust scripts from this stage onward should report:
- current experiment
- seed/fold
- completed/total units
- percent complete
- elapsed time
- estimated time remaining (ETA)

Runtime estimates are empirical and update as units complete.
