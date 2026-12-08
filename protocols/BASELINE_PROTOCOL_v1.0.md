# BioB3P-Trust — Baseline Protocol v1.0

**Status:** Frozen before the first model score.

## Primary development rule

All architecture and baseline decisions are made using the **B3BPFN training pool only**:

- 341 positive training sequences
- 6780 negative training sequences

The released B3BPFN test set (85 positive + 85 negative) is protected and is not used for:

- feature definition based on outcome
- scaling
- feature selection
- hyperparameter selection
- threshold selection
- architecture selection
- early stopping decisions

The protected test is opened only after a finalist pipeline is frozen.

Track A-LIT is likewise not used to tune the model. It is retained for later literature-comparable evaluation after model selection.

## Stage 0/1 experiments

1. **Length-only logistic regression**
2. **Four-feature biological logistic regression**
   - length
   - net charge at pH 7.4
   - GRAVY
   - aromatic fraction
3. **Compact physicochemical logistic regression**
4. **Compact physicochemical XGBoost**
5. **Shuffled-label physicochemical logistic sanity control**

## Compact physicochemical representation

The initial fixed feature set is:

- length
- molecular weight
- net charge at pH 7.4
- charge density at pH 7.4
- isoelectric point
- GRAVY
- aromatic fraction
- hydrophobic-residue fraction
- polar-residue fraction
- positive-residue fraction
- negative-residue fraction
- proline fraction
- glycine fraction

This is intentionally compact. CTD/iFeature families are **not** added before the first baseline result.

## Validation design

- outer CV: 5-fold stratified
- fixed seeds: 101, 202, 303
- threshold selection: inner 3-fold OOF predictions from the outer-training fold only
- threshold objective: MCC
- no test-based threshold tuning
- no feature selection in Stage 0/1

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

## Model-selection discipline

Stage 0/1 exists to establish the amount of signal available from simple sequence-derived biology before PLM modeling.

No advanced architecture is justified until these results are recorded and hashed.

## Non-negotiable leakage rule

The B3BPFN protected test set and Track A-LIT test set must not be repeatedly inspected during model development.

**Baseline Protocol v1.0 is frozen before execution.**
