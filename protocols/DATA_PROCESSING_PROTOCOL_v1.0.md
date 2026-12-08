# BioB3P-Trust — Dataset Processing Protocol v1.0
## Stage 4A / Scientific Plan v1.4 execution lock

### Purpose
Preserve the published BBBP datasets, preserve biologically meaningful sequence variation,
and improve predictive representation without using the protected B-PRIMARY test to select
features, models, sampling ratios, thresholds, or calibration parameters.

### Track roles
- A-LIT: DeepB3P released benchmark. Historical/literature comparability only.
- B-PRIMARY: B3BPFN fixed split. Primary development dataset; protected 85+85 test is not used by model-development code.
- C-ROBUST: prespecified similarity / property-matched / CPP / length challenges.
- D-EXTERNAL: genuinely new, endpoint-compatible, decontaminated evidence.

### Immutable raw layer
Raw repository files are never overwritten. Every source file receives SHA-256, byte size,
path, row/record count where appropriate, and source-role metadata.

### Canonical sequence layer
For computational identity only:
1. uppercase;
2. remove all whitespace;
3. retain raw sequence separately;
4. validate symbols against the 20 canonical amino-acid alphabet;
5. compute SHA-256 of the canonical sequence.

No unknown or modified residue is silently mapped to a canonical amino acid.

### Duplicate and homology policy
- A-LIT: released split stays unchanged; overlap is reported as an audit variable.
- B-PRIMARY: released exact-disjoint split stays unchanged.
- No global CD-HIT / global similarity deletion is performed.
- Sequence similarity becomes an evaluation/stress-test variable rather than a deletion rule.
- Strict external data exclude exact development overlap and are additionally similarity/provenance screened.

### B-PRIMARY development contract
Development pool:
- positives: 341
- negatives: 6780
- total: 7121

Protected evaluation:
- positives: 85
- negatives: 85

Model-development scripts must not parse the protected test FASTAs.

### Representation layers

#### BioCore v1.0
Freeze the already-used 13-feature representation:
- length
- molecular weight
- net charge at pH 7.4
- charge density
- isoelectric point
- GRAVY
- aromatic fraction
- hydrophobic fraction
- polar fraction
- positive fraction
- negative fraction
- proline fraction
- glycine fraction

Stage 4A audits the exact prior implementation before any new BioCore calculation is accepted.

#### RichRep
Literature-faithful broad sequence descriptors, initially targeting the B3BPFN-reported families:
- AAC
- DPC type 1
- CTDC
- CTDT
- CTDD
- PAAC
- QSOrder
- APAAC
- GAAC
- Moran
- Geary

The exact tool/version, family names, dimensions, missing-value behavior, column ordering,
and final fused dimensionality must be verified before training.

#### BioHybrid
BioCore is always retained. RichRep residual descriptors are filtered/selected using only
the active training partition.

### What may be cached globally
Only deterministic sequence-only transformations:
- canonical sequence
- sequence SHA-256
- raw descriptor values
- BioCore values after implementation provenance is locked
- frozen ESM embeddings
- sequence length
- model-independent similarity annotations

### What must be fit inside training data only
- imputation parameters
- low-variance filter
- scaling parameters
- mutual-information scores/ranks
- K
- imbalance strategy
- negative undersampling draw
- classifier hyperparameters
- late-fusion weights
- classification threshold
- calibration parameters

### Initial performance funnel
1. XGBoost screen first.
2. Representations: BioCore, RichRep_K, BioHybrid_K.
3. K grid for rich branches: {100, 300, 500, 700}.
4. Initial imbalance strategies: weighted full-data vs training-only 1:5 undersampling.
5. Screening undersampling: 3 deterministic draws.
6. Only the top one or two configurations reach TabPFN.
7. Existing residue-BiGRU is compared after the tabular winner is known.
8. Late fusion is trained with nested OOF predictions inside outer training only.

### Nested CV
- screening seeds: 101, 202, 303
- outer CV: 5 folds
- inner CV: 3 folds
- inner CV selects representation / K / imbalance / hyperparameters / threshold
- outer validation estimates the full selection procedure
- protected test is not part of CV

### Protected-test rule
No development script may load:
- test_pos.fasta
- test_neg.fasta

A separate final evaluation program will require a frozen lock file and hashes.

### Negative handling
The full 6780-negative training pool remains immutable.
1:5 undersampling creates fold-specific training views only; it does not rewrite the dataset.

### Challenge sets
C-SIM, C-MATCH and C-CPP are mandatory stress tests, but their final outcomes are not used
to repeatedly tune the model. Their manifests are constructed/frozen before final evaluation.

### External evaluation
Quantitative external AUROC/AUPRC requires >=30 positives and >=30 negatives after strict
decontamination and endpoint harmonization. Otherwise the result is explicitly case-level /
shift analysis.

### Core rule
A preprocessing or dataset-membership decision is never changed merely because a later model score is disappointing.
