# BioB3P-Trust

**Leakage-audited performance and reliability evaluation of blood–brain barrier-penetrating peptide prediction: BioB3P-Trust**

Research code and numerical evidence for the BioData Mining manuscript, revision snapshot 2026-12-08. This is a **release candidate** for author and license approval, not a published or externally reviewed repository. No manuscript supplementary PDF is required to use this code package.

## Overview

BioB3P-Trust combines frozen ESM2-650M attended-token sum embeddings (1,280 features) with 841 physicochemical descriptors, using fold-local MI700 and TabPFN V2.6. The historical development cohort contains 7,121 unique peptides (341 positive, 6,780 negative). The protected cohort contains 170 exact-disjoint peptides (85 per class); it is not similarity-separated or independently sourced. Historical protected probabilities and the fixed decision threshold were not changed by the December revision.

The December development-only assessment uses 5,331 similarity components and one five-fold grouped split with three-fold inner OOF threshold selection, fixed previously selected configurations and five matched branches. Results describe a conditional retrospective assessment, not independent model selection. Fusion is not demonstrably superior to RichRep alone on target MCC and ranking metrics under the unadjusted paired intervals. The protected similarity audit is post-hoc.

## Repository map

| Path | Contents |
| --- | --- |
| `code/` | Original historical research code, including retained and unsuccessful branches; source bytes preserved. |
| `scripts/` | Executed December grouping, pilot v2, grouped evaluation and CPU audit scripts; failed pilot v1 is explicitly archived. |
| `protocols/`, `locks/`, `audits/`, `data/manifests/` | Historical protocols, execution locks, provenance and environment records; selected raw inputs withheld. |
| `results/`, `reports/` | Archived numerical outputs, job metadata, original aggregate tables, negative-result evidence, and exact December grouped CSVs. |
| `evidence/gate05/` | Complete compact CPU audit output archive, including historical evidence, 10,000-resample grouped intervals and paired differences. |
| `evidence/numeric_projections/` | Sequence-free numeric projections of selected historical prediction exports. These are derived copies, not replacements for the original hashed source files. |
| `evidence/historical_archive_inventory.csv` | Original source-file inventory, SHA-256, inclusion/withholding decision. |
| `evidence/replay_input_requirements.csv` | Known exact input/checkpoint hashes and availability. |
| `reproduction/` | CPU numerical verifier, hash verifier, optional local binary checkpoint exporter and reference environments. |

## Quick verification (no GPU, raw sequences, model download or model fitting)

Use an isolated Python environment. The CPU requirement file is a reference to the recorded numerical stack, not a full transitive lock.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/requirements-cpu.txt
python reproduction/verify_release_hashes.py
python reproduction/verify_saved_results.py
```

The second verifier independently checks the exact exported Gate04 and Gate05 hashes, five outer and 15 inner grouped partitions, all 25 inner-OOF decision thresholds, every reported fold and pooled point metric, the five-refit protected ensemble mean, confusion matrix, protected point metrics and similarity counts. It uses saved numerical predictions; it does not certify all historical training operations or recompute alignments. See `REPRODUCTION.md` for the actual original execution paths and limitations. All archived scripts must be inspected before execution; some historical shell scripts repair environments, clean obsolete outputs, or implement retired branches. Do not run all scripts as a batch.

## Data and model sources

- DeepB3P: https://github.com/GreatChenLab/deepB3P
- B3BPFN: https://github.com/Carsonn-Liu/B3BPFN
- ESM2 encoder: https://huggingface.co/facebook/esm2_t33_650M_UR50D
- TabPFN: https://github.com/PriorLabs/TabPFN

No raw upstream peptide databases, third-party model weights, proprietary caches, internal manuscript/reviewer PDFs, private author email list or fitted historical model states are shipped. Several exact sequence-bearing research inputs and binary artifacts remain local; consult the original authors and upstream licenses. The exact V2.6 checkpoint SHA-256 is `0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a`. The protected raw frozen prediction CSV's historical SHA-256 is `d9f0db67c890988e60ad908be9552eb45f3990ce8602319d5c6b7fd3a459aae2`; the included numeric projection intentionally has a different hash.

## Principal numerical results

| Configuration | Natural MCC | Target MCC (50% prior) | AUROC | AUPRC |
| --- | ---: | ---: | ---: | ---: |
| Fusion TabPFN | 0.3544 | 0.6258 | 0.9043 | 0.4887 |
| ESM2 TabPFN | 0.2962 | 0.5743 | 0.8788 | 0.4437 |
| RichRep TabPFN | 0.3219 | 0.6158 | 0.8983 | 0.4872 |
| Fusion logistic | 0.2268 | 0.4777 | 0.8492 | 0.2968 |
| Length logistic | 0.1496 | 0.3460 | 0.7207 | 0.1010 |

Frozen protected results: TP 73, TN 78, FP 7, FN 12; MCC 0.7778, AUROC 0.9517, AUPRC 0.9598. The December alignment audit found 54/170 maximum-identity neighbors at ≥80% (also when requiring ≥80% bidirectional coverage), versus 51/170 when selecting the maximum-score neighbor. These are separate definitions. Protected cluster intervals use 165 protected-only components and fixed predictions. See CSVs rather than rounded values here for analysis.

## Release and citation

See `LICENSE_PENDING.md` and `RELEASE_CHECKLIST.md` before public publication. Cite the final manuscript after author approval and update the repository metadata when a DOI and versioned URL exist. No journal DOI or public GitHub release is claimed here.
