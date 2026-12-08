# BioB3P-Trust

Research code and numerical evidence for *Leakage-audited performance and reliability evaluation of blood–brain barrier-penetrating peptide prediction: BioB3P-Trust*.

The study evaluates frozen ESM2-650M embeddings and physicochemical descriptors with fold-local mutual-information selection and TabPFN V2.6. It examines leakage, class imbalance, operating policies, calibration, uncertainty and representation controls. The authors have approved release of the research repository. Original author-owned software is licensed under the MIT License. Third-party materials retain their respective terms.

## Verify the results

Python 3.10 is recommended. Verification uses saved predictions and requires no GPU, model download or model fitting.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/requirements-cpu.txt
python reproduce.py verify
```

To independently recompute the conditional grouped bootstrap intervals (10,000 draws):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py bootstrap --out ./bootstrap_replay
```

Use a new output directory. The independent bootstrap does not recover the original random-number draw stream. See the [reproduction guide](REPRODUCTION.md) for the recorded environments, historical execution commands and limitations.

## Repository structure

| Directory | Contents |
| --- | --- |
| `reproduction/` | CPU verification, bootstrap and checkpoint export |
| `code/` | Original feature extraction, training and analysis implementations |
| `scripts/` | Executed grouped validation and additional CPU audits |
| `protocols/`, `locks/`, `audits/` | Experimental configurations and provenance |
| `results/`, `reports/` | Historical outputs, grouped predictions and numerical tables |
| `evidence/` | Statistical evidence, numerical projections and file inventories |
| `docs/` | Code index and preserved release notes |

The [code index](docs/code_index.md) maps descriptive workflow names to the original scripts. Historical filenames, comments, locks and source bytes are retained because they identify the executed experiments. Some original scripts perform environment changes or retired analyses; do not execute the entire `code/` directory as a batch.

## Principal results

The development cohort contains 7,121 peptides (341 positive, 6,780 negative). The retrospective grouped assessment uses 5,331 similarity components, five outer folds and three inner folds. Previously selected model configurations are held fixed.

| Grouped configuration | MCC | Target MCC (50% prior) | AUROC | AUPRC |
| --- | ---: | ---: | ---: | ---: |
| Fusion + TabPFN | 0.3544 | 0.6258 | 0.9043 | 0.4887 |
| ESM2 + TabPFN | 0.2962 | 0.5743 | 0.8788 | 0.4437 |
| RichRep + TabPFN | 0.3219 | 0.6158 | 0.8983 | 0.4872 |
| Fusion + logistic regression | 0.2268 | 0.4777 | 0.8492 | 0.2968 |
| Length + logistic regression | 0.1496 | 0.3460 | 0.7207 | 0.1010 |

The frozen protected cohort (85 positive and 85 negative peptides) yielded MCC 0.7778, AUROC 0.9517 and AUPRC 0.9598. It is exact-disjoint, not similarity-separated or independently sourced. The post-hoc alignment audit found 54/170 peptides with a development neighbor at or above 80% maximum identity, including when requiring at least 80% bidirectional coverage. Fusion is not demonstrably superior to RichRep alone on target MCC and ranking metrics under the unadjusted paired intervals.

## Data and model sources

- [DeepB3P](https://github.com/GreatChenLab/deepB3P)
- [B3BPFN](https://github.com/Carsonn-Liu/B3BPFN)
- [ESM2-650M](https://huggingface.co/facebook/esm2_t33_650M_UR50D)
- [TabPFN](https://github.com/PriorLabs/TabPFN)

Third-party weights, raw datasets and certain local binary artifacts are not included. The distributed numeric evidence can be verified independently; full retraining requires the original inputs, caches and model artifacts. See [release notes](docs/release_notes_2026-12-08.md) for the original package description and exact checkpoint references.

## Release and citation

Original author-owned software is available under the [MIT License](LICENSE). See the [third-party licensing notices](LICENSE_PENDING.md) and [release checklist](RELEASE_CHECKLIST.md). Citation metadata will be finalized with the manuscript. The repository does not claim a journal DOI or full end-to-end reproduction from a clean clone.
