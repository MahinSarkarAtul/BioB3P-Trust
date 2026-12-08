# BioB3P-Trust — Stage 4 BiMamba2 Gate S Protocol v1.0

**Status:** Frozen before execution.

## Evidence entering Stage 4

Current B-PRIMARY development results:

- ESM2 mean-pool + PhysChem + XGBoost: MCC 0.4783 ± 0.0446; AUPRC 0.5062 ± 0.0432; AUROC 0.9008 ± 0.0148
- learned residue attention: MCC 0.4921 ± 0.0460; AUPRC 0.5257 ± 0.0360; AUROC 0.9031 ± 0.0105
- tiny BiGRU: MCC 0.5109 ± 0.0621; AUPRC 0.5680 ± 0.0395; AUROC 0.9097 ± 0.0139

The BiGRU is therefore the current sequence-head leader. Mean differences alone are not treated as significance tests.

## Why Mamba2

Stage 4 uses the current stable Mamba-2 block exposed by the official `mamba-ssm` package rather than forcing Mamba-3 into the critical path. The official package documentation describes `Mamba2` and notes that Mamba-3 requires a source installation. Mamba-3 may be considered later only if the core evidence justifies the added software and experimental scope.

## Data

Only B-PRIMARY training pool:
- 341 positives
- 6780 negatives

Protected B3BPFN 85+85 test remains unopened.
Track A-LIT is not used for model selection.

## BiMamba2 architecture

Input:
- frozen ESM2-150M residue embeddings, dimension 640

Projection:
- 640 -> 64
- LayerNorm
- GELU
- dropout 0.30

Bidirectional Mamba-2:
- one forward Mamba2 block
- one independent backward Mamba2 block
- d_model = 64
- d_state = 64
- d_conv = 4
- expand = 2
- headdim = 64
- chunk_size = 64

Backward direction:
- only the valid residue prefix is reversed for each peptide
- padded positions remain trailing padding
- the backward output is length-aware reversed back to original residue order

Fusion:
- concatenate forward and backward states -> 128 dimensions
- masked attention pooling over true residues only
- LayerNorm + dropout + binary classifier

This keeps the final bidirectional residue-state width at 128, matching the 128-dimensional BiGRU output used in Stage 3.

## Training/evaluation

Same design as Stage 3:
- seeds: 101, 202, 303
- outer CV: 5-fold stratified
- inner CV: 3-fold stratified
- max epochs: 40
- early-stopping patience: 6
- optimizer: AdamW
- weighted BCE; positive weight derived from the active training partition only
- threshold: selected from inner OOF predictions by MCC
- final outer refit epochs: median of inner best epochs
- protected test is never parsed

## Gate S decision

BiMamba2 is retained only if it earns its complexity. Operational guidance:

- clear keep: approximately +0.02 MCC over BiGRU, or
- smaller mean gain accompanied by convincing AUPRC/consistency/generalization evidence

Otherwise BiGRU remains the sequence winner.

This is an operational project gate, not a statistical-significance rule. Formal paired comparisons are performed later using stored OOF predictions.

## Resume / pause contract

Stage 4 introduces project-wide resumability for long runs.

The script:
- writes an atomic checkpoint after every completed epoch
- writes durable completed-inner-fold artifacts
- writes durable completed-outer-fold artifacts
- automatically detects and skips completed work when rerun
- resumes an interrupted fit from its last completed epoch
- validates a run fingerprint before accepting old checkpoints

Graceful pause:
- press Ctrl+C **once**
- the script finishes the current epoch, atomically saves its checkpoint, and exits
- rerun the same command to continue

Unexpected interruption/power loss:
- rerun the same command
- at most the currently incomplete epoch is repeated

A second Ctrl+C forces immediate exit; the previous completed-epoch checkpoint remains available.

All future long BioB3P-Trust training scripts should follow this resume contract.
