# BioB3P-Trust — Stage 4 BiMamba2 Gate S Protocol v1.1

**Status:** Corrected implementation protocol before Stage 4 training.

## Why v1.1 supersedes v1.0

The isolated environment successfully imported `mamba-ssm==2.2.6.post3`, but the v1.0 CUDA preflight failed in the fused memory-efficient path because `causal_conv1d_fwd_function` was `None`.

Inspection of the official Mamba 2.2.6.post3 source shows:
- `causal-conv1d` is optional and its install dependency is commented out;
- the fused `mamba_split_conv1d_scan_combined` path directly calls causal-conv1d helper functions;
- the non-fused Mamba2 path explicitly falls back to the module's ordinary PyTorch depthwise `Conv1d` when causal-conv1d is absent.

Therefore v1.1 uses:

`Mamba2(..., use_mem_eff_path=False)`

This avoids adding another compiled CUDA extension to the isolated environment.

For BioB3P-Trust peptides (length <=50), the runtime penalty is acceptable. The scientific sequence-state model remains Mamba2; the change is the implementation path for the local causal convolution and fused execution.

## Frozen architecture

Input:
- cached frozen ESM2-150M residue embeddings, 640 dimensions

Projection:
- 640 -> 64
- LayerNorm
- GELU
- dropout 0.30

Bidirectional Mamba2:
- one forward block
- one backward block
- d_model 64
- d_state 64
- d_conv 4
- expand 2
- headdim 64
- chunk_size 64
- `use_mem_eff_path=False`

Fusion/pooling:
- concatenate forward/backward states -> 128
- masked learned attention pooling
- LayerNorm + dropout + binary classifier

## Evaluation

Unchanged from Stage 4 v1.0:
- B-PRIMARY training pool only
- protected 85+85 test unopened
- seeds 101, 202, 303
- stratified 5-fold outer CV
- stratified 3-fold inner CV
- inner AUPRC early stopping
- inner OOF threshold selection by MCC
- median inner best epoch for outer-training refit
- weighted BCE using active training partition only

## Resume contract

- atomic checkpoint after every completed epoch
- durable inner-fold results
- durable outer-fold results
- automatic skip/reuse on restart
- run fingerprint validation
- Ctrl+C once requests a safe pause after the current epoch

## Gate S

Current sequence-head leader:
- BiGRU MCC 0.5109 ± 0.0621
- AUPRC 0.5680 ± 0.0395
- AUROC 0.9097 ± 0.0139

BiMamba2 must earn its complexity. Formal paired OOF comparison is performed later; mean differences alone are not treated as significance tests.
