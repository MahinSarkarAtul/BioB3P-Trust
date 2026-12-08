# BioB3P-Trust Attempt 5 — T4 Target-Prior Decision Audit v1.0

This phase uses only already-generated **development** evidence. It performs **no model training** and must not access the protected benchmark.

## Install the three code files

Copy these files into `~/BioB3P_Trust/code/`:

- `40_attempt5_lock_t4_target_prior_v1.py`
- `41_attempt5_t4_target_prior_decision_audit_v1.py`
- `42_pack_attempt5_t4_target_prior_evidence.sh`

Then:

```bash
cd ~/BioB3P_Trust
conda activate fedssp_gpu
export CUBLAS_WORKSPACE_CONFIG=:4096:8
chmod +x code/40_attempt5_lock_t4_target_prior_v1.py \
         code/41_attempt5_t4_target_prior_decision_audit_v1.py \
         code/42_pack_attempt5_t4_target_prior_evidence.sh
```

## 1. Pure self-test

```bash
python code/41_attempt5_t4_target_prior_decision_audit_v1.py --self-test
```

Expected:

```text
SELF-TEST: PASS
```

## 2. Create the immutable pre-analysis lock

```bash
python code/40_attempt5_lock_t4_target_prior_v1.py
```

Do not edit the three phase code files after this lock is created.

## 3. Evidence preflight

```bash
python code/41_attempt5_t4_target_prior_decision_audit_v1.py --preflight-only
```

Expected key lines:

```text
ATTEMPT5 TARGET-PRIOR PREFLIGHT: PASS
Combined OOF records : 35605
Complete inner states: 25/25
Protected benchmark  : NOT ACCESSED
Model training        : NONE
```

## 4. Official audit

```bash
python code/41_attempt5_t4_target_prior_decision_audit_v1.py
```

The runner verifies all locked inputs again, reproduces every historical D0 threshold from its inner OOF state, derives D1 from the same inner OOF only, applies both to the historical untouched outer-fold probabilities, and writes paired evidence.

## 5. Package the evidence

```bash
bash code/42_pack_attempt5_t4_target_prior_evidence.sh
```

Upload the resulting:

```text
~/BioB3P_Attempt5_T4_TargetPrior_Evidence_YYYYMMDD_HHMMSS.zip
```

## Scientific interpretation

- D0 is the original Stage4B3D natural-development-prevalence decision policy.
- D1 optimizes MCC for a predeclared target positive prevalence of 0.50 using only inner OOF predictions.
- This phase changes **thresholds only**, not model probabilities.
- A D1 improvement is **not** a protected-test result and must never be reported as one.
- The protected benchmark remains excluded from predictive development.
