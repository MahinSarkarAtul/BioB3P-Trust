#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
cd "$ROOT"
STAGE="attempt5_xai_faithfulness_v1_1"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_XAI_Faithfulness_v1_1_Evidence_${STAMP}"
ZIP="${OUT}.zip"
mkdir -p "$OUT"/{code,locks,inputs,results,reports,audits,parent_provenance,environment}

req=(
  "locks/$STAGE/ATTEMPT5_XAI_PROTOCOL_LOCK_v1.1.json"
  "locks/$STAGE/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.json"
  "reports/$STAGE/ATTEMPT5_XAI_PRIMARY_Q1_CLOSURE_v1.1.json"
  "reports/$STAGE/ATTEMPT5_XAI_FINAL_Q1_CLOSURE_v1.1.json"
  "audits/$STAGE/ATTEMPT5_XAI_PROTECTED_CONFIRMATORY_AUDIT_v1.1.json"
)
for p in "${req[@]}"; do [[ -f "$p" ]] || { echo "MISSING REQUIRED FINAL XAI ARTIFACT: $p" >&2; exit 2; }; done

for f in \
 code/attempt5_xai_common_v1_1.py \
 code/167_attempt5_lock_xai_protocol_v1_1.py \
 code/168_attempt5_xai_primary_crossfitted_v1_1.py \
 code/169_attempt5_xai_primary_analyze_q1_v1_1.py \
 code/170_attempt5_freeze_xai_primary_conclusions_v1_1.py \
 code/171_attempt5_xai_protected_confirmatory_v1_1.py \
 code/172_attempt5_xai_final_q1_v1_1.py \
 code/173_pack_attempt5_xai_evidence_v1_1.sh; do cp --parents "$f" "$OUT"; done
cp -a "locks/$STAGE/." "$OUT/locks/"
cp -a "inputs/$STAGE/." "$OUT/inputs/"
cp -a "results/$STAGE/." "$OUT/results/"
cp -a "reports/$STAGE/." "$OUT/reports/"
cp -a "audits/$STAGE/." "$OUT/audits/"

# Small parent-provenance artifacts only. Never package raw protected features/datasets/model weights.
for f in \
 locks/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json \
 audits/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_AUDIT_v1.0.json \
 locks/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json \
 locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json \
 audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json \
 results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_METRICS.json \
 results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_PREDICTION_AUDIT.json; do
  [[ -f "$f" ]] && cp --parents "$f" "$OUT/parent_provenance/"
done

python - <<'PY' > "$OUT/environment/XAI_RUNTIME_ENVIRONMENT.txt"
import platform, sys
print('python=',sys.version.replace('\n',' '))
print('platform=',platform.platform())
for m in ['numpy','pandas','scipy','sklearn','torch','tabpfn']:
    try:
        x=__import__(m); print(f'{m}=',getattr(x,'__version__','UNKNOWN'))
    except Exception as e: print(f'{m}=IMPORT_ERROR:{e}')
PY

cat > "$OUT/README_EVIDENCE_BOUNDARY.txt" <<'EOF'
BioB3P-Trust XAI/Faithfulness v1.1 evidence pack

This archive contains the final XAI code, XAI protocol/conclusion locks, XAI inputs,
XAI results, Q1 tables/figures, XAI audits, and small parent-provenance JSONs.
It intentionally does NOT package raw/protected peptide data, the protected Fusion2121
matrix, development feature matrices, or TabPFN checkpoint weights.

Interpretation boundary:
- official T4+D1 predictor remains unchanged;
- protected XAI is confirmatory only after the development XAI conclusions freeze;
- attribution/faithfulness findings characterize model behavior and are not causal
  biological mechanism claims.
EOF

(
  cd "$OUT"
  find . -type f ! -name 'SHA256SUMS.txt' ! -name 'SHA256SUMS.sha256' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
  sha256sum SHA256SUMS.txt > SHA256SUMS.sha256
)
(cd "$(dirname "$OUT")" && zip -qr "$ZIP" "$(basename "$OUT")")
echo "===================================================================================================="
echo "ATTEMPT5 XAI v1.1 EVIDENCE PACK: PASS"
echo "Archive: $ZIP"
sha256sum "$ZIP"
echo "Raw/protected feature matrices packaged: FALSE"
echo "Official predictor changed: FALSE"
