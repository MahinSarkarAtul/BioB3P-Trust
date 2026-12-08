#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
cd "$ROOT"
STAGE="attempt5_raic_balanced_retrieval_v1"
FINAL="reports/$STAGE/ATTEMPT5_RAIC_FINAL_Q1_v1.0.json"
[[ -f "$FINAL" ]] || { echo "Missing final RAIC closure: $FINAL" >&2; exit 2; }
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/evidence/BioB3P_Attempt5_RAIC_Development_Evidence_v1_${STAMP}.zip"
mkdir -p "$ROOT/evidence"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
MAN="$TMP/SHA256SUMS.txt"
FILES=(
  "locks/$STAGE/ATTEMPT5_RAIC_PROTOCOL_LOCK_v1.0.json"
  "locks/$STAGE/ATTEMPT5_RAIC_TECHNICAL_AMENDMENT_v1.0.1.json"
  "audits/$STAGE/ATTEMPT5_RAIC_GEOMETRY_PREFLIGHT_v1.0.json"
  "audits/$STAGE/ATTEMPT5_RAIC_RUNTIME_CANARY_v1.0.json"
  "audits/$STAGE/ATTEMPT5_RAIC_FULL_EXECUTION_v1.0.json"
  "results/$STAGE/RAIC_ALL25_OOF_PREDICTIONS.csv"
  "reports/$STAGE/ATTEMPT5_RAIC_SEED101_GATE_v1.0.json"
  "reports/$STAGE/ATTEMPT5_RAIC_ALL25_FOLD_METRICS.csv"
  "reports/$STAGE/TABLE_RAIC_SEED_LEVEL.csv"
  "reports/$STAGE/TABLE_RAIC_SUPPORT_STRATA.csv"
  "reports/$STAGE/TABLE_RAIC_BOOTSTRAP_R2_VS_T4.csv"
  "$FINAL"
  "code/149_attempt5_raic_common_v1.py"
  "code/attempt5_raic_common_v1.py"
  "code/150_attempt5_lock_raic_protocol_v1.py"
  "code/151_attempt5_raic_geometry_preflight_v1.py"
  "code/152_attempt5_raic_runtime_canary_v1.py"
  "code/153_attempt5_raic_seed101_gate_v1.py"
  "code/154_attempt5_raic_full_crossfitted_v1.py"
  "code/155_attempt5_raic_final_analyze_q1_v1.py"
  "code/156_pack_attempt5_raic_evidence_v1.sh"
)
for f in "${FILES[@]}"; do [[ -f "$f" ]] || { echo "Missing evidence file: $f" >&2; exit 3; }; done
FAILED_CANARY="audits/$STAGE/ATTEMPT5_RAIC_RUNTIME_CANARY_v1.0_FAILED_PRE_HOTFIX.json"
if [[ -f "$FAILED_CANARY" ]]; then FILES+=("$FAILED_CANARY"); fi
sha256sum "${FILES[@]}" > "$MAN"
cp "$MAN" "$ROOT/reports/$STAGE/ATTEMPT5_RAIC_EVIDENCE_SHA256SUMS.txt"
zip -q -9 "$OUT" "${FILES[@]}" "reports/$STAGE/ATTEMPT5_RAIC_EVIDENCE_SHA256SUMS.txt"
sha256sum "$OUT" | tee "$OUT.sha256"
echo "RAIC evidence package: $OUT"
