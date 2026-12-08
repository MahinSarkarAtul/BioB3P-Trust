#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(realpath "$ROOT")"
cd "$ROOT"
FREEZE="locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.8.json"
[[ -f "$FREEZE" ]] || { echo "Missing primary freeze lock: $FREEZE" >&2; exit 2; }
OUTDIR="evidence/attempt5_xai_primary_v1_1_8"
mkdir -p "$OUTDIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$OUTDIR/BioB3P_Trust_XAI_PRIMARY_v1_1_8_${STAMP}.zip"
MAN="$OUTDIR/BioB3P_Trust_XAI_PRIMARY_v1_1_8_${STAMP}_SHA256.txt"
zip -q -r "$OUT" \
  code/attempt5_xai_common_v1_1_8.py \
  code/attempt5_xai_methods_v1_1_8.py \
  code/208_attempt5_xai_primary_crossfitted_v1_1_8.py \
  code/209_attempt5_xai_primary_analyze_q1_v1_1_8.py \
  code/210_attempt5_freeze_xai_primary_conclusions_v1_1_8.py \
  code/RUN_PRIMARY_XAI_v1_1_8.sh \
  code/STATUS_PRIMARY_XAI_v1_1_8.sh \
  documentation/attempt5_xai_v1_1_8 \
  results/attempt5_xai_faithfulness_v1_1/primary_crossfitted_v1_1_8 \
  reports/attempt5_xai_faithfulness_v1_1/primary_q1_v1_1_8 \
  audits/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FIXED_CONTEXT_BRIDGE_DIAGNOSTIC_v1.1.7.1.json \
  locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_LITERATURE_PROTOCOL_LOCK_v1.1.7.1.json \
  "$FREEZE"
sha256sum "$OUT" | tee "$MAN"
echo "Evidence package: $ROOT/$OUT"
