#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
OUT="${2:-$ROOT/evidence/attempt5_xai_primary_v1_1_10}"
mkdir -p "$OUT"
cp -a "$ROOT/results/attempt5_xai_faithfulness_v1_1/primary_crossfitted_v1_1_10" "$OUT/" 
cp -a "$ROOT/reports/attempt5_xai_faithfulness_v1_1/primary_q1_v1_1_10" "$OUT/" 
cp -a "$ROOT/locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_RUNTIME_SCOPE_AMENDMENT_v1.1.10.json" "$OUT/"
cp -a "$ROOT/locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.10.json" "$OUT/"
(
  cd "$OUT"
  find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
  sha256sum -c SHA256SUMS.txt
)
echo "BioB3P-Trust XAI v1.1.10 primary evidence pack: PASS"
echo "$OUT"
