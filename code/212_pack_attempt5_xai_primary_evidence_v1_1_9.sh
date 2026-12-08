#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
cd "$ROOT"
OUT="$ROOT/evidence/attempt5_xai_primary_v1_1_9"
mkdir -p "$OUT"
STAMP="$(date +%Y%m%d_%H%M%S)"
LIST="$OUT/FILES_${STAMP}.txt"
ZIP="$OUT/BioB3P_Trust_XAI_v1_1_9_PRIMARY_EVIDENCE_${STAMP}.zip"
SHA="$ZIP.sha256"

{
  find code -maxdepth 1 -type f \( -name '*v1_1_9.py' -o -name '*v1_1_9.sh' \) -print
  find locks/attempt5_xai_faithfulness_v1_1 -maxdepth 1 -type f \( -name '*v1.1.7.1.json' -o -name '*v1.1.9.json' \) -print
  find audits/attempt5_xai_faithfulness_v1_1 -maxdepth 1 -type f -name '*v1.1.7.1.json' -print
  find results/attempt5_xai_faithfulness_v1_1/primary_crossfitted_v1_1_9 -type f -print
  find reports/attempt5_xai_faithfulness_v1_1/primary_q1_v1_1_9 -type f -print
  find documentation/attempt5_xai_v1_1_9 -type f -print
} | sort -u > "$LIST"

if [[ ! -s "$LIST" ]]; then
  echo "No v1.1.9 evidence files found" >&2
  exit 1
fi
zip -q "$ZIP" -@ < "$LIST"
sha256sum "$ZIP" | tee "$SHA"
echo "EVIDENCE PACK: PASS"
echo "$ZIP"
echo "$SHA"
