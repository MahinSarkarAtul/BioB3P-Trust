#!/usr/bin/env bash
set -euo pipefail

ROOT="${HOME}/BioB3P_Trust"
cd "$ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
ZIP="${HOME}/BioB3P_Stage4B3AB_Evidence_${STAMP}.zip"

FILES=(
  "locks/stage4b3a_survivors_v1/STAGE4B3A_SURVIVOR_EXPERIMENT_LOCK_v1.0.json"
  "locks/stage4b3a_survivors_v1/SHA256SUMS.txt"
  "audits/stage4b3a_tabpfn_provenance_v1/TABPFN_PROVENANCE_AUDIT.json"
  "audits/stage4b3a_tabpfn_provenance_v1/SHA256SUMS.txt"
  "audits/stage4b3b_esm650_v1/STAGE4B3B_PREFLIGHT.json"
  "audits/stage4b3b_esm650_v1/MODEL_PROVENANCE.json"
  "audits/stage4b3b_esm650_v1/STAGE4B3B_INTEGRITY_REPORT.json"
  "audits/stage4b3b_esm650_v1/SHA256SUMS.txt"
  "audits/stage4b3b_esm650_v1_smoke/STAGE4B3B_SMOKE_REPORT.json"
  "audits/stage4b3b_fusion2121_v1/STAGE4B3B_FUSION2121_INTEGRITY_REPORT.json"
  "audits/stage4b3b_fusion2121_v1/SHA256SUMS.txt"
  "cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json"
  "code/23_stage4b3a_lock_survivors_v1.py"
  "code/24_stage4b3a_tabpfn_provenance_audit_v1.py"
  "code/25_stage4b3b_esm650_maskedsum_cache_v1.py"
  "code/26_stage4b3b_build_raw_fusion_v1.py"
)

missing=0
echo "Checking Stage 4B3A/B evidence files..."
for f in "${FILES[@]}"; do
  if [[ -f "$f" ]]; then
    echo "PASS     $f"
  else
    echo "MISSING  $f"
    missing=1
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "STOP: evidence pack is incomplete."
  exit 1
fi

rm -f "$ZIP"
zip -9 "$ZIP" "${FILES[@]}"

echo
echo "ZIP contents:"
unzip -l "$ZIP"
echo
echo "ZIP SHA256:"
sha256sum "$ZIP"
echo
echo "DONE: $ZIP"
echo "Large ESM650/Fusion .npy caches are intentionally NOT included."
