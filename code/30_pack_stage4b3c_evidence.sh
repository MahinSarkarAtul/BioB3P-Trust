#!/usr/bin/env bash
set -euo pipefail

ROOT="${HOME}/BioB3P_Trust"
STAMP="$(date +%Y%m%d_%H%M%S)"
ZIP="${HOME}/BioB3P_Stage4B3C_TabPFN26_Evidence_${STAMP}.zip"

cd "$ROOT"

required=(
  "locks/stage4b3c_tabpfn_v1/STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json"
  "audits/stage4b3c_tabpfn_v1/STAGE4B3C_TABPFN26_SYNTHETIC_SMOKE.json"
  "audits/stage4b3c_tabpfn_v1/SHA256SUMS_PREEXEC.txt"
  "results/stage4b3c_tabpfn26_v1/STAGE4B3C_OUTER_METRICS.csv"
  "results/stage4b3c_tabpfn26_v1/STAGE4B3C_OOF_PREDICTIONS.csv"
  "results/stage4b3c_tabpfn26_v1/STAGE4B3C_POOLED_OOF_METRICS_BY_SEED.csv"
  "results/stage4b3c_tabpfn26_v1/TABLE_STAGE4B3C_NESTED_SUMMARY.csv"
  "results/stage4b3c_tabpfn26_v1/TABLE_STAGE4B3C_OUTER_FEATURE_FREQUENCY.csv"
  "results/stage4b3c_tabpfn26_v1/STAGE4B3C_SUMMARY.json"
  "audits/stage4b3c_tabpfn26_v1/STAGE4B3C_INTEGRITY_REPORT.json"
  "audits/stage4b3c_tabpfn26_v1/SHA256SUMS.txt"
  "code/28_stage4b3c_tabpfn26_lock_smoke_v1.py"
  "code/29_stage4b3c_nested_tabpfn26_v1.py"
)

echo "Checking Stage 4B3C evidence files..."
for f in "${required[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "MISSING  $f"
    exit 1
  fi
  echo "PASS     $f"
done

zip -9 "$ZIP" "${required[@]}" >/dev/null

echo
echo "ZIP contents:"
unzip -l "$ZIP"

echo
echo "ZIP SHA256:"
sha256sum "$ZIP"

echo
echo "DONE: $ZIP"
echo "Large raw RichRep/ESM650/Fusion .npy caches and TabPFN checkpoint are intentionally NOT included."
