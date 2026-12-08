#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_Predictive_Tuning_Closure_Evidence_v1_${STAMP}.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$ROOT"

required=(
  "code/139_attempt5_posthoc_protected_threshold_oracle_diagnostic_v1.py"
  "code/140_attempt5_close_predictive_tuning_v1.py"
  "locks/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json"
  "locks/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json"
  "audits/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_AUDIT_v1.0.json"
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_METRICS.json"
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_PREDICTION_AUDIT.json"
  "reports/attempt5_posthoc_protected_threshold_oracle_v1/POSTHOC_THRESHOLD_ORACLE_SUMMARY.json"
  "reports/attempt5_posthoc_protected_threshold_oracle_v1/POSTHOC_THRESHOLD_ORACLE_CURVE.csv"
)

for f in "${required[@]}"; do
  [[ -f "$f" ]] || { echo "MISSING: $f" >&2; exit 1; }
done

python - <<'PY'
import json
from pathlib import Path

root = Path.home() / "BioB3P_Trust"
p = root / "locks/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json"
d = json.loads(p.read_text())
assert d["status"] == "PREDICTIVE_TUNING_CLOSED_PERMANENTLY_FOR_CURRENT_PAPER"
assert d["single_posthoc_threshold_diagnostic"]["may_replace_official_result"] is False
assert d["single_posthoc_threshold_diagnostic"]["may_update_deployment_threshold"] is False
assert d["xai_boundary"]["xai_is_next_scientific_stage"] is True
print("Predictive-tuning closure evidence gate: PASS")
PY

mkdir -p "$TMP/package"
for f in "${required[@]}"; do
  mkdir -p "$TMP/package/$(dirname "$f")"
  cp -a "$f" "$TMP/package/$f"
done

(
  cd "$TMP/package"
  find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
  zip -q -r "$OUT" .
)

SHA="$(sha256sum "$OUT" | awk '{print $1}')"
SIZE="$(du -h "$OUT" | awk '{print $1}')"

echo
echo "ATTEMPT5 PREDICTIVE TUNING CLOSURE EVIDENCE ZIP: READY"
echo
echo "ZIP    : $OUT"
echo "SHA256 : $SHA"
echo "Size   : $SIZE"
echo
echo "Predictive tuning : CLOSED"
echo "Next stage        : XAI / FAITHFULNESS"
