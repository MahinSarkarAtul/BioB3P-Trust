#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_external_experimental_panel_v1"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_External_Candidate_NoStrictPanel_Closure_Evidence_v1_${STAMP}.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

CLOSURE="$ROOT/audits/$STAGE/ATTEMPT5_EXTERNAL_NO_STRICT_PANEL_CLOSURE_v1.0.json"

python - "$CLOSURE" <<'PY'
import json,sys
o=json.load(open(sys.argv[1]))
assert o["status"] == "CLOSED_WITHOUT_EXTERNAL_PREDICTION"
assert o["strict_primary_rows"] == 0
assert o["external_prediction_performed"] is False
assert o["deployment_anchor_changed"] is False
assert o["protected_benchmark_accessed"] is False
assert o["scientific_decision"] == "NO_STRICT_SEQUENCE_COMPATIBLE_INDEPENDENT_EXTERNAL_PANEL_AVAILABLE"
print("External no-strict-panel closure gate: PASS")
PY

for f in \
  "$ROOT/results/$STAGE/external_predictions/EXTERNAL_FROZEN_PREDICTIONS.csv" \
  "$ROOT/results/$STAGE/external_predictions/EXTERNAL_PREDICTION_AUDIT.json"
do
  if [[ -e "$f" ]]; then
    echo "FAIL-CLOSED: external prediction artifact exists: $f" >&2
    exit 2
  fi
done

mkdir -p "$TMP/evidence"

copy_rel () {
  local rel="$1"
  local src="$ROOT/$rel"
  [[ -f "$src" ]] || return 0
  mkdir -p "$TMP/evidence/$(dirname "$rel")"
  cp -a "$src" "$TMP/evidence/$rel"
}

for rel in \
  "code/attempt5_external_validation_common_v1.py" \
  "code/123_attempt5_seed_external_candidate_pool_v1.py" \
  "code/124_attempt5_audit_external_candidate_panel_v1.py" \
  "code/125A_attempt5_close_external_no_strict_panel_v1.py" \
  "code/126A_pack_attempt5_external_candidate_closure_v1.sh" \
  "inputs/$STAGE/external_panel_seed_candidates_v1.csv" \
  "inputs/$STAGE/external_panel_raw.csv" \
  "audits/$STAGE/EXTERNAL_CANDIDATE_AUDITED_MANIFEST.csv" \
  "audits/$STAGE/EXTERNAL_ANALYSIS_MANIFEST.csv" \
  "audits/$STAGE/ATTEMPT5_EXTERNAL_CANDIDATE_AUDIT.json" \
  "audits/$STAGE/ATTEMPT5_EXTERNAL_NO_STRICT_PANEL_CLOSURE_v1.0.json"
do
  copy_rel "$rel"
done

(
  cd "$TMP/evidence"
  find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
  zip -qr "$OUT" .
)

echo
echo "ATTEMPT5 EXTERNAL CANDIDATE CLOSURE EVIDENCE ZIP: READY"
echo "ZIP    : $OUT"
echo "SHA256 : $(sha256sum "$OUT" | awk '{print $1}')"
echo "Size   : $(du -h "$OUT" | awk '{print $1}')"
echo "External prediction: NOT PERFORMED"
echo "Protected benchmark: NOT PACKAGED / NOT ACCESSED"
