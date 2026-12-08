#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_external_experimental_panel_v1"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_External_Experimental_Panel_Evidence_v1_${STAMP}.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

python "$ROOT/code/127_attempt5_external_prediction_preflight_v1.py" >/dev/null

LOCK="$ROOT/locks/$STAGE/ATTEMPT5_EXTERNAL_PANEL_LOCK_v1.0.json"
ANALYSIS_AUD="$ROOT/audits/$STAGE/ATTEMPT5_EXTERNAL_ANALYSIS_AUDIT.json"
PRED_AUD="$ROOT/results/$STAGE/external_predictions/EXTERNAL_PREDICTION_AUDIT.json"

python - "$LOCK" "$ANALYSIS_AUD" "$PRED_AUD" <<'PY'
import json,sys
for p in sys.argv[1:]:
    with open(p) as f: o=json.load(f)
    if o.get("protected_benchmark_accessed") is not False:
        raise SystemExit(f"Protected benchmark safety gate failed: {p}")
if json.load(open(sys.argv[2])).get("scientific_decision") != "EXTERNAL_EXPERIMENTAL_PANEL_COMPLETE_NO_TUNING":
    raise SystemExit("External scientific decision missing")
print("External evidence scientific gate: PASS")
PY

mkdir -p "$TMP/evidence"

copy_rel () {
  local rel="$1"
  if [[ -f "$ROOT/$rel" ]]; then
    mkdir -p "$TMP/evidence/$(dirname "$rel")"
    cp -a "$ROOT/$rel" "$TMP/evidence/$rel"
  fi
}

for rel in \
  "code/attempt5_external_validation_common_v1.py" \
  "code/123_attempt5_seed_external_candidate_pool_v1.py" \
  "code/124_attempt5_audit_external_candidate_panel_v1.py" \
  "code/125_attempt5_lock_external_panel_v1.py" \
  "code/126_attempt5_build_external_fusion2121_v1.py" \
  "code/127_attempt5_external_prediction_preflight_v1.py" \
  "code/128_attempt5_predict_external_panel_once_v1.py" \
  "code/129_attempt5_external_panel_analysis_q1_v1.py" \
  "code/130_pack_attempt5_external_experimental_panel_evidence_v1.sh" \
  "inputs/$STAGE/external_panel_seed_candidates_v1.csv" \
  "inputs/$STAGE/external_panel_raw.csv" \
  "audits/$STAGE/EXTERNAL_CANDIDATE_AUDITED_MANIFEST.csv" \
  "audits/$STAGE/EXTERNAL_ANALYSIS_MANIFEST.csv" \
  "audits/$STAGE/ATTEMPT5_EXTERNAL_CANDIDATE_AUDIT.json" \
  "audits/$STAGE/ATTEMPT5_EXTERNAL_ANALYSIS_AUDIT.json" \
  "locks/$STAGE/ATTEMPT5_EXTERNAL_PANEL_LOCK_v1.0.json" \
  "cache/$STAGE/external_fusion2121/EXTERNAL_FEATURE_AUDIT.json" \
  "results/$STAGE/external_predictions/EXTERNAL_FROZEN_PREDICTIONS.csv" \
  "results/$STAGE/external_predictions/EXTERNAL_PREDICTION_AUDIT.json" \
  "reports/$STAGE/TABLE_EXTERNAL_PANEL_SUMMARY.csv" \
  "reports/$STAGE/TABLE_EXTERNAL_PANEL_PER_RECORD.csv" \
  "locks/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_DEPLOYMENT_POLICY_LOCK_v1.0.json" \
  "locks/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_CHALLENGE_CORPUS_LOCK_v1.0.json"
do
  copy_rel "$rel"
done

find "$ROOT/results/$STAGE/external_predictions" -maxdepth 1 -type f -name 'SEED_*_PREDICTIONS.npz' -print0 2>/dev/null |
while IFS= read -r -d '' f; do
  rel="${f#$ROOT/}"
  copy_rel "$rel"
done

(
  cd "$TMP/evidence"
  find . -type f ! -name 'SHA256SUMS.txt' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)

(
  cd "$TMP/evidence"
  zip -qr "$OUT" .
)

echo
echo "ATTEMPT5 EXTERNAL EXPERIMENTAL PANEL EVIDENCE ZIP: READY"
echo "ZIP    : $OUT"
echo "SHA256 : $(sha256sum "$OUT" | awk '{print $1}')"
echo "Size   : $(du -h "$OUT" | awk '{print $1}')"
echo "Protected benchmark: NOT PACKAGED / NOT ACCESSED"
