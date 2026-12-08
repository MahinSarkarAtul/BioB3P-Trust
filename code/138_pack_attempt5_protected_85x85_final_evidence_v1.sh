#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_Protected_85x85_Final_Evidence_v1_${STAMP}.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

LOCK="$ROOT/locks/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json"
MET="$ROOT/results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_METRICS.json"
PA="$ROOT/results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_PREDICTION_AUDIT.json"

python - "$LOCK" "$MET" "$PA" <<'PY'
import json,sys
lock=json.load(open(sys.argv[1]))
met=json.load(open(sys.argv[2]))
pa=json.load(open(sys.argv[3]))
assert lock["status"]=="FINAL_PREPROTECTED_FREEZE_LOCKED"
assert met["status"]=="PASS"
assert met["scientific_decision"]=="PROTECTED_85X85_ONE_TIME_EVALUATION_COMPLETE"
assert met["decision_rules"]["no_protected_tuning"] is True
assert met["decision_rules"]["no_post_result_model_change"] is True
assert pa["protected_prediction_event"]=="ONE_TIME_FROZEN_EVENT"
assert pa["protected_tuning_performed"] is False
assert pa["post_result_model_change_allowed"] is False
print("Protected final evidence gate: PASS")
PY

mkdir -p "$TMP/evidence"
for rel in \
  "code/attempt5_final_protected_common_v1.py" \
  "code/134_attempt5_protected_85x85_integrity_open_v1.py" \
  "code/135_attempt5_build_protected_85x85_fusion2121_v1.py" \
  "code/136_attempt5_predict_protected_85x85_once_v1.py" \
  "code/137_attempt5_analyze_protected_85x85_v1.py" \
  "code/138_pack_attempt5_protected_85x85_final_evidence_v1.sh" \
  "locks/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json" \
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_MANIFEST.csv" \
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_INTEGRITY_AUDIT.json" \
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_FEATURE_AUDIT.json" \
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_FROZEN_PREDICTIONS.csv" \
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_PREDICTION_AUDIT.json" \
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_METRICS.json" \
  "results/attempt5_protected_85x85_once_v1/PROTECTED_85X85_BOOTSTRAP.csv"
do
  [[ -f "$ROOT/$rel" ]] || continue
  mkdir -p "$TMP/evidence/$(dirname "$rel")"
  cp -a "$ROOT/$rel" "$TMP/evidence/$rel"
done

(
 cd "$TMP/evidence"
 find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
 zip -qr "$OUT" .
)

echo
echo "ATTEMPT5 PROTECTED 85x85 FINAL EVIDENCE ZIP: READY"
echo "ZIP    : $OUT"
echo "SHA256 : $(sha256sum "$OUT" | awk '{print $1}')"
echo "Size   : $(du -h "$OUT" | awk '{print $1}')"
echo "Protected evaluation: COMPLETE / NO TUNING"
