#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_Final_PreProtected_Freeze_Evidence_v1_${STAMP}.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

LOCK="$ROOT/locks/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json"
PREF="$ROOT/audits/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_PREFLIGHT_v1.0.json"

python - "$LOCK" "$PREF" <<'PY'
import hashlib,json,sys
def canonical(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False,default=str).encode()).hexdigest()
lock=json.load(open(sys.argv[1]))
pref=json.load(open(sys.argv[2]))
want=lock["lock_payload_sha256"]
cp=dict(lock); cp.pop("lock_payload_sha256")
assert canonical(cp)==want
assert lock["status"]=="FINAL_PREPROTECTED_FREEZE_LOCKED"
assert lock["protected_benchmark_accessed_during_lock_creation"] is False
assert lock["model_change_after_lock_allowed"] is False
assert pref["status"]=="PASS"
assert pref["protected_prediction_exists"] is False
assert pref["protected_benchmark_accessed_by_this_preflight"] is False
print("Final pre-protected freeze gate: PASS")
PY

# Absolutely do not package protected benchmark FASTAs.
mkdir -p "$TMP/evidence"
for rel in \
  "code/attempt5_final_protected_common_v1.py" \
  "code/131_attempt5_final_preprotected_freeze_preflight_v1.py" \
  "code/132_attempt5_create_final_preprotected_freeze_lock_v1.py" \
  "code/133_pack_attempt5_final_preprotected_freeze_evidence_v1.sh" \
  "code/134_attempt5_protected_85x85_integrity_open_v1.py" \
  "code/135_attempt5_build_protected_85x85_fusion2121_v1.py" \
  "code/136_attempt5_predict_protected_85x85_once_v1.py" \
  "code/137_attempt5_analyze_protected_85x85_v1.py" \
  "code/138_pack_attempt5_protected_85x85_final_evidence_v1.sh" \
  "audits/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_PREFLIGHT_v1.0.json" \
  "locks/attempt5_final_preprotected_freeze_v1/ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json" \
  "audits/attempt5_external_experimental_panel_v1/ATTEMPT5_EXTERNAL_NO_STRICT_PANEL_CLOSURE_v1.0.json"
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
echo "ATTEMPT5 FINAL PRE-PROTECTED FREEZE EVIDENCE ZIP: READY"
echo "ZIP    : $OUT"
echo "SHA256 : $(sha256sum "$OUT" | awk '{print $1}')"
echo "Size   : $(du -h "$OUT" | awk '{print $1}')"
echo "Protected benchmark: NOT PACKAGED / NOT ACCESSED"
