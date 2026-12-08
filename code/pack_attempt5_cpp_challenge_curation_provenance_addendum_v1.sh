#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_deployment_cpp_challenge_v1"
IN="$ROOT/inputs/$STAGE"
LOCK="$ROOT/locks/$STAGE/ATTEMPT5_CHALLENGE_CORPUS_LOCK_v1.0.json"
AUD="$ROOT/audits/$STAGE/ATTEMPT5_CPP_CHALLENGE_ANALYSIS_AUDIT.json"

python - "$LOCK" "$AUD" "$IN/challenge_raw.csv" <<'PY'
import hashlib,json,sys
lock,aud=[json.load(open(p)) for p in sys.argv[1:3]]
h=hashlib.sha256(open(sys.argv[3],"rb").read()).hexdigest()
assert lock["protected_benchmark_accessed"] is False
assert aud["status"]=="PASS"
assert aud["scientific_decision"]=="CHALLENGE_STRESS_TEST_COMPLETE_NO_TUNING"
assert aud["challenge_tuning_performed"] is False
assert aud["protected_benchmark_accessed"] is False
assert h==lock["raw_input_sha256"], (h,lock["raw_input_sha256"])
print("Curation-provenance documentation gate: PASS")
print("Frozen challenge_raw.csv SHA256: VERIFIED")
PY

REQ=(
  challenge_raw.csv
  cppsite2_natural_pep.fa
  build_challenge_raw_v1.py
  augment_challenge_raw_v2.py
  challenge_raw_pre_endpoint_expansion_v1.csv
)
for f in "${REQ[@]}"; do
  [[ -f "$IN/$f" ]] || { echo "Missing required curation artifact: $IN/$f"; exit 1; }
done

STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="BioB3P_Attempt5_CPP_Challenge_Curation_Provenance_Addendum_v1_${STAMP}"
WORK="$ROOT/.evidence_build_${NAME}"
ZIP="$HOME/${NAME}.zip"
rm -rf "$WORK"
mkdir -p "$WORK"/{curation,locks,audits}
for f in "${REQ[@]}"; do cp -a "$IN/$f" "$WORK/curation/"; done
[[ -f "$IN/challenge_raw.csv.prebuild_backup" ]] && cp -a "$IN/challenge_raw.csv.prebuild_backup" "$WORK/curation/"
cp -a "$LOCK" "$WORK/locks/"
cp -a "$AUD" "$WORK/audits/"
cat > "$WORK/README.txt" <<'EOF'
Documentation-only curation provenance addendum for the already-frozen BioB3P hard-negative/CPP challenge.
This addendum does not change the challenge corpus, exclusions, feature matrix, model, threshold, predictions, or scientific result.
Protected benchmark is not included.
EOF
(cd "$WORK"; find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
rm -f "$ZIP"
(cd "$(dirname "$WORK")"; zip -qr "$ZIP" "$(basename "$WORK")")
echo
echo "CPP CHALLENGE CURATION-PROVENANCE ADDENDUM: READY"
echo "ZIP    : $ZIP"
echo "SHA256 : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Science changed: NO"
echo "Predictions rerun: NO"
echo "Protected benchmark: NOT PACKAGED"
rm -rf "$WORK"
