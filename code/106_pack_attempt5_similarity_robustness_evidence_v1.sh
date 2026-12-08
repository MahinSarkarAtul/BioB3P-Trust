#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_similarity_stratified_robustness_v1"
LOCK="$ROOT/locks/$STAGE/ATTEMPT5_SIMILARITY_ROBUSTNESS_LOCK_v1.0.json"
AUD="$ROOT/audits/$STAGE/ATTEMPT5_SIMILARITY_ROBUSTNESS_AUDIT.json"
Q1="$ROOT/reports/$STAGE/SIMILARITY_Q1_CLOSURE.json"

python - "$LOCK" "$AUD" "$Q1" <<'PY'
import json,sys
lock,aud,q1=[json.load(open(x)) for x in sys.argv[1:]]
assert lock["status"]=="LOCKED_BEFORE_SIMILARITY_ANALYSIS"
assert aud["status"]=="PASS"
assert q1["protected_benchmark_accessed"] is False
assert aud["protected_benchmark_accessed"] is False
assert aud["new_model_training_performed"] is False
print("Scientific closure gate: PASS")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="BioB3P_Attempt5_Similarity_Robustness_Evidence_v1_${STAMP}"
WORK="$ROOT/.evidence_build_${NAME}"
ZIP="$HOME/${NAME}.zip"
rm -rf "$WORK"
mkdir -p "$WORK"/{code,lock,audits,results,reports,cache_metadata,parent_evidence,environment}

for f in \
  attempt5_similarity_common_v1.py \
  101_attempt5_lock_similarity_robustness_v1.py \
  102_attempt5_similarity_robustness_preflight_v1.py \
  103_attempt5_build_similarity_cache_v1.py \
  104_attempt5_similarity_stratified_robustness_v1.py \
  105_attempt5_similarity_robustness_q1_v1.py \
  106_pack_attempt5_similarity_robustness_evidence_v1.sh; do
  cp -a "$ROOT/code/$f" "$WORK/code/"
done

cp -a "$LOCK" "$WORK/lock/"
cp -a "$AUD" "$WORK/audits/"
cp -a "$ROOT/results/$STAGE/"* "$WORK/results/"
cp -a "$ROOT/reports/$STAGE/"* "$WORK/reports/"
cp -a "$ROOT/cache/$STAGE/ATTEMPT5_SIMILARITY_CACHE_AUDIT.json" "$WORK/cache_metadata/"
cp -a "$ROOT/cache/$STAGE/DEVELOPMENT_SEQUENCE_FINGERPRINTS.csv" "$WORK/cache_metadata/"
cp -a "$ROOT/cache/$STAGE/KMER23_TOP128_NEIGHBORS.npz" "$WORK/cache_metadata/"

for f in \
  "$ROOT/locks/attempt5_final_anchor_uncertainty_v1/ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_LOCK_v1.0.json" \
  "$ROOT/audits/attempt5_final_anchor_uncertainty_v1/ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_AUDIT.json" \
  "$ROOT/reports/attempt5_final_anchor_uncertainty_v1/UNCERTAINTY_Q1_CLOSURE.json" \
  "$ROOT/results/attempt5_final_anchor_uncertainty_v1/UNCERTAINTY_OOF_PREDICTIONS.csv" \
  "$ROOT/audits/attempt5_final_anchor_reliability_amendment_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_TECHNICAL_AMENDMENT_v1.0.1.json" \
  "$ROOT/audits/attempt5_final_anchor_reliability_amendment_v1/TABLE_D1_FULL_PRECISION_THRESHOLD_RECONSTRUCTION.csv"; do
  cp -a "$f" "$WORK/parent_evidence/"
done

{
  python --version
  python - <<'PY'
import numpy,pandas,scipy,sklearn,matplotlib
for m in [numpy,pandas,scipy,sklearn,matplotlib]:
    print(m.__name__,m.__version__)
PY
} > "$WORK/environment/ENVIRONMENT.txt"

cat > "$WORK/README.txt" <<EOF
BioB3P similarity-stratified robustness evidence.
Frozen anchor: T4 + D1.
Similarity: equal-weight contiguous 2-mer + 3-mer cosine nearest outer-training support.
No raw sequences are packaged; only SHA256 fingerprints and local support cache.
Protected benchmark is intentionally not packaged.
EOF

(
  cd "$WORK"
  find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)

rm -f "$ZIP"
(
  cd "$(dirname "$WORK")"
  zip -qr "$ZIP" "$(basename "$WORK")"
)
SHA="$(sha256sum "$ZIP" | awk '{print $1}')"
SIZE="$(du -h "$ZIP" | awk '{print $1}')"
FILES="$(find "$WORK" -type f | wc -l | tr -d ' ')"
echo
echo "ATTEMPT5 SIMILARITY-STRATIFIED ROBUSTNESS EVIDENCE ZIP: READY"
echo "ZIP    : $ZIP"
echo "SHA256 : $SHA"
echo "Size   : $SIZE"
echo "Files  : $FILES"
echo "Protected benchmark: NOT PACKAGED"
rm -rf "$WORK"
