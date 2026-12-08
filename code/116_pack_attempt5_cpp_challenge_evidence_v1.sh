#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_deployment_cpp_challenge_v1"
DL="$ROOT/locks/$STAGE/ATTEMPT5_DEPLOYMENT_POLICY_LOCK_v1.0.json"
CL="$ROOT/locks/$STAGE/ATTEMPT5_CHALLENGE_CORPUS_LOCK_v1.0.json"
AA="$ROOT/audits/$STAGE/ATTEMPT5_CPP_CHALLENGE_ANALYSIS_AUDIT.json"
python - "$DL" "$CL" "$AA" <<'PY'
import json,sys
dl,cl,aa=[json.load(open(p)) for p in sys.argv[1:]]
assert dl["protected_benchmark_accessed"] is False
assert cl["protected_benchmark_accessed"] is False
assert aa["status"]=="PASS" and aa["challenge_tuning_performed"] is False
assert aa["scientific_decision"]=="CHALLENGE_STRESS_TEST_COMPLETE_NO_TUNING"
print("Scientific closure gate: PASS")
PY
STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="BioB3P_Attempt5_Deployment_CPP_Challenge_Evidence_v1_${STAMP}"
WORK="$ROOT/.evidence_build_${NAME}"
ZIP="$HOME/${NAME}.zip"
rm -rf "$WORK";mkdir -p "$WORK"/{code,locks,audits,results,reports,cache_metadata,parent_metadata,environment}
for f in \
 attempt5_deployment_challenge_common_v1.py \
 107_attempt5_lock_deployment_policy_v1.py \
 108_attempt5_deployment_preflight_v1.py \
 109_attempt5_build_deployment_preprocessors_v1.py \
 110_attempt5_audit_cpp_challenge_corpus_v1.py \
 111_attempt5_lock_cpp_challenge_corpus_v1.py \
 112_attempt5_build_cpp_challenge_fusion2121_v1.py \
 113_attempt5_cpp_challenge_preflight_v1.py \
 114_attempt5_predict_cpp_challenge_once_v1.py \
 115_attempt5_cpp_challenge_analysis_q1_v1.py \
 116_pack_attempt5_cpp_challenge_evidence_v1.sh; do cp -a "$ROOT/code/$f" "$WORK/code/";done
cp -a "$ROOT/locks/$STAGE/"* "$WORK/locks/"
cp -a "$ROOT/audits/$STAGE/" "$WORK/audits/"
cp -a "$ROOT/results/$STAGE/" "$WORK/results/"
cp -a "$ROOT/reports/$STAGE/" "$WORK/reports/"
cp -a "$ROOT/cache/$STAGE/challenge_fusion2121/CHALLENGE_FEATURE_AUDIT.json" "$WORK/cache_metadata/"
cp -a "$ROOT/audits/$STAGE/challenge_corpus/CHALLENGE_AUDITED_MANIFEST.csv" "$WORK/cache_metadata/"
cp -a "$ROOT/audits/$STAGE/challenge_corpus/CHALLENGE_ANALYSIS_MANIFEST.csv" "$WORK/cache_metadata/"
cp -a "$ROOT/audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json" "$WORK/parent_metadata/"
cp -a "$ROOT/audits/attempt5_biofusion700_v1_2/ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json" "$WORK/parent_metadata/"
{
 python --version
 python - <<'PY'
import importlib.metadata as m
for p in ["numpy","pandas","scipy","scikit-learn","tabpfn","torch","transformers","iFeatureOmegaCLI"]:
 try:print(p,m.version(p))
 except:print(p,"MISSING")
PY
} > "$WORK/environment/ENVIRONMENT.txt"
cat > "$WORK/README.txt" <<EOF
BioB3P hard-negative/CPP challenge evidence.
Official development anchor remains historical T4+D1.
Deployment implementation is a separately locked current-environment matched T4/M0 five-seed full-development refit ensemble.
CPP_CHALLENGE_ONLY is descriptive and is not treated as confirmed BBB-negative.
Protected 85+85 benchmark is intentionally not packaged.
EOF
(cd "$WORK";find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
rm -f "$ZIP";(cd "$(dirname "$WORK")";zip -qr "$ZIP" "$(basename "$WORK")")
SHA="$(sha256sum "$ZIP"|awk '{print $1}')";SIZE="$(du -h "$ZIP"|awk '{print $1}')";FILES="$(find "$WORK" -type f|wc -l|tr -d ' ')"
echo;echo "ATTEMPT5 DEPLOYMENT/CPP CHALLENGE EVIDENCE ZIP: READY";echo "ZIP    : $ZIP";echo "SHA256 : $SHA";echo "Size   : $SIZE";echo "Files  : $FILES";echo "Protected benchmark: NOT PACKAGED"
rm -rf "$WORK"
