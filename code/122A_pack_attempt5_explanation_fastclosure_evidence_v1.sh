#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_explanation_stability_v1"
LOCK="$ROOT/locks/$STAGE/ATTEMPT5_EXPLANATION_STABILITY_LOCK_v1.0.json"
PRE="$ROOT/audits/$STAGE/ATTEMPT5_EXPLANATION_STABILITY_PREFLIGHT_AUDIT.json"
MI="$ROOT/audits/$STAGE/ATTEMPT5_MI700_STABILITY_AUDIT.json"
AMD="$ROOT/audits/$STAGE/ATTEMPT5_EXPLANATION_RUNTIME_SCOPE_AMENDMENT_v1.0.json"
FAST="$ROOT/audits/$STAGE/ATTEMPT5_EXPLANATION_MI_ONLY_FASTCLOSURE_AUDIT_v1.0.json"
python - "$LOCK" "$PRE" "$MI" "$AMD" "$FAST" <<'PY'
import json,sys
lock,pre,mi,amd,fast=[json.load(open(p)) for p in sys.argv[1:]]
h=lock["lock_payload_sha256"]
for o in (pre,mi,amd,fast):
    assert o["status"]=="PASS" and o["lock_payload_sha256"]==h
    assert o["protected_benchmark_accessed"] is False
assert amd["decision"]=="GROUP_PERMUTATION_WITHDRAWN_PRE_AGGREGATION_FOR_COMPUTE_EFFICIENCY"
assert fast["scientific_decision"]=="MI700_STABILITY_CHARACTERIZED_GROUP_PERMUTATION_WITHDRAWN_NO_MODEL_CHANGE"
assert fast["partial_group_permutation_results_reported"] is False
assert fast["official_development_anchor_changed"] is False
print("Fast-closure scientific gate: PASS")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="BioB3P_Attempt5_Explanation_MI_Stability_FastClosure_Evidence_v1_${STAMP}"
WORK="$ROOT/.evidence_build_${NAME}"
ZIP="$HOME/${NAME}.zip"
rm -rf "$WORK"
mkdir -p "$WORK"/{code,locks,audits,results,reports,partial_runtime_provenance,parent_metadata}

for f in \
 attempt5_explanation_stability_common_v1.py \
 117_attempt5_lock_explanation_stability_v1.py \
 118_attempt5_explanation_stability_preflight_v1.py \
 119_attempt5_mi700_stability_v1.py \
 120_attempt5_group_permutation_reliance_v1.py \
 120A_attempt5_close_permutation_runtime_amendment_v1.py \
 121A_attempt5_mi700_stability_q1_fastclosure_v1.py \
 122A_pack_attempt5_explanation_fastclosure_evidence_v1.sh; do
  cp -a "$ROOT/code/$f" "$WORK/code/"
done

cp -a "$ROOT/locks/$STAGE/" "$WORK/locks/"
cp -a "$PRE" "$MI" "$AMD" "$FAST" "$WORK/audits/"
cp -a "$ROOT/results/$STAGE/mi700_stability" "$WORK/results/"
cp -a "$ROOT/reports/$STAGE/mi_only_fastclosure" "$WORK/reports/"

# Preserve the single completed fold ONLY as runtime/provenance evidence.
D="$ROOT/results/$STAGE/group_permutation/seed_0101/fold_01"
if [[ -f "$D/FOLD_RELIANCE_FINAL.json" && -f "$D/FOLD_RELIANCE_FINAL.npz" ]]; then
  cp -a "$D/FOLD_RELIANCE_FINAL.json" "$D/FOLD_RELIANCE_FINAL.npz" "$WORK/partial_runtime_provenance/"
fi

cp -a "$ROOT/locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json" "$WORK/parent_metadata/"
cp -a "$ROOT/audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json" "$WORK/parent_metadata/"
cp -a "$ROOT/locks/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_CHALLENGE_CORPUS_LOCK_v1.0.json" "$WORK/parent_metadata/"
cp -a "$ROOT/audits/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_CPP_CHALLENGE_ANALYSIS_AUDIT.json" "$WORK/parent_metadata/"

cat > "$WORK/README.txt" <<'EOF'
BioB3P-Trust explanation-stage fast closure.

Retained scientific result:
- frozen 25 x MI700 feature-selection stability (5 seeds x 5 outer folds).

Withdrawn secondary experiment:
- full held-out representation-group permutation reliance.
- Reason: one locked runtime canary (seed101/fold1) required 42:25.94 wall time, implying ~17.7 h for 25 folds.
- Withdrawal occurred before any complete 25-fold aggregation or scientific interpretation.
- The single completed fold is preserved only as runtime/provenance evidence and MUST NOT be reported as a group-reliance result.

No model, threshold, feature selector, candidate, or official development anchor changed.
Challenge predictions were not used. Protected 85+85 benchmark was not accessed or packaged.
EOF

(cd "$WORK"; find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
rm -f "$ZIP"
(cd "$(dirname "$WORK")"; zip -qr "$ZIP" "$(basename "$WORK")")
SHA="$(sha256sum "$ZIP" | awk '{print $1}')"
SIZE="$(du -h "$ZIP" | awk '{print $1}')"
FILES="$(find "$WORK" -type f | wc -l | tr -d ' ')"
echo
echo "ATTEMPT5 EXPLANATION MI-STABILITY FAST-CLOSURE EVIDENCE ZIP: READY"
echo "ZIP    : $ZIP"
echo "SHA256 : $SHA"
echo "Size   : $SIZE"
echo "Files  : $FILES"
echo "Group permutation: WITHDRAWN / PARTIAL FOLD NOT SCIENTIFICALLY REPORTED"
echo "Protected benchmark: NOT PACKAGED / NOT ACCESSED"
rm -rf "$WORK"
