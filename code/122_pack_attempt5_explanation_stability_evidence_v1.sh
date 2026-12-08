#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_explanation_stability_v1"
LOCK="$ROOT/locks/$STAGE/ATTEMPT5_EXPLANATION_STABILITY_LOCK_v1.0.json"
PRE="$ROOT/audits/$STAGE/ATTEMPT5_EXPLANATION_STABILITY_PREFLIGHT_AUDIT.json"
MI="$ROOT/audits/$STAGE/ATTEMPT5_MI700_STABILITY_AUDIT.json"
PERM="$ROOT/audits/$STAGE/ATTEMPT5_GROUP_PERMUTATION_AUDIT.json"
ANA="$ROOT/audits/$STAGE/ATTEMPT5_EXPLANATION_STABILITY_ANALYSIS_AUDIT.json"
python - "$LOCK" "$PRE" "$MI" "$PERM" "$ANA" <<'PY'
import json,sys
lock,pre,mi,perm,ana=[json.load(open(p)) for p in sys.argv[1:]]
h=lock["lock_payload_sha256"]
assert lock["protected_benchmark_accessed"] is False
for o in (pre,mi,perm,ana):
    assert o["status"]=="PASS" and o["lock_payload_sha256"]==h
    assert o["protected_benchmark_accessed"] is False
assert ana["scientific_decision"]=="EXPLANATION_STABILITY_CHARACTERIZED_NO_MODEL_CHANGE"
assert ana["official_development_anchor_changed"] is False
assert ana["challenge_predictions_used"] is False
print("Scientific closure gate: PASS")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="BioB3P_Attempt5_Explanation_Stability_Evidence_v1_${STAMP}"
WORK="$ROOT/.evidence_build_${NAME}"
ZIP="$HOME/${NAME}.zip"
rm -rf "$WORK"
mkdir -p "$WORK"/{code,locks,audits,results,reports,parent_metadata,development_metadata,environment}

for f in \
 attempt5_explanation_stability_common_v1.py \
 117_attempt5_lock_explanation_stability_v1.py \
 118_attempt5_explanation_stability_preflight_v1.py \
 119_attempt5_mi700_stability_v1.py \
 120_attempt5_group_permutation_reliance_v1.py \
 121_attempt5_explanation_stability_q1_v1.py \
 122_pack_attempt5_explanation_stability_evidence_v1.sh; do
  cp -a "$ROOT/code/$f" "$WORK/code/"
done

cp -a "$ROOT/locks/$STAGE/" "$WORK/locks/"
cp -a "$ROOT/audits/$STAGE/" "$WORK/audits/"
cp -a "$ROOT/results/$STAGE/" "$WORK/results/"
# Mutable resume checkpoints are not scientific final evidence; final fold NPZ/JSON files are retained.
find "$WORK/results" -type f -name "PERMUTATION_STATE.npz" -delete
cp -a "$ROOT/reports/$STAGE/" "$WORK/reports/"

# Parent scientific metadata only; protected benchmark is intentionally excluded.
cp -a "$ROOT/locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json" "$WORK/parent_metadata/"
cp -a "$ROOT/audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json" "$WORK/parent_metadata/"
cp -a "$ROOT/audits/attempt5_biofusion700_v1_2/ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json" "$WORK/parent_metadata/"
cp -a "$ROOT/locks/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_CHALLENGE_CORPUS_LOCK_v1.0.json" "$WORK/parent_metadata/"
cp -a "$ROOT/audits/attempt5_deployment_cpp_challenge_v1/ATTEMPT5_CPP_CHALLENGE_ANALYSIS_AUDIT.json" "$WORK/parent_metadata/"

mkdir -p "$WORK/parent_metadata/biofusion_m0_fold_finals"
for seed in 0101 0202 0303 0404 0505; do
  for fold in 01 02 03 04 05; do
    d="$ROOT/results/attempt5_biofusion700_v1_2/checkpoints/seed_${seed}/fold_${fold}"
    cp -a "$d/FOLD_FINAL.json" "$d/FOLD_FINAL.npz" "$WORK/parent_metadata/biofusion_m0_fold_finals/"
    # Avoid name collisions while preserving seed/fold identity.
    mv "$WORK/parent_metadata/biofusion_m0_fold_finals/FOLD_FINAL.json" "$WORK/parent_metadata/biofusion_m0_fold_finals/seed_${seed}_fold_${fold}_FOLD_FINAL.json"
    mv "$WORK/parent_metadata/biofusion_m0_fold_finals/FOLD_FINAL.npz" "$WORK/parent_metadata/biofusion_m0_fold_finals/seed_${seed}_fold_${fold}_FOLD_FINAL.npz"
  done
done

cp -a "$ROOT/cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv" "$WORK/development_metadata/"
cp -a "$ROOT/cache/stage4b1_richrep_v1_1/RICHREP_841_FEATURE_NAMES.json" "$WORK/development_metadata/"
cp -a "$ROOT/cache/stage4b3b_fusion2121_v1/FUSED_2121_FEATURE_NAMES.json" "$WORK/development_metadata/"

{
  python --version
  python - <<'PY'
import importlib.metadata as m
for p in ["numpy","pandas","scipy","scikit-learn","tabpfn","torch","transformers"]:
    try: print(p,m.version(p))
    except Exception: print(p,"MISSING")
PY
} > "$WORK/environment/ENVIRONMENT.txt"

cat > "$WORK/README.txt" <<'EOF'
BioB3P-Trust explanation/stability evidence.

Scientific scope:
- current-environment matched T4/M0 outer-fold implementation;
- frozen 25 x MI700 selection-set stability;
- held-out joint representation-group permutation reliance;
- 12 predeclared Fusion2121 groups;
- 3 frozen permutation repeats per group/fold;
- peptide-level paired class-stratified bootstrap;
- no model, threshold, feature, candidate, or official-anchor change.

Interpretation guardrail:
Permutation importance is predictive reliance under the frozen perturbation protocol, not causal biological importance. Correlated groups may share or redundantly encode signal.

Protected 85+85 benchmark is intentionally not packaged and was not accessed by this stage.
EOF

(cd "$WORK"; find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
rm -f "$ZIP"
(cd "$(dirname "$WORK")"; zip -qr "$ZIP" "$(basename "$WORK")")
SHA="$(sha256sum "$ZIP" | awk '{print $1}')"
SIZE="$(du -h "$ZIP" | awk '{print $1}')"
FILES="$(find "$WORK" -type f | wc -l | tr -d ' ')"
echo
echo "ATTEMPT5 EXPLANATION/STABILITY EVIDENCE ZIP: READY"
echo "ZIP    : $ZIP"
echo "SHA256 : $SHA"
echo "Size   : $SIZE"
echo "Files  : $FILES"
echo "Protected benchmark: NOT PACKAGED / NOT ACCESSED"
rm -rf "$WORK"
