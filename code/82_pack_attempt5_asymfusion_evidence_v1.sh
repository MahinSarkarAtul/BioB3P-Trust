#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

LOCK="$ROOT/locks/attempt5_t4_anchored_asymmetric_fusion_v1/ATTEMPT5_T4_ANCHORED_ASYMMETRIC_FUSION_LOCK_v1.0.json"
RES="$ROOT/results/attempt5_t4_anchored_asymmetric_fusion_v1"
AUD="$ROOT/audits/attempt5_t4_anchored_asymmetric_fusion_v1"
REP="$ROOT/reports/attempt5_t4_anchored_asymmetric_fusion_v1"
AUDJSON="$AUD/ATTEMPT5_ASYMFUSION_AUDIT_SUMMARY.json"

for f in \
  "$LOCK" \
  "$AUDJSON" \
  "$AUD/ATTEMPT5_ASYMFUSION_PREFLIGHT_AUDIT.json" \
  "$RES/TABLE_ASYMFUSION_PAIRED_OUTER.csv" \
  "$RES/ASYMFUSION_OOF_PREDICTIONS.csv" \
  "$RES/TABLE_ASYMFUSION_F2_PARAMETERS.csv" \
  "$RES/TABLE_ASYMFUSION_BRANCH_SUMMARY.csv" \
  "$REP/Q1_ASSET_MANIFEST.csv"; do
  [[ -f "$f" ]] || { echo "ERROR missing $f" >&2; exit 2; }
done

python - "$AUDJSON" "$LOCK" <<'PY'
import json,sys
a=json.load(open(sys.argv[1])); l=json.load(open(sys.argv[2]))
assert a["status"]=="PASS"
assert a["lock_payload_sha256"]==l["lock_payload_sha256"]
assert a["outer_evaluations_per_branch"]==15
assert a["matched_oof_records_per_branch"]==21363
assert a["selected_promotable_branch"]=="F2_ASYM_NEGCONF"
assert a["F1_promotable"] is False
assert a["protected_benchmark_accessed"] is False
assert a["new_base_model_training_performed"] is False
assert a["decision"] in {"PROMOTE_F2_TO_5SEED_CONFIRMATION","DO_NOT_PROMOTE_ASYMMETRIC_FUSION"}
print("ASYMMETRIC FUSION PACK PREFLIGHT: PASS")
print("Decision:", a["decision"])
print("Protected benchmark: NOT ACCESSED")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_T4_Anchored_AsymmetricFusion_Evidence_v1_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{code,lock,audit,results,reports,folds,parents,inventory,environment}

for f in \
  attempt5_asymfusion_common_v1.py \
  78_attempt5_lock_asymfusion_v1.py \
  79_attempt5_asymfusion_preflight_v1.py \
  80_attempt5_asymfusion_matched_v1.py \
  81_attempt5_asymfusion_q1_v1.py \
  82_pack_attempt5_asymfusion_evidence_v1.sh; do
  cp -a "$ROOT/code/$f" "$OUT/code/"
done

cp -a "$LOCK" "$OUT/lock/"
cp -a "$AUD"/. "$OUT/audit/"
cp -a "$RES"/*.csv "$OUT/results/"
cp -a "$REP"/. "$OUT/reports/"

# Final fold artifacts only; no transient state.
find "$RES/folds" -type f \( -name 'FOLD_FINAL.json' -o -name 'FOLD_FINAL.npz' \) -print0 |
while IFS= read -r -d '' f; do
  rel="${f#$RES/}"
  q="$OUT/folds/$rel"
  mkdir -p "$(dirname "$q")"
  cp -a "$f" "$q"
done

# Small parent evidence necessary to interpret the chain.
for rel in \
  "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json" \
  "audits/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json" \
  "locks/attempt5_e2150_inner_oof_reconstruction_v1/ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_LOCK_v1.0.json" \
  "audits/attempt5_e2150_inner_oof_reconstruction_v1/ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_AUDIT.json" \
  "results/attempt5_e2150_inner_oof_reconstruction_v1/TABLE_E2150_INNER_RECONSTRUCTION_VERIFICATION.csv" \
  "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json" \
  "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv"; do
  [[ -f "$ROOT/$rel" ]] || { echo "ERROR missing $ROOT/$rel" >&2; exit 3; }
  q="$OUT/parents/$rel"
  mkdir -p "$(dirname "$q")"
  cp -a "$ROOT/$rel" "$q"
done

cat > "$OUT/README.txt" <<'EOF'
BioB3P-Trust Attempt-5 T4-anchored asymmetric sequence-fusion evidence.

F0 = frozen T4 + promoted D1 reference.
F1 = fixed equal-margin transformed-score sanity baseline. F1 is explicitly
     non-promotable by the scientific lock.
F2 = predeclared T4-anchored one-sided E2_150 negative-confirmation fusion.

F2 keeps the T4 standardized threshold-margin coefficient fixed at 1 and learns
only gamma in [0,1], using paired inner-OOF predictions and class-balanced
binary log loss. E2_150 can only reduce evidence when it lies below its own
frozen native threshold. F2 and F1 thresholds are selected from outer-training
inner OOF using the promoted target-prior MCC rule.

All reported performance is from 3 seeds x 5 untouched outer folds.
The fixed 85+85 benchmark is not accessed.

If the audit decision is PROMOTE_F2_TO_5SEED_CONFIRMATION, this is permission
only to construct a separately locked seeds-404/505 confirmation. It is not
permission to open the protected benchmark.
EOF

python - <<'PY' > "$OUT/environment/versions.txt"
import importlib.metadata as md, platform
print("python", platform.python_version())
for n in ["numpy","pandas","scipy","scikit-learn","matplotlib"]:
    try: print(n, md.version(n))
    except Exception as e: print(n, "UNAVAILABLE", repr(e))
PY

# Create size inventory BEFORE checksum manifest so the size inventory is also hash-covered.
find "$OUT" -type f -printf '%s\t%p\n' | sort -n > "$OUT/inventory/PACKAGE_FILE_SIZES.tsv"

if find "$OUT" -type f | grep -Eqi '(test_pos\.fasta|test_neg\.fasta|protected.*\.(fasta|csv|npy|npz)|85[_x-]?85.*\.(fasta|csv|npy|npz))'; then
  echo "ERROR: protected-like benchmark artifact detected" >&2
  exit 5
fi

(
  cd "$OUT"
  find . -type f ! -path './inventory/SHA256_PACKAGE_FILES.txt' -print0 \
    | sort -z | xargs -0 -r sha256sum
) > "$OUT/inventory/SHA256_PACKAGE_FILES.txt"

(cd "$(dirname "$OUT")"; zip -qr "$ZIP" "$(basename "$OUT")")
unzip -tq "$ZIP" >/dev/null

echo
echo "================================================================================================"
echo "ATTEMPT5 T4-ANCHORED ASYMMETRIC FUSION EVIDENCE ZIP: READY"
echo "================================================================================================"
echo "ZIP    : $ZIP"
echo "SHA256 : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Size   : $(du -h "$ZIP" | awk '{print $1}')"
echo
echo "Upload this ZIP for full audit before any 5-seed confirmation."
