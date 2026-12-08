#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

LOCK="$ROOT/locks/attempt5_e2150_inner_oof_reconstruction_v1/ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_LOCK_v1.0.json"
RES="$ROOT/results/attempt5_e2150_inner_oof_reconstruction_v1"
AUD="$ROOT/audits/attempt5_e2150_inner_oof_reconstruction_v1"
AUDJSON="$AUD/ATTEMPT5_E2150_INNER_OOF_RECONSTRUCTION_AUDIT.json"

for f in \
  "$LOCK" \
  "$AUDJSON" \
  "$RES/TABLE_E2150_INNER_RECONSTRUCTION_VERIFICATION.csv" \
  "$RES/E2_150_RECONSTRUCTED_INNER_OOF_ALL_FOLDS.csv"; do
  [[ -f "$f" ]] || { echo "ERROR missing $f" >&2; exit 2; }
done

python - "$AUDJSON" "$LOCK" <<'PY'
import json,sys,hashlib
aud=json.load(open(sys.argv[1])); lock=json.load(open(sys.argv[2]))
assert aud["status"]=="PASS"
assert aud["decision"]=="E2_150_INNER_OOF_RECONSTRUCTION_VERIFIED"
assert aud["outer_folds_reconstructed"]==15
assert aud["inner_fits_total"]==45
assert aud["all_thresholds_exactly_reproduced"] is True
assert aud["all_inner_oof_mcc_exactly_reproduced"] is True
assert aud["reconstruction_training_performed"] is True
assert aud["new_scientific_model_search"] is False
assert aud["protected_benchmark_accessed"] is False
assert aud["lock_payload_sha256"]==lock["lock_payload_sha256"]
print("RECONSTRUCTION PACK PREFLIGHT: PASS")
print("Historical thresholds: 15/15 EXACT")
print("Historical inner MCC  : 15/15 EXACT")
print("Scientific search     : NONE")
print("Protected benchmark   : NOT ACCESSED")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_E2150_InnerOOF_Reconstruction_Evidence_v1_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{code,lock,audit,results,folds,parents,inventory,environment}

for f in \
  74_attempt5_lock_e2150_inner_reconstruction_v1.py \
  75_attempt5_reconstruct_e2150_inner_oof_v1.py \
  76_pack_attempt5_e2150_inner_reconstruction_evidence_v1.sh \
  44_stage5a_frozen_screen_v1.py \
  stage5a_common_v1.py; do
  [[ -f "$ROOT/code/$f" ]] && cp -a "$ROOT/code/$f" "$OUT/code/"
done

cp -a "$LOCK" "$OUT/lock/"
cp -a "$AUD"/. "$OUT/audit/"
cp -a "$RES/TABLE_E2150_INNER_RECONSTRUCTION_VERIFICATION.csv" "$OUT/results/"
cp -a "$RES/E2_150_RECONSTRUCTED_INNER_OOF_ALL_FOLDS.csv" "$OUT/results/"

# Final reconstructed indexed OOF artifacts are small; package all of them.
find "$RES/folds" -type f \( -name 'E2_150_INNER_OOF_FINAL.json' -o -name 'E2_150_INNER_OOF_FINAL.npz' -o -name 'inner_*.json' -o -name 'inner_*.npz' \) -print0 |
while IFS= read -r -d '' f; do
  rel="${f#$RES/}"
  mkdir -p "$OUT/folds/$(dirname "$rel")"
  cp -a "$f" "$OUT/folds/$rel"
done

# Small parent evidence.
for rel in \
  "audits/attempt5_asymmetric_fusion_readiness_v1/ATTEMPT5_ASYMFUSION_READINESS_AUDIT.json" \
  "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json" \
  "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_RUNNER_HARDENING_LOCK_v1.1.json" \
  "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json" \
  "audits/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json"; do
  [[ -f "$ROOT/$rel" ]] || { echo "ERROR missing $ROOT/$rel" >&2; exit 3; }
  q="$OUT/parents/$rel"
  mkdir -p "$(dirname "$q")"
  cp -a "$ROOT/$rel" "$q"
done

cat > "$OUT/README.txt" <<'EOF'
BioB3P-Trust E2_150 inner-OOF reconstruction evidence.

Why this stage exists:
The historical frozen Stage5A1 runner created E2_150 inner-OOF probabilities in
memory to choose its threshold, but did not persist those probabilities after a
completed task. It also deleted completed TRAIN_STATE.pt files by design.

This stage therefore deterministically reruns ONLY the original frozen E2_150
head training on the already frozen residue cache. It performs no new model
search and does not change the Stage5A1 scientific protocol.

Acceptance requires every reconstructed seed/fold to reproduce the immutable
historical Stage5A1 threshold and inner-OOF MCC exactly. Only after that PASS may
a separate T4-anchored fusion lock be created.

The fixed 85+85 benchmark is not accessed.
EOF

python - <<'PY' > "$OUT/environment/versions.txt"
import importlib.metadata as md, platform
print("python", platform.python_version())
for n in ["numpy","pandas","scipy","scikit-learn","torch"]:
    try: print(n, md.version(n))
    except Exception as e: print(n,"UNAVAILABLE",repr(e))
PY

if find "$OUT" -type f | grep -Eqi '(test_pos\.fasta|test_neg\.fasta|protected.*\.(fasta|csv|npy|npz)|85[_x-]?85.*\.(fasta|csv|npy|npz))'; then
  echo "ERROR: protected-like benchmark artifact detected in reconstruction package" >&2
  exit 5
fi

(
  cd "$OUT"
  find . -type f ! -path './inventory/SHA256_PACKAGE_FILES.txt' -print0 \
    | sort -z | xargs -0 -r sha256sum
) > "$OUT/inventory/SHA256_PACKAGE_FILES.txt"

find "$OUT" -type f -printf '%s\t%p\n' | sort -n > "$OUT/inventory/PACKAGE_FILE_SIZES.tsv"

(cd "$(dirname "$OUT")"; zip -qr "$ZIP" "$(basename "$OUT")")
unzip -tq "$ZIP" >/dev/null

echo
echo "================================================================================================"
echo "ATTEMPT5 E2_150 INNER-OOF RECONSTRUCTION EVIDENCE ZIP: READY"
echo "================================================================================================"
echo "ZIP    : $ZIP"
echo "SHA256 : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Size   : $(du -h "$ZIP" | awk '{print $1}')"
echo
echo "Upload this ZIP. Do not start learned fusion until it is audited."
