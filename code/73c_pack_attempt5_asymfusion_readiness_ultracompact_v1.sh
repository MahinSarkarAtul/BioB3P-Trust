#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

RES="$ROOT/results/attempt5_asymmetric_fusion_readiness_v1"
AUD="$ROOT/audits/attempt5_asymmetric_fusion_readiness_v1"
AUDJSON="$AUD/ATTEMPT5_ASYMFUSION_READINESS_AUDIT.json"

for f in   "$AUDJSON"   "$RES/TABLE_T4_INNER_STATE_VERIFICATION.csv"   "$RES/TABLE_STAGE5A1_INNER_ARTIFACT_INVENTORY.csv"   "$RES/TABLE_E2_150_INNER_OOF_MAPPING.csv"   "$RES/TABLE_STAGE5A1_SOURCE_HITS.csv"   "$RES/STAGE5A1_SOURCE_REFERENCE_HITS.txt"; do
  [[ -f "$f" ]] || { echo "ERROR missing $f" >&2; exit 2; }
done

python - "$AUDJSON" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["status"]=="PASS"
assert d["readiness_status"]=="NEEDS_MINIMAL_E2_150_INNER_OOF_RECONSTRUCTION"
assert d["t4_inner_state_ready"] is True
assert d["e2_150_inner_oof_ready"] is False
assert d["selected_sequence_expert"]=="E2_150"
assert d["protected_benchmark_accessed"] is False
print("ULTRA-COMPACT PACK PREFLIGHT: PASS")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_AsymFusion_Readiness_ULTRACOMPACT_v1_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{audit,inventory,source,parents}

cp -a "$AUDJSON" "$OUT/audit/"
cp -a "$RES/TABLE_T4_INNER_STATE_VERIFICATION.csv" "$OUT/inventory/"
cp -a "$RES/TABLE_STAGE5A1_INNER_ARTIFACT_INVENTORY.csv" "$OUT/inventory/"
cp -a "$RES/TABLE_E2_150_INNER_OOF_MAPPING.csv" "$OUT/inventory/"
cp -a "$RES/TABLE_STAGE5A1_SOURCE_HITS.csv" "$OUT/inventory/"
cp -a "$RES/STAGE5A1_SOURCE_REFERENCE_HITS.txt" "$OUT/inventory/"

for f in   39_stage5a_logic_selftest_v1.py   40_stage5a_sequence_env_gate_v1.py   41_stage5a_build_dev_manifest_v1.py   42_stage5a_cache_frozen_residues_v1.py   43_stage5a_lock_frozen_screen_v1.py   44_stage5a_frozen_screen_v1.py   stage5a_common_v1.py; do
  [[ -f "$ROOT/code/$f" ]] && cp -a "$ROOT/code/$f" "$OUT/source/"
done

for rel in   "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json"   "audits/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json"   "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json"   "cache/stage5a_sequence_peft_v1/DEV_MANIFEST.csv"   "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_SUMMARY.csv"   "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OUTER_METRICS.csv"   "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json"   "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv"   "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"; do
  [[ -f "$ROOT/$rel" ]] || continue
  q="$OUT/parents/$rel"
  mkdir -p "$(dirname "$q")"
  cp -a "$ROOT/$rel" "$q"
done

cat > "$OUT/README.txt" <<'EOF'
Ultra-compact readiness diagnostic for BioB3P-Trust asymmetric fusion.

This package intentionally contains NO .npz, .pt, .pth, or .npy files.
Its purpose is to inspect Stage5A1 source and artifact inventory first, then
request only the exact one/few binary files needed.

Keep all original project files and the larger archival ZIPs locally.
Do not delete any Stage5A1 checkpoints.
EOF

if find "$OUT" -type f \( -iname '*.npz' -o -iname '*.pt' -o -iname '*.pth' -o -iname '*.npy' \) | grep -q .; then
  echo "ERROR: binary checkpoint/array leaked into ultra-compact package" >&2
  exit 5
fi

(
  cd "$OUT"
  find . -type f ! -name 'SHA256SUMS.txt' -print0 | sort -z | xargs -0 -r sha256sum
) > "$OUT/SHA256SUMS.txt"

(cd "$(dirname "$OUT")"; zip -qr "$ZIP" "$(basename "$OUT")")
unzip -tq "$ZIP" >/dev/null

echo
echo "ATTEMPT5 ASYMMETRIC FUSION READINESS ULTRA-COMPACT ZIP: READY"
echo "ZIP    : $ZIP"
echo "SHA256 : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Size   : $(du -h "$ZIP" | awk '{print $1}')"
echo
echo "Upload THIS ultra-compact ZIP first."
echo "Keep the 212M and 117M archives locally; do not delete them."
