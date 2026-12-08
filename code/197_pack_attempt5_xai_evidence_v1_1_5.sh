#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"
FINAL="$ROOT/reports/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_FINAL_Q1_CLOSURE_v1.1.5.json"
[[ -f "$FINAL" ]] || { echo "ERROR: final XAI v1.1.5 closure missing: $FINAL" >&2; exit 2; }
python - "$FINAL" <<'PY'
import json,sys
p=sys.argv[1]; o=json.load(open(p))
assert o.get('status')=='PASS'
assert o.get('scientific_decision')=='XAI_FAITHFULNESS_PHASE_COMPLETE_OFFICIAL_T4_D1_UNCHANGED'
assert o.get('predictive_model_changed') is False
assert o.get('threshold_changed') is False
assert o.get('calibration_changed') is False
print('FINAL CLOSURE PREFLIGHT: PASS')
PY
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_XAI_v1_1_5_Evidence_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{code,locks,audits,inputs,results,reports,inventory,environment}

copy_file(){ local rel="$1"; [[ -f "$ROOT/$rel" ]] || return 0; mkdir -p "$OUT/$(dirname "$rel")"; cp -a "$ROOT/$rel" "$OUT/$rel"; }
copy_tree_small(){ local rel="$1"; [[ -d "$ROOT/$rel" ]] || return 0; mkdir -p "$OUT/$rel"; find "$ROOT/$rel" -type f -size -50M -print0 | while IFS= read -r -d '' f; do local r="${f#$ROOT/}"; mkdir -p "$OUT/$(dirname "$r")"; cp -a "$f" "$OUT/$r"; done; }

for f in \
 code/attempt5_xai_common_v1_1.py \
 code/attempt5_xai_common_v1_1_5.py \
 code/attempt5_xai_methods_v1_1_5.py \
 code/180_attempt5_xai_consolidated_amendment_v1_1_5.py \
 code/190_attempt5_xai_nofit_preflight_v1_1_5.py \
 code/191_attempt5_xai_historical_t4_canary_v1_1_5.py \
 code/192_attempt5_xai_primary_crossfitted_v1_1_5.py \
 code/193_attempt5_xai_primary_analyze_q1_v1_1_5.py \
 code/194_attempt5_freeze_xai_primary_conclusions_v1_1_5.py \
 code/195_attempt5_xai_protected_confirmatory_v1_1_5.py \
 code/196_attempt5_xai_final_q1_v1_1_5.py \
 code/197_pack_attempt5_xai_evidence_v1_1_5.sh \
 code/29_stage4b3c_nested_tabpfn26_v1.py \
 code/32_stage4b3d_t4_5seed_confirm_v1.py \
 locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PROTOCOL_LOCK_v1.1.json \
 locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.2.json \
 locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.3.json \
 locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_TECHNICAL_AMENDMENT_v1.1.5.json \
 locks/attempt5_xai_faithfulness_v1_1/ATTEMPT5_XAI_PRIMARY_CONCLUSIONS_FREEZE_v1.1.5.json \
 locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json \
 locks/stage4b3c_tabpfn_v1/STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json \
 inputs/attempt5_xai_faithfulness_v1_1/XAI_EXACT_D1_THRESHOLDS_25FOLD.csv \
 inputs/attempt5_xai_faithfulness_v1_1/XAI_PRIMARY_CROSSFITTED_COHORT.csv \
 inputs/attempt5_xai_faithfulness_v1_1/XAI_DONOR_ROBUSTNESS_COHORT.csv \
 inputs/attempt5_xai_faithfulness_v1_1/XAI_SHAPLEY_AUDIT_COHORT.csv; do copy_file "$f"; done

copy_tree_small audits/attempt5_xai_faithfulness_v1_1
copy_tree_small results/attempt5_xai_faithfulness_v1_1
copy_tree_small reports/attempt5_xai_faithfulness_v1_1

# Small authoritative historical metadata only; never package giant caches/checkpoints.
find "$ROOT/results/stage4b3c_tabpfn26_v1/checkpoints" "$ROOT/results/stage4b3d_t4_5seed_v1/checkpoints" \
  -type f \( -name 'T4.json' -o -name 'T4_STATE.json' \) -print0 2>/dev/null | while IFS= read -r -d '' f; do
  r="${f#$ROOT/}"; mkdir -p "$OUT/$(dirname "$r")"; cp -a "$f" "$OUT/$r"
done

{
 echo "created=$(date -Is)"
 echo "project_root=$ROOT"
 echo "conda_env=${CONDA_DEFAULT_ENV:-}"
 echo "CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-UNSET}"
 python --version
} > "$OUT/environment/runtime.txt" 2>&1

(cd "$OUT" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$OUT/inventory/SHA256SUMS.txt"
find "$OUT" -type f -printf '%s\t%p\n' | sort -k2 > "$OUT/inventory/FILES.tsv"
(cd "$(dirname "$OUT")" && zip -qr "$ZIP" "$(basename "$OUT")")
unzip -tq "$ZIP"
echo "============================================================"
echo "BIOB3P XAI v1.1.5 EVIDENCE ZIP READY"
echo "============================================================"
sha256sum "$ZIP"
ls -lh "$ZIP"
