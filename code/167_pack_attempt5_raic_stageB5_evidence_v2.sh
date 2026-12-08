#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"
LOCK="$ROOT/locks/attempt5_raic_v2_stageB5/ATTEMPT5_RAIC_STAGEB5_COMPLEMENTARITY_LOCK_v2.2.json"
REPORT="$ROOT/reports/attempt5_raic_v2_stageB5/ATTEMPT5_RAIC_STAGEB5_COMPLEMENTARITY_REPORT_v2.2.json"
[[ -f "$LOCK" ]] || { echo "ERROR missing Stage-B.5 lock" >&2; exit 2; }
[[ -f "$REPORT" ]] || { echo "ERROR missing Stage-B.5 report" >&2; exit 2; }
python - "$REPORT" <<'PY'
import json,sys
p=sys.argv[1]; d=json.load(open(p))
assert d["status"]=="PASS"
assert d["protected_benchmark_accessed"] is False
assert d["new_training"] is False and d["new_model_inference"] is False
assert d["predictive_candidate_selection"] is False
assert d["official_predictor_changed"] is False
assert d["decision"]["next_for_current_paper"]=="PROCEED_TO_XAI_FAITHFULNESS_WITH_OFFICIAL_T4_D1_UNCHANGED"
print("STAGE-B.5 EVIDENCE PACK PREFLIGHT: PASS")
PY
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_RAIC_v2_StageB5_Evidence_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{code,locks,reports,results,parent_provenance}
for f in \
  attempt5_raic_stageB5_common_v2_2.py \
  165_attempt5_lock_raic_stageB5_complementarity_v2.py \
  166_attempt5_raic_stageB5_complementarity_audit_v2.py \
  167_pack_attempt5_raic_stageB5_evidence_v2.sh; do
  cp -a "$ROOT/code/$f" "$OUT/code/"
done
cp -a "$ROOT/locks/attempt5_raic_v2_stageB5/." "$OUT/locks/"
cp -a "$ROOT/reports/attempt5_raic_v2_stageB5/." "$OUT/reports/"
cp -a "$ROOT/results/attempt5_raic_v2_stageB5/." "$OUT/results/"
for f in \
  "$ROOT/locks/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json" \
  "$ROOT/audits/attempt5_predictive_tuning_closure_v1/ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_AUDIT_v1.0.json" \
  "$ROOT/locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_PROTOCOL_LOCK_v2.1.json" \
  "$ROOT/locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_TECHNICAL_AMENDMENT_v2.1.1.json" \
  "$ROOT/reports/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_SEED101_REPORT.json" \
  "$ROOT/reports/attempt5_raic_v2_stageB/TABLE_RAIC_STAGEB_SEED101_Q1_SUMMARY.csv" \
  "$ROOT/results/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_OOF_DECISIONS.csv" \
  "$ROOT/audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json"; do
  [[ -f "$f" ]] && cp -a "$f" "$OUT/parent_provenance/"
done
cat > "$OUT/README_SCOPE.txt" <<'EOF'
BioB3P-RAIC v2 Stage-B.5 post-protected analysis-only complementarity evidence.
No protected 85+85 data are copied. No new training/inference, threshold fitting, or predictive candidate selection occurred.
The official T4+D1 predictor is unchanged. Any label-using oracle is diagnostic headroom only.
The current paper remains under the permanent predictive-tuning closure; next stage is XAI/faithfulness.
EOF
(
  cd "$OUT"
  find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)
(cd "$(dirname "$OUT")" && zip -qr "$ZIP" "$(basename "$OUT")")
unzip -tq "$ZIP" >/dev/null
sha256sum "$ZIP"
echo "EVIDENCE ZIP: $ZIP"
