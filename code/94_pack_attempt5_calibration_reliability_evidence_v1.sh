#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_final_anchor_reliability_v1"
AUD="$ROOT/audits/$STAGE/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_AUDIT.json"
Q1="$ROOT/reports/$STAGE/Q1_ASSET_MANIFEST.json"
LOCK="$ROOT/locks/$STAGE/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_LOCK_v1.0.json"
python - "$AUD" "$Q1" "$LOCK" <<'PY'
import json,sys,hashlib
for p in sys.argv[1:]:
    o=json.load(open(p))
    if o.get('status') not in ('PASS','LOCKED_BEFORE_CALIBRATION_RELIABILITY'):raise SystemExit(f'Closure gate failed: {p}')
    if o.get('protected_benchmark_accessed') is not False:raise SystemExit(f'Protected benchmark guard failed: {p}')
print('Scientific closure gate: PASS')
PY
STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="BioB3P_Attempt5_FinalAnchor_Reliability_Evidence_v1_${STAMP}"
WORK="$HOME/$NAME"
ZIP="$HOME/$NAME.zip"
rm -rf "$WORK";mkdir -p "$WORK"/{code,lock,audits,results,reports,parent_evidence,t4_states,environment}
for f in attempt5_reliability_common_v1.py 90_attempt5_lock_final_anchor_reliability_v1.py 91_attempt5_final_anchor_reliability_preflight_v1.py 92_attempt5_calibration_reliability_v1.py 93_attempt5_calibration_reliability_q1_v1.py 94_pack_attempt5_calibration_reliability_evidence_v1.sh;do cp -a "$ROOT/code/$f" "$WORK/code/";done
cp -a "$LOCK" "$WORK/lock/";cp -a "$AUD" "$WORK/audits/";cp -a "$ROOT/results/$STAGE/." "$WORK/results/";cp -a "$ROOT/reports/$STAGE/." "$WORK/reports/"
# Explicit safe-list of parent artifacts. No protected benchmark files are copied.
for f in \
 "$ROOT/locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json" \
 "$ROOT/audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json" \
 "$ROOT/results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv" \
 "$ROOT/results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv" \
 "$ROOT/results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv" \
 "$ROOT/locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json" \
 "$ROOT/audits/stage4b3d_t4_5seed_v1/STAGE4B3D_INTEGRITY_REPORT.json" \
 "$ROOT/locks/attempt5_nonlocalpair_final_gate_v1/ATTEMPT5_NONLOCALPAIR_FINAL_GATE_LOCK_v1.0.json" \
 "$ROOT/audits/attempt5_nonlocalpair_final_gate_v1/ATTEMPT5_NONLOCALPAIR_SCREEN_AUDIT.json" \
 "$ROOT/reports/attempt5_nonlocalpair_final_gate_v1/Q1_ASSET_MANIFEST.json";do cp -a "$f" "$WORK/parent_evidence/";done
for seed in 101 202 303 404 505;do
  stage=stage4b3c_tabpfn26_v1;[[ "$seed" == 404 || "$seed" == 505 ]]&&stage=stage4b3d_t4_5seed_v1
  for fold in 1 2 3 4 5;do
    src="$ROOT/results/$stage/checkpoints/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")"
    dst="$WORK/t4_states/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")";mkdir -p "$dst";cp -a "$src/T4_STATE.json" "$src/T4_STATE.npz" "$dst/"
  done
done
python - <<'PY' > "$WORK/environment/ENVIRONMENT.txt"
import sys,platform
print('python',sys.version.replace('\n',' '));print('platform',platform.platform())
for m in ['numpy','pandas','scipy','sklearn','matplotlib']:
 try:
  x=__import__(m);print(m,getattr(x,'__version__','unknown'))
 except Exception as e: print(m,'IMPORT_ERROR',repr(e))
PY
cat > "$WORK/README.txt" <<'TXT'
BioB3P-Trust final-anchor calibration/reliability evidence.
Final performance anchor: T4 + D1.
Performance candidate search: CLOSED.
This package contains development OOF/state evidence only.
Protected 85+85 benchmark artifacts are intentionally NOT packaged.
TXT
(
 cd "$WORK"
 find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
 find . -type f -printf '%P\t%s\n' | sort > PACKAGE_FILE_SIZES.tsv
)
rm -f "$ZIP";(cd "$HOME" && zip -qr "$ZIP" "$NAME")
SHA="$(sha256sum "$ZIP"|awk '{print $1}')";SIZE="$(du -h "$ZIP"|awk '{print $1}')";FILES="$(find "$WORK" -type f|wc -l)"
echo;echo "ATTEMPT5 FINAL ANCHOR RELIABILITY EVIDENCE ZIP: READY";echo "ZIP    : $ZIP";echo "SHA256 : $SHA";echo "Size   : $SIZE";echo "Files  : $FILES";echo "Protected benchmark: NOT PACKAGED"
