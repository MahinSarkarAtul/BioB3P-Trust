#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
STAGE="attempt5_final_anchor_uncertainty_v1"
AUD="$ROOT/audits/$STAGE/ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_AUDIT.json"
Q1="$ROOT/reports/$STAGE/Q1_ASSET_MANIFEST.json"
LOCK="$ROOT/locks/$STAGE/ATTEMPT5_FINAL_ANCHOR_UNCERTAINTY_LOCK_v1.0.json"
AMEND="$ROOT/audits/attempt5_final_anchor_reliability_amendment_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_TECHNICAL_AMENDMENT_v1.0.1.json"
python - "$AUD" "$Q1" "$LOCK" "$AMEND" <<'PY'
import json,sys
for p in sys.argv[1:]:
 o=json.load(open(p))
 if o.get('status') not in ('PASS','LOCKED_BEFORE_UNCERTAINTY_ANALYSIS'): raise SystemExit(f'Closure gate failed: {p}')
 if o.get('protected_benchmark_accessed') is not False: raise SystemExit(f'Protected benchmark guard failed: {p}')
print('Scientific closure gate: PASS')
PY
STAMP="$(date +%Y%m%d_%H%M%S)";NAME="BioB3P_Attempt5_FinalAnchor_Uncertainty_Evidence_v1_${STAMP}";WORK="$HOME/$NAME";ZIP="$HOME/$NAME.zip"
rm -rf "$WORK";mkdir -p "$WORK"/{code,lock,audits,results,reports,parent_evidence,t4_states,environment}
for f in attempt5_uncertainty_common_v1.py 95_attempt5_reliability_threshold_precision_amendment_v1.py 96_attempt5_lock_final_anchor_uncertainty_v1.py 97_attempt5_final_anchor_uncertainty_preflight_v1.py 98_attempt5_selective_conformal_uncertainty_v1.py 99_attempt5_selective_conformal_uncertainty_q1_v1.py 100_pack_attempt5_selective_conformal_uncertainty_evidence_v1.sh;do cp -a "$ROOT/code/$f" "$WORK/code/";done
cp -a "$LOCK" "$WORK/lock/";cp -a "$AUD" "$WORK/audits/";cp -a "$ROOT/results/$STAGE/." "$WORK/results/";cp -a "$ROOT/reports/$STAGE/." "$WORK/reports/"
cp -a "$ROOT/audits/attempt5_final_anchor_reliability_amendment_v1/." "$WORK/parent_evidence/"
for f in \
 "$ROOT/locks/attempt5_final_anchor_reliability_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_LOCK_v1.0.json" \
 "$ROOT/audits/attempt5_final_anchor_reliability_v1/ATTEMPT5_FINAL_ANCHOR_RELIABILITY_AUDIT.json" \
 "$ROOT/results/attempt5_final_anchor_reliability_v1/RELIABILITY_OOF_PREDICTIONS.csv" \
 "$ROOT/results/attempt5_final_anchor_reliability_v1/TABLE_RELIABILITY_CALIBRATION_PARAMETERS.csv" \
 "$ROOT/results/attempt5_final_anchor_reliability_v1/TABLE_RELIABILITY_FOLD_METRICS.csv" \
 "$ROOT/results/attempt5_final_anchor_reliability_v1/TABLE_RELIABILITY_SEED_SUMMARY.csv" \
 "$ROOT/reports/attempt5_final_anchor_reliability_v1/Q1_ASSET_MANIFEST.json" \
 "$ROOT/locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json" \
 "$ROOT/audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json" \
 "$ROOT/results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv" \
 "$ROOT/results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv"; do cp -a "$f" "$WORK/parent_evidence/";done
for seed in 101 202 303 404 505;do stage=stage4b3c_tabpfn26_v1;[[ "$seed" == 404 || "$seed" == 505 ]]&&stage=stage4b3d_t4_5seed_v1;for fold in 1 2 3 4 5;do src="$ROOT/results/$stage/checkpoints/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")";dst="$WORK/t4_states/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")";mkdir -p "$dst";cp -a "$src/T4_STATE.json" "$src/T4_STATE.npz" "$dst/";done;done
python - <<'PY' > "$WORK/environment/ENVIRONMENT.txt"
import sys,platform
print('python',sys.version.replace('\n',' '));print('platform',platform.platform())
for m in ['numpy','pandas','scipy','sklearn','matplotlib']:
 try:
  x=__import__(m);print(m,getattr(x,'__version__','unknown'))
 except Exception as e:print(m,'IMPORT_ERROR',repr(e))
PY
cat > "$WORK/README.txt" <<'TXT'
BioB3P-Trust frozen T4+D1 selective/conformal uncertainty evidence.
Performance search: CLOSED. Temperature calibration: NOT RETAINED.
Selective uncertainty uses only the frozen D1 logit-margin on held-out OOF predictions.
Mondrian conformal results are explicitly an empirical cross-fitted development diagnostic, not a formal finite-sample guarantee for the outer model or protected benchmark.
Protected 85+85 benchmark artifacts are intentionally NOT packaged.
TXT
(
 cd "$WORK"
 find . -type f ! -name SHA256SUMS.txt ! -name PACKAGE_FILE_SIZES.tsv -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
 find . -type f ! -name PACKAGE_FILE_SIZES.tsv -printf '%P\t%s\n' | sort > PACKAGE_FILE_SIZES.tsv
)
rm -f "$ZIP";(cd "$HOME" && zip -qr "$ZIP" "$NAME")
SHA="$(sha256sum "$ZIP"|awk '{print $1}')";SIZE="$(du -h "$ZIP"|awk '{print $1}')";FILES="$(find "$WORK" -type f|wc -l)"
echo;echo "ATTEMPT5 FINAL ANCHOR UNCERTAINTY EVIDENCE ZIP: READY";echo "ZIP    : $ZIP";echo "SHA256 : $SHA";echo "Size   : $SIZE";echo "Files  : $FILES";echo "Protected benchmark: NOT PACKAGED"
