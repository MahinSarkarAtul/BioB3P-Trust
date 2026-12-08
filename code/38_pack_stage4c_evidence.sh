#!/usr/bin/env bash
set -euo pipefail
ROOT="${BIOB3P_ROOT:-$HOME/BioB3P_Trust}"
cd "$ROOT"

LOCK="locks/stage4c_tabpfn3_modern_v1/STAGE4C_TABPFN3_MODERN_EXECUTION_LOCK_v1.0.json"
INTEGRITY="audits/stage4c_tabpfn3_modern_v1/STAGE4C_INTEGRITY_REPORT.json"
REPORT="reports/stage4c_tabpfn3_modern_v1/STAGE4C_Q1_REPORT_MANIFEST.json"
for p in "$LOCK" "$INTEGRITY" "$REPORT"; do
  [[ -f "$p" ]] || { echo "Missing required artifact: $p" >&2; exit 2; }
done

python - <<'PY'
import json, pandas as pd
from pathlib import Path
root=Path.home()/"BioB3P_Trust"
integ=json.loads((root/'audits/stage4c_tabpfn3_modern_v1/STAGE4C_INTEGRITY_REPORT.json').read_text())
if integ.get('status')!='PASS': raise SystemExit('REFUSE PACK: Stage 4C integrity status is not PASS')
if integ.get('protected_test_loaded') is not False: raise SystemExit('REFUSE PACK: protected-test flag is not false')
metrics=pd.read_csv(root/'results/stage4c_tabpfn3_modern_v1/STAGE4C_OUTER_METRICS.csv')
oof=pd.read_csv(root/'results/stage4c_tabpfn3_modern_v1/STAGE4C_OOF_PREDICTIONS.csv')
if len(metrics)!=60: raise SystemExit(f'REFUSE PACK: outer metrics={len(metrics)}, expected 60')
if len(oof)!=7121*3*4: raise SystemExit(f'REFUSE PACK: OOF rows={len(oof)}, expected {7121*3*4}')
if oof.duplicated(['branch','seed','row_index']).any(): raise SystemExit('REFUSE PACK: duplicate branch/seed/row OOF predictions')
if set(metrics.branch.astype(str))!={'M0','M1','M2','M3'}: raise SystemExit('REFUSE PACK: wrong branch universe')
print('Stage 4C evidence pre-pack verification: PASS')
print('  outer records:',len(metrics))
print('  OOF records  :',len(oof))
print('  protected test: FALSE')
PY

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$HOME/BioB3P_Stage4C_TabPFN3_Modern_Evidence_${STAMP}.zip"
LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT

# Compact evidence only. Huge Fusion/ESM caches and external TabPFN checkpoints are intentionally excluded;
# their paths/hashes are frozen in the execution lock.
{
  printf '%s\n' \
    code/00_stage4c_safe_upgrade_tabpfn840.sh \
    code/34_stage4c_tabpfn3_env_gate_v1.py \
    code/35_stage4c_lock_tabpfn3_modern_v1.py \
    code/36_stage4c_nested_tabpfn3_modern_v1.py \
    code/37_stage4c_q1_tables_figures_v1.py \
    code/38_pack_stage4c_evidence.sh \
    locks/stage4c_tabpfn3_modern_v1/STAGE4C_TABPFN3_MODERN_EXECUTION_LOCK_v1.0.json \
    results/stage4c_tabpfn3_modern_v1/STAGE4C_OUTER_METRICS.csv \
    results/stage4c_tabpfn3_modern_v1/STAGE4C_OOF_PREDICTIONS.csv \
    results/stage4c_tabpfn3_modern_v1/TABLE_STAGE4C_NESTED_SUMMARY.csv \
    results/stage4c_tabpfn3_modern_v1/TABLE_STAGE4C_POOLED_OOF_BY_SEED.csv \
    results/stage4c_tabpfn3_modern_v1/TABLE_STAGE4C_FEATURE_FREQUENCY.csv \
    results/stage4c_tabpfn3_modern_v1/TABLE_STAGE4C_MI_VS_STABMI_OVERLAP.csv \
    results/stage4c_tabpfn3_modern_v1/TABLE_STAGE4C_PAIRED_VS_T4.csv \
    reports/stage4c_tabpfn3_modern_v1/STAGE4C_Q1_REPORT_MANIFEST.json \
    reports/stage4c_tabpfn3_modern_v1/SHA256SUMS_REPORT.txt
  find audits/stage4c_tabpfn3_modern_v1 -type f | sort
  find reports/stage4c_tabpfn3_modern_v1/tables -type f | sort
  find reports/stage4c_tabpfn3_modern_v1/figures_600dpi -type f | sort
  # include compact final per-fold json/npz checkpoints for independent audit/resume provenance
  find results/stage4c_tabpfn3_modern_v1/checkpoints -type f \( -name 'M?.json' -o -name 'M?.npz' \) | sort
} > "$LIST"

while IFS= read -r p; do [[ -f "$p" ]] || { echo "Missing pack item: $p" >&2; exit 3; }; done < "$LIST"
zip -q "$OUT" -@ < "$LIST"
sha256sum "$OUT"
echo "Evidence ZIP: $OUT"
unzip -t "$OUT" >/dev/null
echo "ZIP integrity: PASS"
