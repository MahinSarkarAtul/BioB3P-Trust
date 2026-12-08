#!/usr/bin/env bash
set -euo pipefail
ROOT="${HOME}/BioB3P_Trust"
STAGE="stage5a_sequence_peft_v1"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="${HOME}/BioB3P_Stage5A_Modern_Sequence_PEFT_Evidence_${TS}.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PKG="$TMP/BioB3P_Stage5A_Modern_Sequence_PEFT_Evidence_${TS}"
mkdir -p "$PKG"

copy_if(){ local p="$1"; if [[ -e "$p" ]]; then mkdir -p "$PKG/$(dirname "$p")"; cp -a "$ROOT/$p" "$PKG/$p"; fi; }

# Code + documentation
mkdir -p "$PKG/code"
cp -a "$ROOT/code/00_stage5a_safe_sequence_stack.sh" "$PKG/code/"
cp -a "$ROOT/code/39_stage5a_logic_selftest_v1.py" "$PKG/code/"
cp -a "$ROOT/code/40_stage5a_sequence_env_gate_v1.py" "$PKG/code/"
cp -a "$ROOT/code/41_stage5a_build_dev_manifest_v1.py" "$PKG/code/"
cp -a "$ROOT/code/42_stage5a_cache_frozen_residues_v1.py" "$PKG/code/"
cp -a "$ROOT/code/43_stage5a_lock_frozen_screen_v1.py" "$PKG/code/"
cp -a "$ROOT/code/44_stage5a_frozen_screen_v1.py" "$PKG/code/"
cp -a "$ROOT/code/45_stage5a_lock_peft_finalists_v1.py" "$PKG/code/"
cp -a "$ROOT/code/46_stage5a_peft_gate_v1.py" "$PKG/code/"
cp -a "$ROOT/code/47_stage5a_q1_tables_figures_v1.py" "$PKG/code/"
cp -a "$ROOT/code/48_pack_stage5a_evidence.sh" "$PKG/code/"
cp -a "$ROOT/code/stage5a_common_v1.py" "$PKG/code/"

for p in \
  "audits/$STAGE" \
  "locks/$STAGE" \
  "results/$STAGE/STAGE5A1_FROZEN_OUTER_METRICS.csv" \
  "results/$STAGE/STAGE5A1_FROZEN_OOF_PREDICTIONS.csv" \
  "results/$STAGE/STAGE5A1_FROZEN_SUMMARY.csv" \
  "results/$STAGE/STAGE5A2_PEFT_OUTER_METRICS.csv" \
  "results/$STAGE/STAGE5A2_PEFT_OOF_PREDICTIONS.csv" \
  "results/$STAGE/STAGE5A2_PEFT_SUMMARY.csv" \
  "results/$STAGE/tables" \
  "results/$STAGE/figures" \
  "results/$STAGE/frozen_tasks" \
  "results/$STAGE/peft_tasks"; do
    if [[ -e "$ROOT/$p" ]]; then mkdir -p "$PKG/$(dirname "$p")"; cp -a "$ROOT/$p" "$PKG/$p"; fi
done

# Do not include huge residue caches or model weights. Include only cache metadata/hash bindings.
mkdir -p "$PKG/cache/$STAGE"
cp -a "$ROOT/cache/$STAGE/DEV_MANIFEST.csv" "$PKG/cache/$STAGE/" 2>/dev/null || true
for d in "$ROOT/cache/$STAGE"/cache_*; do
  [[ -d "$d" ]] || continue
  bn="$(basename "$d")"; mkdir -p "$PKG/cache/$STAGE/$bn"
  cp -a "$d/CACHE_META.json" "$PKG/cache/$STAGE/$bn/" 2>/dev/null || true
  cp -a "$d/PROGRESS.json" "$PKG/cache/$STAGE/$bn/" 2>/dev/null || true
done

# Evidence integrity summary.
python - "$PKG" <<'PY'
import csv, json, sys
from pathlib import Path
p=Path(sys.argv[1]); report={'status':'PASS','checks':{},'protected_test_loaded':False}
# frozen
f=p/'results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OUTER_METRICS.csv'
o=p/'results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OOF_PREDICTIONS.csv'
if f.exists():
    rows=list(csv.DictReader(f.open())); report['checks']['frozen_outer_records']=len(rows)
    if len(rows)!=30: report['status']='PARTIAL_PASS'
    if any(str(r.get('protected_test_loaded','')).lower() not in ('false','0') for r in rows): raise SystemExit('Protected test flag violation in frozen metrics')
if o.exists():
    rows=list(csv.DictReader(o.open())); report['checks']['frozen_oof_rows']=len(rows)
    if len(rows)!=7121*3*2: report['status']='PARTIAL_PASS'
# peft is allowed partial if only screen is done; complete confirmed stage has 20 total task records = 4*5 + 1*10.
pf=p/'results/stage5a_sequence_peft_v1/STAGE5A2_PEFT_OUTER_METRICS.csv'
po=p/'results/stage5a_sequence_peft_v1/STAGE5A2_PEFT_OOF_PREDICTIONS.csv'
if pf.exists():
    rows=list(csv.DictReader(pf.open())); report['checks']['peft_outer_records']=len(rows)
    if any(str(r.get('protected_test_loaded','')).lower() not in ('false','0') for r in rows): raise SystemExit('Protected test flag violation in PEFT metrics')
if po.exists(): report['checks']['peft_oof_rows']=sum(1 for _ in csv.DictReader(po.open()))
(p/'EVIDENCE_INTEGRITY_SUMMARY.json').write_text(json.dumps(report,indent=2,sort_keys=True))
print(json.dumps(report,indent=2,sort_keys=True))
PY

(
 cd "$PKG"
 find . -type f ! -name 'SHA256SUMS.txt' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)
(
 cd "$TMP"
 zip -qr "$OUT" "$(basename "$PKG")"
)

echo "============================================================"
echo "STAGE 5A EVIDENCE PACKAGE CREATED"
echo "============================================================"
echo "$OUT"
sha256sum "$OUT"
unzip -t "$OUT" >/dev/null
echo "ZIP integrity: PASS"
echo "Note: large residue caches and Hugging Face model weights are intentionally excluded; their SHA bindings are included through cache/environment metadata."
