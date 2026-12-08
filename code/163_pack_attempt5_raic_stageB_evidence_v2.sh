#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
LOCK="$ROOT/locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_PROTOCOL_LOCK_v2.1.json"
REP="$ROOT/reports/attempt5_raic_v2_stageB"
RES="$ROOT/results/attempt5_raic_v2_stageB"
[[ -f "$LOCK" ]] || { echo "Missing Stage-B lock" >&2; exit 2; }
[[ -f "$REP/ATTEMPT5_RAIC_STAGEB_SEED101_REPORT.json" ]] || { echo "Missing Stage-B final report" >&2; exit 2; }
python - "$ROOT" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]).expanduser().resolve()
def h(p):
    x=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): x.update(b)
    return x.hexdigest()
def canon(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False,default=str).encode()).hexdigest()
lock=json.loads((root/'locks/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_PROTOCOL_LOCK_v2.1.json').read_text())
ls=lock.pop('lock_payload_sha256'); assert ls==canon(lock)
rep=json.loads((root/'reports/attempt5_raic_v2_stageB/ATTEMPT5_RAIC_STAGEB_SEED101_REPORT.json').read_text())
rs=rep.pop('report_payload_sha256'); assert rs==canon(rep)
assert rep['status']=='PASS' and rep['protected_benchmark_accessed'] is False
for fold in range(1,6):
    p=root/f'results/attempt5_raic_v2_stageB/seed_0101/fold_{fold:02d}/RAIC_STAGEB_FOLD_FINAL.json'
    a=json.loads(p.read_text()); s=a.pop('audit_payload_sha256'); assert s==canon(a)
    assert a['status']=='PASS' and a['protected_benchmark_accessed'] is False
print('STAGE-B PACK PREFLIGHT: PASS')
print('Decision:',rep['decision']['decision'])
PY
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_RAIC_StageB_Evidence_v2_${STAMP}"
mkdir -p "$OUT"/{code,locks,reports,results,provenance}
for f in 161_attempt5_lock_raic_stageB_v2.py 162_attempt5_raic_stageB_controls_v2.py 163_pack_attempt5_raic_stageB_evidence_v2.sh; do
  cp -a "$ROOT/code/$f" "$OUT/code/"
done
cp -a "$LOCK" "$OUT/locks/"
cp -a "$ROOT/locks/attempt5_raic_v2/ATTEMPT5_RAIC_V2_PROTOCOL_LOCK_v2.0.json" "$OUT/locks/"
cp -a "$ROOT/reports/attempt5_raic_v2_stageA/ATTEMPT5_RAIC_STAGEA_SEED101_GATE.json" "$OUT/provenance/"
cp -a "$ROOT/reports/attempt5_raic_v2_stageA/TABLE_RAIC_STAGEA_SEED101_FOLD_METRICS.csv" "$OUT/provenance/"
cp -a "$REP"/. "$OUT/reports/"
find "$RES" -type f \( -name 'RAIC_STAGEB_FOLD_FINAL.json' -o -name 'RAIC_STAGEB_FOLD_PREDICTIONS.csv' -o -name 'RAIC_STAGEB_FOLD_RETRIEVAL.csv' \) -print0 |
while IFS= read -r -d '' f; do
  rel="${f#$RES/}"; mkdir -p "$OUT/results/$(dirname "$rel")"; cp -a "$f" "$OUT/results/$rel"
done
find "$OUT" -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > "$OUT/SHA256SUMS.txt"
ZIP="$OUT.zip"
(cd "$(dirname "$OUT")" && zip -qr "$ZIP" "$(basename "$OUT")")
sha256sum "$ZIP"
echo "Evidence ZIP: $ZIP"
