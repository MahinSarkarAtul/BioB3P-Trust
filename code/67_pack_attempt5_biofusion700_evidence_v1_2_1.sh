#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

RES="$ROOT/results/attempt5_biofusion700_v1_2"
AUD="$ROOT/audits/attempt5_biofusion700_v1_2"
REP="$ROOT/reports/attempt5_biofusion700_v1_2"
LOCKDIR="$ROOT/locks/attempt5_biofusion700_v1_2"
LOCK="$LOCKDIR/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json"
AMEND="$LOCKDIR/ATTEMPT5_BIOFUSION700_TECHNICAL_AMENDMENT_v1.2.1.json"

required=(
  "$RES/TABLE_BIOFUSION_PAIRED_OUTER.csv"
  "$RES/TABLE_BIOFUSION_PRIMARY_SUMMARY.csv"
  "$RES/TABLE_BIOFUSION_SEED_SUMMARY.csv"
  "$RES/TABLE_BIOFUSION_M1_FEATURE_STABILITY.csv"
  "$AUD/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json"
  "$AUD/TABLE_TABPFN_ROW_ORDER_CANARY.csv"
  "$REP/Q1_ASSET_MANIFEST.csv"
  "$LOCK"
  "$AMEND"
  "$ROOT/code/65_attempt5_biofusion700_matched_v1_2.py"
  "$ROOT/code/65_attempt5_biofusion700_matched_v1_2_1.py"
)

for p in "${required[@]}"; do
  [[ -f "$p" ]] || { echo "ERROR missing $p"; exit 2; }
done

python - "$ROOT" <<'PY'
import json,sys,hashlib
from pathlib import Path

root=Path(sys.argv[1])
aud=root/'audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json'
lockp=root/'locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json'
amp=root/'locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_TECHNICAL_AMENDMENT_v1.2.1.json'
s=json.loads(aud.read_text())
lock=json.loads(lockp.read_text())
am=json.loads(amp.read_text())

assert s.get('status')=='PASS'
assert s.get('fold_evaluations')==25
assert s.get('seed_evaluations')==5
assert s.get('protected_benchmark_accessed') is False
assert s.get('decision')=='DO_NOT_PROMOTE_BIOFUSION700'

assert am.get('technical_amendment_version')=='1.2.1'
assert am.get('scientific_change') is False
assert am.get('scientific_lock_payload_sha256')==lock.get('lock_payload_sha256')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()

assert sha(root/am['parent_runner_path'])==am['parent_runner_sha256']
assert sha(root/am['new_runner_path'])==am['new_runner_sha256']

print('PACK PREFLIGHT: PASS')
print('Decision:',s.get('decision'))
print('Technical amendment: v1.2.1 VERIFIED')
print('Scientific change: False')
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_BioFusion700_Evidence_v1_2_1_${STAMP}"
PACK="$OUT/package"
ZIP="$OUT.zip"

mkdir -p "$PACK"/{code,locks,results,audits,reports,inventory,environment}

# Scientific v1.2 code plus the exact resume runner used to finish the run.
for f in \
  attempt5_biofusion_common_v1_2.py \
  63_attempt5_lock_biofusion700_v1_2.py \
  64_attempt5_tabpfn_row_order_canary_v1_2.py \
  65_attempt5_biofusion700_matched_v1_2.py \
  65_attempt5_biofusion700_matched_v1_2_1.py \
  66_attempt5_biofusion700_q1_v1_2.py \
  67_pack_attempt5_biofusion700_evidence_v1_2.sh
do
  [[ -f "$ROOT/code/$f" ]] && cp -a "$ROOT/code/$f" "$PACK/code/"
done

# Include this corrected evidence packer if it has been copied into project code.
[[ -f "$ROOT/code/67_pack_attempt5_biofusion700_evidence_v1_2_1.sh" ]] && \
  cp -a "$ROOT/code/67_pack_attempt5_biofusion700_evidence_v1_2_1.sh" "$PACK/code/"

cp -a "$LOCK" "$PACK/locks/"
cp -a "$AMEND" "$PACK/locks/"
cp -a "$RES"/*.csv "$PACK/results/"
cp -a "$AUD"/. "$PACK/audits/"
cp -a "$REP"/. "$PACK/reports/"

# Preserve every finalized fold artifact. Partial transient states are inventoried,
# but only final fold payloads are copied into the compact evidence package.
find "$RES/checkpoints" -type f \( -name 'FOLD_FINAL.json' -o -name 'FOLD_FINAL.npz' \) -print0 |
while IFS= read -r -d '' f; do
  rel="${f#$RES/}"
  mkdir -p "$PACK/results/$(dirname "$rel")"
  cp -a "$f" "$PACK/results/$rel"
done

find "$RES/checkpoints" -type f -printf '%s\t%p\n' | sort \
  > "$PACK/inventory/CHECKPOINT_INVENTORY.tsv"

python - <<'PY' > "$PACK/environment/versions.txt"
import importlib.metadata as m, platform
print("python", platform.python_version())
for p in ["numpy","pandas","scipy","scikit-learn","torch","tabpfn"]:
    try: print(p,m.version(p))
    except: pass
PY

cat > "$PACK/README.txt" <<'EOF'
Attempt-5 BioFusion700 development-only evidence — final decision DO_NOT_PROMOTE_BIOFUSION700.

HIST = immutable historical T4 + D1 reference.
M0   = current-environment matched T4-style refit.
M1   = BioCore13 + MI687(Fusion2121) = exactly 700 dimensions.

The v1.2 scientific protocol and lock were not altered.
The run was completed with technical resume amendment v1.2.1 after a
resume-bookkeeping KeyError. The amendment restores/reconstructs selector
metadata without changing persisted predictions, folds, seeds, feature
selection, model settings, threshold policy, or scientific promotion rules.

Raw/protected benchmark data and giant feature caches are intentionally
excluded from this compact evidence package.
EOF

(cd "$PACK"; find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
(cd "$OUT"; zip -qr "$ZIP" package)

echo "BIOFUSION700 EVIDENCE ZIP v1.2.1 READY"
echo "$ZIP"
sha256sum "$ZIP"
