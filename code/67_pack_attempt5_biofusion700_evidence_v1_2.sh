#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}";ROOT="$(cd "$ROOT" && pwd)";RES="$ROOT/results/attempt5_biofusion700_v1_2";AUD="$ROOT/audits/attempt5_biofusion700_v1_2";REP="$ROOT/reports/attempt5_biofusion700_v1_2";LOCK="$ROOT/locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json"
for p in "$RES/TABLE_BIOFUSION_PAIRED_OUTER.csv" "$AUD/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json" "$REP/Q1_ASSET_MANIFEST.csv" "$LOCK";do [[ -f "$p" ]]||{ echo "ERROR missing $p";exit 2;};done
python - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);s=json.loads((r/'audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json').read_text())
assert s.get('status')=='PASS' and s.get('fold_evaluations')==25 and s.get('seed_evaluations')==5
assert s.get('protected_benchmark_accessed') is False
print('PACK PREFLIGHT: PASS');print('Decision:',s.get('decision'))
PY
STAMP="$(date +%Y%m%d_%H%M%S)";OUT="$HOME/BioB3P_Attempt5_BioFusion700_Evidence_v1_2_${STAMP}";PACK="$OUT/package";ZIP="$OUT.zip";mkdir -p "$PACK"/{code,locks,results,audits,reports,inventory,environment}
for f in attempt5_biofusion_common_v1_2.py 63_attempt5_lock_biofusion700_v1_2.py 64_attempt5_tabpfn_row_order_canary_v1_2.py 65_attempt5_biofusion700_matched_v1_2.py 66_attempt5_biofusion700_q1_v1_2.py 67_pack_attempt5_biofusion700_evidence_v1_2.sh;do cp -a "$ROOT/code/$f" "$PACK/code/";done
cp -a "$LOCK" "$PACK/locks/";cp -a "$RES"/*.csv "$PACK/results/";cp -a "$AUD"/. "$PACK/audits/";cp -a "$REP"/. "$PACK/reports/"
find "$RES/checkpoints" -type f \( -name 'FOLD_FINAL.json' -o -name 'FOLD_FINAL.npz' \) -print0|while IFS= read -r -d '' f;do rel="${f#$RES/}";mkdir -p "$PACK/results/$(dirname "$rel")";cp -a "$f" "$PACK/results/$rel";done
find "$RES/checkpoints" -type f -printf '%s\t%p\n'|sort > "$PACK/inventory/CHECKPOINT_INVENTORY.tsv"
python - <<'PY' > "$PACK/environment/versions.txt"
import importlib.metadata as m,platform
print("python",platform.python_version())
for p in ["numpy","pandas","scipy","scikit-learn","torch","tabpfn"]:
 try:print(p,m.version(p))
 except:pass
PY
cat > "$PACK/README.txt" <<'EOF'
Attempt-5 BioFusion700 development-only evidence.
HIST = immutable historical T4+D1.
M0 = current-environment matched T4-style refit, not an exact TabPFN-7.1.1 reproduction.
M1 = BioCore13 + MI687(Fusion2121) = 700.
Raw/protected benchmark data and giant caches are intentionally excluded.
EOF
(cd "$PACK";find . -type f -print0|sort -z|xargs -0 sha256sum > SHA256SUMS.txt)
(cd "$OUT";zip -qr "$ZIP" package)
echo "BIOFUSION700 EVIDENCE ZIP READY";echo "$ZIP";sha256sum "$ZIP"
