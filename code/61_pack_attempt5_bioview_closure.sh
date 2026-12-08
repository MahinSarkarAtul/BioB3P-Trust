#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"; ROOT="$(cd "$ROOT" && pwd)"
AUD="$ROOT/audits/attempt5_bioview_closure_v1"; REP="$ROOT/reports/attempt5_bioview_closure_v1"
[[ -f "$AUD/ATTEMPT5_BIOVIEW_CLOSURE.json" ]] || { echo "ERROR: run script 60 first"; exit 2; }
STAMP="$(date +%Y%m%d_%H%M%S)"; OUT="$HOME/BioB3P_Attempt5_BioView_Closure_${STAMP}"; PACK="$OUT/package"; ZIP="$OUT.zip"
mkdir -p "$PACK"/{code,locks,audits,reports,results,inventory}
for f in 60_attempt5_close_bioview_v1.py 61_pack_attempt5_bioview_closure.sh 51_attempt5_bioview_expert_repr_v1.py; do [[ -f "$ROOT/code/$f" ]] && cp -a "$ROOT/code/$f" "$PACK/code/"; done
cp -a "$ROOT/locks/attempt5_bioview_expert_repr_v1"/. "$PACK/locks/"
cp -a "$AUD"/. "$PACK/audits/"; cp -a "$REP"/. "$PACK/reports/"
find "$ROOT/results/attempt5_bioview_expert_repr_v1" -type f \( -name 'FOLD_FINAL.json' -o -name 'FOLD_FINAL.npz' \) -print0 | while IFS= read -r -d '' f; do rel="${f#$ROOT/results/attempt5_bioview_expert_repr_v1/}"; mkdir -p "$PACK/results/$(dirname "$rel")"; cp -a "$f" "$PACK/results/$rel"; done
find "$ROOT/results/attempt5_bioview_expert_repr_v1" -type f -printf '%s\t%p\n'|sort > "$PACK/inventory/PHASE2_CHECKPOINT_INVENTORY.tsv"
(cd "$PACK"; find . -type f -print0|sort -z|xargs -0 sha256sum > SHA256SUMS.txt)
(cd "$OUT"; zip -qr "$ZIP" package)
echo "BIOVIEW CLOSURE ZIP READY";echo "$ZIP";sha256sum "$ZIP"
