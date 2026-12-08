#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

AUD="$ROOT/audits/attempt5_bioview_closure_v1_1"
REP="$ROOT/reports/attempt5_bioview_closure_v1_1"
CLOSURE="$AUD/ATTEMPT5_BIOVIEW_CLOSURE_v1.1.json"

[[ -f "$CLOSURE" ]] || {
  echo "ERROR: run 60_attempt5_close_bioview_v1_1.py first" >&2
  exit 2
}

python - "$CLOSURE" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
o=json.loads(p.read_text())
if o.get("status")!="CLOSED_NOT_PROMOTED":
    raise SystemExit("ERROR: closure status is not CLOSED_NOT_PROMOTED")
if o.get("promotion_gate_mathematically_reachable") is not False:
    raise SystemExit("ERROR: promotion gate is not proven unreachable")
if o.get("scientific_lock",{}).get("self_integrity_pass") is not True:
    raise SystemExit("ERROR: scientific-lock self-integrity did not PASS")
if o.get("protected_benchmark_used_for_model_selection") is not False:
    raise SystemExit("ERROR: protected-benchmark guardrail failed")
print("CLOSURE PACK PREFLIGHT: PASS")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_BioView_Closure_v1_1_${STAMP}"
PACK="$OUT/package"
ZIP="$OUT.zip"

mkdir -p "$PACK"/{code,locks,audits,reports,results,inventory}

cp -a "$ROOT/code/60_attempt5_close_bioview_v1_1.py" "$PACK/code/"
cp -a "$ROOT/code/61_pack_attempt5_bioview_closure_v1_1.sh" "$PACK/code/"
cp -a "$ROOT/code/51_attempt5_bioview_expert_repr_v1.py" "$PACK/code/"

cp -a "$ROOT/locks/attempt5_bioview_expert_repr_v1"/. "$PACK/locks/"
cp -a "$AUD"/. "$PACK/audits/"
cp -a "$REP"/. "$PACK/reports/"

find "$ROOT/results/attempt5_bioview_expert_repr_v1" -type f \
  \( -name 'FOLD_FINAL.json' -o -name 'FOLD_FINAL.npz' \) -print0 |
while IFS= read -r -d '' f; do
  rel="${f#$ROOT/results/attempt5_bioview_expert_repr_v1/}"
  mkdir -p "$PACK/results/$(dirname "$rel")"
  cp -a "$f" "$PACK/results/$rel"
done

find "$ROOT/results/attempt5_bioview_expert_repr_v1" -type f \
  -printf '%s\t%p\n' | sort > "$PACK/inventory/PHASE2_CHECKPOINT_INVENTORY.tsv"

(
  cd "$PACK"
  find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)

(cd "$OUT" && zip -qr "$ZIP" package)

echo "BIOVIEW CLOSURE v1.1 ZIP READY"
echo "$ZIP"
sha256sum "$ZIP"
