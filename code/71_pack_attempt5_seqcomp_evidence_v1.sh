#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

RES="$ROOT/results/attempt5_sequence_complementarity_v1"
AUD="$ROOT/audits/attempt5_sequence_complementarity_v1"
REP="$ROOT/reports/attempt5_sequence_complementarity_v1"
LOCK="$ROOT/locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json"

for f in \
  "$RES/TABLE_SEQCOMP_PAIR_SUMMARY.csv" \
  "$RES/TABLE_SEQCOMP_BY_SEED.csv" \
  "$RES/TABLE_SEQCOMP_BY_FOLD.csv" \
  "$RES/SEQCOMP_ALIGNED_OOF.csv" \
  "$AUD/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json" \
  "$REP/Q1_ASSET_MANIFEST.csv" \
  "$LOCK"; do
  [[ -f "$f" ]] || { echo "ERROR missing $f"; exit 2; }
done

python - "$AUD/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json" <<'PY'
import json,sys
p=sys.argv[1]
d=json.load(open(p))
assert d["status"]=="PASS"
assert d["decision"]=="COMPLEMENTARITY_AUDIT_COMPLETE_NO_FUSION_PROMOTION"
assert d["protected_benchmark_accessed"] is False
assert d["new_model_training_performed"] is False
assert d["new_threshold_fitting_performed"] is False
print("PACK PREFLIGHT: PASS")
print("Decision:", d["decision"])
print("Protected benchmark: NOT ACCESSED")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_SequenceComplementarity_Evidence_v1_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{code,locks,results,audits,reports,environment}

for f in \
  68_attempt5_lock_seqcomp_v1.py \
  69_attempt5_seqcomp_audit_v1.py \
  70_attempt5_seqcomp_q1_v1.py \
  71_pack_attempt5_seqcomp_evidence_v1.sh; do
  cp -a "$ROOT/code/$f" "$OUT/code/"
done

cp -a "$LOCK" "$OUT/locks/"
cp -a "$RES"/. "$OUT/results/"
cp -a "$AUD"/. "$OUT/audits/"
cp -a "$REP"/. "$OUT/reports/"

python - <<'PY' > "$OUT/environment/versions.txt"
import platform
print("python",platform.python_version())
for name in ["numpy","pandas","scipy","sklearn"]:
    try:
        m=__import__(name)
        print(name,getattr(m,"__version__","NA"))
    except Exception as e:
        print(name,"UNAVAILABLE",repr(e))
PY

cat > "$OUT/README.txt" <<'EOF'
Attempt-5 T4+D1 × frozen-sequence complementarity evidence.

This stage performs zero new model training and zero new threshold fitting.
T4 uses the already-promoted D1 fold threshold. E2_150 and E2_650 keep their
already-selected immutable Stage5A1 thresholds.

Probability correlation is threshold-free. Hard-error rescue is policy-specific.
No fusion model is promoted by this audit. A future fusion experiment requires
a separate pre-result scientific lock.

The fixed public 85+85 benchmark is not accessed by this stage.
EOF

# Exclude SHA256SUMS.txt from its own manifest to avoid self-referential hash drift.
(
  cd "$OUT"
  find . -type f ! -name 'SHA256SUMS.txt' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)

(cd "$(dirname "$OUT")"; zip -qr "$ZIP" "$(basename "$OUT")")

echo "ATTEMPT5 SEQUENCE COMPLEMENTARITY EVIDENCE ZIP: READY"
echo "$ZIP"
sha256sum "$ZIP"
