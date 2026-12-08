#!/usr/bin/env bash
set -Eeuo pipefail

# BioB3P-Trust — Attempt-5 Phase 2 evidence packer v1.0.0
# Packages the COMPLETE BioView development evidence, publication tables/figures,
# immutable lock, code and final fold states. It deliberately excludes raw data,
# protected benchmark files, caches, model weights and per-channel resume states.

ROOT="${1:-$HOME/BioB3P_Trust}"
[[ -d "$ROOT" ]] || { echo "ERROR: project root not found: $ROOT" >&2; exit 2; }
ROOT="$(cd "$ROOT" && pwd)"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_BioView_Evidence_${STAMP}"
PACK="$OUT/package"
ZIP="$OUT.zip"
mkdir -p "$PACK"/{code,locks,results,audits,reports,environment,inventory}

RESULT="$ROOT/results/attempt5_bioview_expert_repr_v1"
AUDIT="$ROOT/audits/attempt5_bioview_expert_repr_v1"
REPORT="$ROOT/reports/attempt5_bioview_expert_repr_v1"
LOCK="$ROOT/locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"

for p in "$RESULT" "$AUDIT" "$REPORT"; do
  [[ -d "$p" ]] || { echo "ERROR: missing completed phase directory: $p" >&2; exit 3; }
done
[[ -f "$LOCK" ]] || { echo "ERROR: missing execution lock: $LOCK" >&2; exit 3; }

# Fail closed unless the phase is complete and the Q1 report has been generated.
python - "$ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1])
a=root/'audits/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_AUDIT_SUMMARY.json'
r=root/'reports/attempt5_bioview_expert_repr_v1/Q1_REPORT_MANIFEST.json'
l=root/'locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json'
if not a.is_file() or not r.is_file() or not l.is_file():
    raise SystemExit('ERROR: run the complete Phase-2 runner and Q1 reporting script before packaging.')
x=json.loads(a.read_text()); y=json.loads(r.read_text()); lock=json.loads(l.read_text())
if x.get('status')!='PASS' or x.get('fold_evaluations')!=25 or x.get('seed_evaluations')!=5:
    raise SystemExit('ERROR: Phase-2 is not a full 25-fold / 5-seed PASS.')
if x.get('protected_test_loaded') is not False or y.get('protected_test_loaded') is not False:
    raise SystemExit('ERROR: protected-test provenance guardrail failed.')
def sh(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for rel in ['code/50_attempt5_lock_bioview_expert_repr_v1.py','code/51_attempt5_bioview_expert_repr_v1.py','code/52_attempt5_bioview_q1_tables_figures_v1.py','code/53_pack_attempt5_bioview_evidence.sh']:
    p=root/rel
    if not p.is_file() or sh(p)!=lock.get('code_sha256',{}).get(rel):
        raise SystemExit(f'ERROR: code hash differs from immutable lock: {rel}')
print('PACK PREFLIGHT: PASS')
print('Decision:', x.get('decision'))
PY

cat > "$PACK/README.txt" <<EOF
BioB3P-Trust Attempt-5 Phase 2 — Cross-Fitted Biological-View Expert Representation
Created: $(date -Is)
Project root: $ROOT

This package contains development-only evidence for P0/P1/P2, the immutable
scientific/execution lock, aggregate tables, final fold states, and 600-dpi +
vector Q1 figures.

Intentionally excluded:
- raw source datasets
- protected 85+85 benchmark data
- feature/ESM caches
- pretrained/model checkpoint weights
- per-channel restart checkpoints (operational artifacts, not necessary for audit)

No packaged result is a protected-benchmark estimate.
EOF

# Exact code bytes used by the phase.
for f in \
  50_attempt5_lock_bioview_expert_repr_v1.py \
  51_attempt5_bioview_expert_repr_v1.py \
  52_attempt5_bioview_q1_tables_figures_v1.py \
  53_pack_attempt5_bioview_evidence.sh; do
  cp -a "$ROOT/code/$f" "$PACK/code/$f"
done

# Lock + audit + aggregate development results + complete report.
cp -a "$LOCK" "$PACK/locks/"
cp -a "$AUDIT"/. "$PACK/audits/"
cp -a "$REPORT"/. "$PACK/reports/"

# Copy aggregate result artifacts only.
find "$RESULT" -maxdepth 1 -type f -print0 | while IFS= read -r -d '' f; do
  cp -a "$f" "$PACK/results/"
done

# Copy the 25 final fold JSON/NPZ states, but never the per-channel checkpoint tree.
mkdir -p "$PACK/results/final_folds"
COUNT=0
for seed in 101 202 303 404 505; do
  for fold in 1 2 3 4 5; do
    src="$RESULT/checkpoints/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")"
    [[ -f "$src/FOLD_FINAL.json" && -f "$src/FOLD_FINAL.npz" ]] || {
      echo "ERROR: missing final fold evidence seed=$seed fold=$fold" >&2; exit 4;
    }
    dest="$PACK/results/final_folds/seed_$(printf '%04d' "$seed")_fold_$(printf '%02d' "$fold")"
    mkdir -p "$dest"
    cp -a "$src/FOLD_FINAL.json" "$dest/"
    cp -a "$src/FOLD_FINAL.npz" "$dest/"
    COUNT=$((COUNT+1))
  done
done
[[ "$COUNT" -eq 25 ]] || { echo "ERROR: expected 25 final fold bundles" >&2; exit 4; }

# Environment snapshot: context only, not a replacement for the immutable lock.
{
  echo "created=$(date -Is)"
  echo "project_root=$ROOT"
  echo "conda_env=${CONDA_DEFAULT_ENV:-}"
  echo "CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-}"
  uname -a || true
} > "$PACK/environment/system.txt"
python --version > "$PACK/environment/python_version.txt" 2>&1 || true
which python > "$PACK/environment/python_path.txt" 2>&1 || true
python - <<'PY' > "$PACK/environment/package_versions.txt" 2>&1 || true
mods=['numpy','pandas','sklearn','matplotlib','scipy']
import importlib
for name in mods:
    try:
        m=importlib.import_module(name)
        print(f"{name}\t{getattr(m,'__version__','UNKNOWN')}")
    except Exception as e:
        print(f"{name}\tIMPORT_ERROR\t{type(e).__name__}: {e}")
PY

# Package-level inventory and checksums.
(
  cd "$PACK"
  find . -type f ! -path './inventory/SHA256_PACKAGE_FILES.txt' -print0 | sort -z | xargs -0 -r sha256sum
) > "$PACK/inventory/SHA256_PACKAGE_FILES.txt"

find "$PACK" -type f -printf '%s\t%p\n' | sort -n > "$PACK/inventory/PACKAGE_FILE_SIZES.tsv"

# Explicitly scan filenames to catch accidental protected/test artifacts.
if find "$PACK" -type f | grep -Eqi '(test_pos\.fasta|test_neg\.fasta|protected.*(fasta|csv|npy|npz)|85[_x-]?85.*(fasta|csv|npy|npz))'; then
  echo "ERROR: package filename scan found a potentially protected benchmark artifact." >&2
  exit 5
fi

(
  cd "$OUT"
  zip -qr "$ZIP" package
)

# Integrity test the ZIP itself.
unzip -tq "$ZIP" >/dev/null

echo
echo "================================================================================================"
echo "ATTEMPT5 BIOVIEW EVIDENCE ZIP: READY"
echo "================================================================================================"
echo "Final fold bundles : 25/25"
echo "Protected benchmark: NOT PACKAGED"
echo "ZIP                : $ZIP"
echo "SHA256             : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Size               : $(du -h "$ZIP" | awk '{print $1}')"
echo
echo "Upload this ZIP for the independent Phase-2 audit."
