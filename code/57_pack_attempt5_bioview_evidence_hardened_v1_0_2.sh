#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
[[ -d "$ROOT" ]] || { echo "ERROR: project root not found: $ROOT" >&2; exit 2; }
ROOT="$(cd "$ROOT" && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_BioView_Evidence_Hardened_v1_0_2_${STAMP}"
PACK="$OUT/package"
ZIP="$OUT.zip"
mkdir -p "$PACK"/{code,locks,results,audits,reports,environment,inventory}

RESULT="$ROOT/results/attempt5_bioview_expert_repr_v1"
AUDIT="$ROOT/audits/attempt5_bioview_expert_repr_v1"
REPORT="$ROOT/reports/attempt5_bioview_expert_repr_v1"
SLOCK="$ROOT/locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"
H101="$ROOT/locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.1.json"
H102="$ROOT/locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json"

for p in "$RESULT" "$AUDIT" "$REPORT"; do
  [[ -d "$p" ]] || { echo "ERROR: missing completed phase directory: $p" >&2; exit 3; }
done
for p in "$SLOCK" "$H101" "$H102"; do [[ -f "$p" ]] || { echo "ERROR: missing lock: $p" >&2; exit 3; }; done

python - "$ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1])
A=root/'audits/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_AUDIT_SUMMARY.json'
R=root/'reports/attempt5_bioview_expert_repr_v1/Q1_REPORT_MANIFEST.json'
S=root/'locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json'
H1=root/'locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.1.json'
H2=root/'locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json'
for p in [A,R,S,H1,H2]:
    if not p.is_file(): raise SystemExit(f'ERROR: missing required evidence: {p}')
def sh(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()
def checked(p):
    o=json.loads(p.read_text()); b=dict(o); st=b.pop('lock_payload_sha256',None)
    if st!=canon(b): raise SystemExit(f'ERROR: lock self-hash invalid: {p}')
    return o
s=checked(S); h1=checked(H1); h2=checked(H2)
if h1.get('parent_scientific_lock_sha256')!=sh(S): raise SystemExit('ERROR: v1.0.1 parent mismatch')
if h2.get('parent_scientific_lock_sha256')!=sh(S): raise SystemExit('ERROR: v1.0.2 scientific parent mismatch')
if h2.get('parent_v101_hardening_lock_sha256')!=sh(H1): raise SystemExit('ERROR: v1.0.2 maintenance genealogy mismatch')
if h2.get('scientific_design_changed') is not False: raise SystemExit('ERROR: v1.0.2 does not certify scientific invariance')
x=json.loads(A.read_text()); y=json.loads(R.read_text())
if x.get('status')!='PASS' or x.get('fold_evaluations')!=25 or x.get('seed_evaluations')!=5:
    raise SystemExit('ERROR: Phase-2 is not a complete 25-fold / 5-seed PASS.')
if x.get('protected_test_loaded') is not False or y.get('protected_test_loaded') is not False:
    raise SystemExit('ERROR: protected-test provenance guardrail failed.')
if x.get('technical_hardening_lock_sha256')!=sh(H2):
    raise SystemExit('ERROR: final audit summary is not bound to v1.0.2 hardening lock.')
# Original non-runner scientific files remain byte-identical to the pre-result lock.
for rel in ['code/50_attempt5_lock_bioview_expert_repr_v1.py','code/52_attempt5_bioview_q1_tables_figures_v1.py','code/53_pack_attempt5_bioview_evidence.sh']:
    p=root/rel
    if not p.is_file() or sh(p)!=s.get('code_sha256',{}).get(rel): raise SystemExit(f'ERROR: original scientific code changed: {rel}')
for rel_key, sha_key in [('original_runner_backup','original_runner_sha256'),('v101_runner_backup','v101_runner_sha256')]:
    p=root/h2[rel_key]
    if not p.is_file() or sh(p)!=h2[sha_key]: raise SystemExit(f'ERROR: maintenance backup mismatch: {rel_key}')
runner=root/'code/51_attempt5_bioview_expert_repr_v1.py'
if sh(runner)!=h2.get('hardened_runner_sha256'): raise SystemExit('ERROR: current v1.0.2 runner hash mismatch')
for key in ['hardening_lock_script','hardened_packer_script']:
    p=root/h2[key]
    if not p.is_file() or sh(p)!=h2.get(key+'_sha256'): raise SystemExit(f'ERROR: v1.0.2 maintenance code hash mismatch: {key}')
print('HARDENED v1.0.2 PACK PREFLIGHT: PASS')
print('Decision:', x.get('decision'))
print('Runner revision:', x.get('runner_revision'))
print('Convergence events:', x.get('technical_convergence_event_count'))
PY

cat > "$PACK/README.txt" <<README
BioB3P-Trust Attempt-5 Phase 2 — Cross-Fitted Biological-View Expert Representation
Technical runner hardening revision: 1.0.2-saga-warm-continuation
Created: $(date -Is)
Project root: $ROOT

Scientific design remains the original pre-result v1.0.0 lock.
Maintenance genealogy:
  v1.0.0: fail closed at SAGA max_iter=20000.
  v1.0.1: deterministic cold retries at larger max_iter ceilings.
  v1.0.2: after v1.0.1 also failed at seed 505/fold 2, continue the already-fitted
          warned SAGA state with warm_start while preserving the exact same
          elastic-net logistic objective, solver, C, l1_ratio, class weights,
          StandardScaler, tol=1e-5, splits, features, thresholds and promotion rule.

A warned/nonconverged fit is never accepted. v1.0.2 still fails closed unless a
continuation fit completes without ConvergenceWarning at the original tolerance.
No protected benchmark data are packaged or used by this phase.
README

for f in \
  50_attempt5_lock_bioview_expert_repr_v1.py \
  51_attempt5_bioview_expert_repr_v1.py \
  52_attempt5_bioview_q1_tables_figures_v1.py \
  53_pack_attempt5_bioview_evidence.sh \
  54_attempt5_bioview_convergence_hardening_lock_v1.py \
  55_pack_attempt5_bioview_evidence_hardened.sh \
  56_attempt5_bioview_convergence_hardening_lock_v1_0_2.py \
  57_pack_attempt5_bioview_evidence_hardened_v1_0_2.sh; do
  [[ -f "$ROOT/code/$f" ]] && cp -a "$ROOT/code/$f" "$PACK/code/$f"
done

python - "$ROOT" "$PACK" <<'PY'
import json, shutil, sys
from pathlib import Path
root=Path(sys.argv[1]); pack=Path(sys.argv[2])
h=json.loads((root/'locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json').read_text())
for key in ['original_runner_backup','v101_runner_backup']:
    p=root/h[key]
    shutil.copy2(p, pack/'code'/p.name)
PY

cp -a "$SLOCK" "$PACK/locks/"
cp -a "$H101" "$PACK/locks/"
cp -a "$H102" "$PACK/locks/"
cp -a "$AUDIT"/. "$PACK/audits/"
cp -a "$REPORT"/. "$PACK/reports/"
find "$RESULT" -maxdepth 1 -type f -print0 | while IFS= read -r -d '' f; do cp -a "$f" "$PACK/results/"; done

mkdir -p "$PACK/results/final_folds"
COUNT=0
for seed in 101 202 303 404 505; do
  for fold in 1 2 3 4 5; do
    src="$RESULT/checkpoints/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")"
    [[ -f "$src/FOLD_FINAL.json" && -f "$src/FOLD_FINAL.npz" ]] || { echo "ERROR: missing final fold evidence seed=$seed fold=$fold" >&2; exit 4; }
    dest="$PACK/results/final_folds/seed_$(printf '%04d' "$seed")_fold_$(printf '%02d' "$fold")"
    mkdir -p "$dest"; cp -a "$src/FOLD_FINAL.json" "$dest/"; cp -a "$src/FOLD_FINAL.npz" "$dest/"; COUNT=$((COUNT+1))
  done
done
[[ "$COUNT" -eq 25 ]] || { echo "ERROR: expected 25 final fold bundles" >&2; exit 4; }

{
  echo "created=$(date -Is)"; echo "project_root=$ROOT"; echo "conda_env=${CONDA_DEFAULT_ENV:-}"; echo "CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-}"; uname -a || true
} > "$PACK/environment/system.txt"
python --version > "$PACK/environment/python_version.txt" 2>&1 || true
which python > "$PACK/environment/python_path.txt" 2>&1 || true
python - <<'PY' > "$PACK/environment/package_versions.txt" 2>&1 || true
mods=['numpy','pandas','sklearn','matplotlib','scipy']
import importlib
for name in mods:
    try:
        m=importlib.import_module(name); print(f"{name}\t{getattr(m,'__version__','UNKNOWN')}")
    except Exception as e: print(f"{name}\tIMPORT_ERROR\t{type(e).__name__}: {e}")
PY

(cd "$PACK" && find . -type f ! -path './inventory/SHA256_PACKAGE_FILES.txt' -print0 | sort -z | xargs -0 -r sha256sum) > "$PACK/inventory/SHA256_PACKAGE_FILES.txt"
find "$PACK" -type f -printf '%s\t%p\n' | sort -n > "$PACK/inventory/PACKAGE_FILE_SIZES.tsv"
if find "$PACK" -type f | grep -Eqi '(test_pos\.fasta|test_neg\.fasta|protected.*(fasta|csv|npy|npz)|85[_x-]?85.*(fasta|csv|npy|npz))'; then echo "ERROR: protected-like artifact in package" >&2; exit 5; fi
(cd "$OUT" && zip -qr "$ZIP" package)
unzip -tq "$ZIP" >/dev/null

echo
echo "================================================================================================"
echo "ATTEMPT5 BIOVIEW HARDENED v1.0.2 EVIDENCE ZIP: READY"
echo "================================================================================================"
echo "Final fold bundles : 25/25"
echo "Scientific lock     : ORIGINAL / IMMUTABLE"
echo "Technical hardening : DOCUMENTED v1.0.1 + v1.0.2"
echo "Protected benchmark : NOT PACKAGED"
echo "ZIP                 : $ZIP"
echo "SHA256              : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Size                : $(du -h "$ZIP" | awk '{print $1}')"
