#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

RES="$ROOT/results/attempt5_asymmetric_fusion_readiness_v1"
AUD="$ROOT/audits/attempt5_asymmetric_fusion_readiness_v1"
AUDJSON="$AUD/ATTEMPT5_ASYMFUSION_READINESS_AUDIT.json"

[[ -f "$AUDJSON" ]] || {
  echo "ERROR: readiness audit missing. Run code/72_attempt5_asymfusion_readiness_v1.py first." >&2
  exit 2
}

python - "$AUDJSON" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["status"]=="PASS"
assert d["scientific_result_created"] is False
assert d["new_model_training_performed"] is False
assert d["new_threshold_fitting_performed"] is False
assert d["protected_benchmark_accessed"] is False
assert d["selected_sequence_expert"]=="E2_150"
print("PACK PREFLIGHT: PASS")
print("Readiness:", d["readiness_status"])
print("Scientific result created: NO")
print("Protected benchmark: NOT ACCESSED")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_AsymmetricFusion_Readiness_Evidence_v1_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{code,audits,results,locks,source,t4_states,stage5a_candidates,environment,inventory}

# Current readiness code.
cp -a "$ROOT/code/72_attempt5_asymfusion_readiness_v1.py" "$OUT/code/"
cp -a "$ROOT/code/73_pack_attempt5_asymfusion_readiness_evidence_v1.sh" "$OUT/code/"

# Core audit/result outputs.
cp -a "$AUD"/. "$OUT/audits/"
cp -a "$RES"/. "$OUT/results/"

# Small authoritative locks/audits needed to independently understand provenance.
for rel in \
  "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json" \
  "audits/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json" \
  "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json" \
  "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json" \
  "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"; do
  [[ -f "$ROOT/$rel" ]] || { echo "ERROR missing $ROOT/$rel" >&2; exit 3; }
  mkdir -p "$OUT/$(dirname "$rel")"
  cp -a "$ROOT/$rel" "$OUT/$rel"
done

# Preserve the actual Stage5A1 scientific source if present. These are small and
# are essential if inner OOF must be reconstructed exactly.
for f in \
  39_stage5a_logic_selftest_v1.py \
  40_stage5a_sequence_env_gate_v1.py \
  41_stage5a_build_dev_manifest_v1.py \
  42_stage5a_cache_frozen_residues_v1.py \
  43_stage5a_lock_frozen_screen_v1.py \
  44_stage5a_frozen_screen_v1.py \
  47_stage5a_q1_tables_figures_v1.py \
  stage5a_common_v1.py; do
  if [[ -f "$ROOT/code/$f" ]]; then
    cp -a "$ROOT/code/$f" "$OUT/source/"
  fi
done

# Copy the 15 historical T4 development-only inner states and readable mirrors.
for seed in 101 202 303; do
  for fold in 1 2 3 4 5; do
    d="$ROOT/results/stage4b3c_tabpfn26_v1/checkpoints/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")"
    [[ -f "$d/T4_STATE.npz" ]] || { echo "ERROR missing $d/T4_STATE.npz" >&2; exit 4; }
    td="$OUT/t4_states/seed_$(printf '%04d' "$seed")/fold_$(printf '%02d' "$fold")"
    mkdir -p "$td"
    cp -a "$d/T4_STATE.npz" "$td/"
    [[ -f "$d/T4_STATE.json" ]] && cp -a "$d/T4_STATE.json" "$td/"
  done
done

# Copy only small Stage5A candidate inner artifacts listed by the readiness
# inventory. Never copy a filename that looks protected/heldout/external/test.
python - "$ROOT" "$RES/TABLE_STAGE5A1_INNER_ARTIFACT_INVENTORY.csv" "$OUT/stage5a_candidates" <<'PY'
import os,re,shutil,sys
from pathlib import Path
import pandas as pd

root=Path(sys.argv[1]); inv=Path(sys.argv[2]); dest=Path(sys.argv[3])
bad=re.compile(r'(test_pos\.fasta|test_neg\.fasta|protected|85[_x-]?85|heldout|external)',re.I)
df=pd.read_csv(inv)
copied=0
for rel in df.get("path", []):
    p=root/str(rel)
    if not p.is_file(): continue
    if bad.search(str(rel)): continue
    # Candidate inner states should be small. Hash/metadata in the audit are
    # enough for anything larger than 8 MiB.
    if p.stat().st_size > 8*1024*1024: continue
    q=dest/str(rel)
    q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,q)
    copied+=1
print("Stage5A small candidate artifacts copied:",copied)
PY

# Explicit safety scan of the assembled package. Generic word "test" in
# self-test code is allowed; actual protected benchmark artifact names are not.
if find "$OUT" -type f | grep -Eqi '(test_pos\.fasta|test_neg\.fasta|protected.*\.(fasta|csv|npy|npz)|85[_x-]?85.*\.(fasta|csv|npy|npz)|heldout.*\.(fasta|csv|npy|npz))'; then
  echo "ERROR: package contains a potentially protected benchmark artifact." >&2
  exit 5
fi

python - <<'PY' > "$OUT/environment/versions.txt"
import platform
print("python",platform.python_version())
for n in ["numpy","pandas","scipy","scikit-learn","torch","tabpfn"]:
    try:
        import importlib.metadata as md
        print(n,md.version(n))
    except Exception as e:
        print(n,"UNAVAILABLE",repr(e))
PY

cat > "$OUT/README.txt" <<'EOF'
BioB3P-Trust Attempt-5 asymmetric-fusion readiness evidence.

This package is deliberately PRE-FUSION.

It does not train a model, fit a threshold, choose a fusion weight, or access the
fixed 85+85 benchmark. Its purpose is to prove whether exact inner-OOF T4 and
E2_150 development predictions are preserved strongly enough to support a
leakage-safe learned fusion.

If the audit says READY_PRESERVED_INNER_OOF, a separate scientific fusion lock
can be written against those exact artifacts.

If it says NEEDS_MINIMAL_E2_150_INNER_OOF_RECONSTRUCTION, do not fit a fusion on
the outer OOF table. Instead use the included Stage5A1 source/state inventory to
reconstruct only the missing inner-OOF E2_150 predictions under the original
frozen Stage5A1 protocol.
EOF

# Manifest excludes itself.
(
  cd "$OUT"
  find . -type f ! -path './inventory/SHA256_PACKAGE_FILES.txt' -print0 \
    | sort -z | xargs -0 -r sha256sum
) > "$OUT/inventory/SHA256_PACKAGE_FILES.txt"

find "$OUT" -type f -printf '%s\t%p\n' | sort -n \
  > "$OUT/inventory/PACKAGE_FILE_SIZES.tsv"

(cd "$(dirname "$OUT")"; zip -qr "$ZIP" "$(basename "$OUT")")
unzip -tq "$ZIP" >/dev/null

echo
echo "================================================================================================"
echo "ATTEMPT5 ASYMMETRIC FUSION READINESS EVIDENCE ZIP: READY"
echo "================================================================================================"
echo "ZIP    : $ZIP"
echo "SHA256 : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Size   : $(du -h "$ZIP" | awk '{print $1}')"
echo
echo "Upload this ZIP before any learned fusion is locked or trained."
