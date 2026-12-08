#!/usr/bin/env bash
set -euo pipefail

ROOT="${BIOB3P_ROOT:-$HOME/BioB3P_Trust}"
cd "$ROOT"

LOCK="locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json"
INTEGRITY="audits/stage4b3d_t4_5seed_v1/STAGE4B3D_INTEGRITY_REPORT.json"
SELF="code/33_pack_stage4b3d_evidence.sh"

for f in "$LOCK" "$INTEGRITY" "$SELF"; do
  [[ -f "$f" ]] || { echo "ERROR: missing required file: $f" >&2; exit 1; }
done

# Refuse to package a partial/failing scientific stage, and verify this packer
# is still the exact file hashed into the execution lock.
python - "$LOCK" "$INTEGRITY" "$SELF" <<'PY'
import hashlib, json, pathlib, sys
lock_p, integrity_p, self_p = map(pathlib.Path, sys.argv[1:])
lock = json.loads(lock_p.read_text())
integ = json.loads(integrity_p.read_text())
if integ.get("status") != "PASS":
    raise SystemExit(f"ERROR: Stage 4B3D integrity status is {integ.get('status')!r}, not PASS")
if integ.get("protected_test_loaded") is not False:
    raise SystemExit("ERROR: integrity report does not prove protected_test_loaded=False")
if integ.get("observed_new_outer_records") != 10 or integ.get("combined_outer_records") != 25:
    raise SystemExit("ERROR: expected 10 new / 25 combined outer records before packaging")
if integ.get("observed_new_oof_records") != 14242 or integ.get("combined_oof_records") != 35605:
    raise SystemExit("ERROR: expected 14,242 new / 35,605 combined OOF records before packaging")

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()
rel = str(self_p)
expected = lock.get("artifact_sha256", {}).get(rel)
actual = sha(self_p)
if expected != actual:
    raise SystemExit(f"ERROR: packer changed after execution lock\nexpected={expected}\nactual  ={actual}")
print("Stage 4B3D integrity and packer-lock verification: PASS")
PY

TS="$(date +%Y%m%d_%H%M%S)"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/biob3p_stage4b3d_evidence.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

FILES=(
  "code/31_stage4b3d_lock_t4_5seed_v1.py"
  "code/32_stage4b3d_t4_5seed_confirm_v1.py"
  "code/33_pack_stage4b3d_evidence.sh"
  "locks/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_EXECUTION_LOCK_v1.0.json"
  "audits/stage4b3d_t4_5seed_v1/STAGE4B3D_LOCK_PREFLIGHT.json"
  "audits/stage4b3d_t4_5seed_v1/STAGE4B3D_INTEGRITY_REPORT.json"
  "audits/stage4b3d_t4_5seed_v1/SHA256SUMS.txt"
  "audits/stage4b3d_t4_5seed_v1/STAGE4B3D_FULL_CONSOLE.txt"
  "results/stage4b3d_t4_5seed_v1/STAGE4B3D_NEW_OUTER_METRICS.csv"
  "results/stage4b3d_t4_5seed_v1/STAGE4B3D_NEW_OOF_PREDICTIONS.csv"
  "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OUTER_METRICS.csv"
  "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_OOF_PREDICTIONS.csv"
  "results/stage4b3d_t4_5seed_v1/TABLE_STAGE4B3D_T4_5SEED_SUMMARY.csv"
  "results/stage4b3d_t4_5seed_v1/STAGE4B3D_T4_5SEED_POOLED_OOF_BY_SEED.csv"
  "results/stage4b3d_t4_5seed_v1/TABLE_STAGE4B3D_T4_5SEED_FEATURE_FREQUENCY.csv"
  "results/stage4b3d_t4_5seed_v1/STAGE4B3D_SUMMARY.json"
  "locks/stage4b3c_tabpfn_v1/STAGE4B3C_TABPFN_EXECUTION_LOCK_v1.0.json"
  "audits/stage4b3c_tabpfn26_v1/STAGE4B3C_INTEGRITY_REPORT.json"
  "results/stage4b3c_tabpfn26_v1/TABLE_STAGE4B3C_NESTED_SUMMARY.csv"
)

for f in "${FILES[@]}"; do
  [[ -f "$f" ]] || { echo "ERROR: missing evidence artifact: $f" >&2; exit 1; }
  mkdir -p "$STAGE/$(dirname "$f")"
  cp -p "$f" "$STAGE/$f"
done

# Evidence-level checksums over exactly what is included.
(
  cd "$STAGE"
  find . -type f ! -name 'EVIDENCE_MANIFEST_SHA256.txt' -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > EVIDENCE_MANIFEST_SHA256.txt
)

ZIP="$HOME/BioB3P_Stage4B3D_T4_5Seed_Evidence_${TS}.zip"
(
  cd "$STAGE"
  zip -q -r "$ZIP" .
)

# Verify archive integrity before reporting success.
unzip -tq "$ZIP" >/dev/null

echo "===================================================================================================="
echo "STAGE 4B3D EVIDENCE PACKAGE: PASS"
echo "===================================================================================================="
echo "ZIP     : $ZIP"
echo "SHA256  : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "FILES   : $(unzip -Z1 "$ZIP" | grep -v '/$' | wc -l)"
echo "NOTE    : raw Fusion2121 cache and TabPFN checkpoint are intentionally excluded; their hashes are locked."
echo "===================================================================================================="
