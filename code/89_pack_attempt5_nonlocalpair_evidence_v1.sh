#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="BioB3P_Attempt5_NonLocalPair_FinalGate_Evidence_v1_${STAMP}"
WORK="/tmp/${NAME}"
OUT="$HOME/${NAME}.zip"

LOCK="$ROOT/locks/attempt5_nonlocalpair_final_gate_v1/ATTEMPT5_NONLOCALPAIR_FINAL_GATE_LOCK_v1.0.json"
SCREEN="$ROOT/audits/attempt5_nonlocalpair_final_gate_v1/ATTEMPT5_NONLOCALPAIR_SCREEN_AUDIT.json"
CONFIRM="$ROOT/audits/attempt5_nonlocalpair_final_gate_v1/ATTEMPT5_NONLOCALPAIR_CONFIRM_AUDIT.json"
Q1="$ROOT/reports/attempt5_nonlocalpair_final_gate_v1/Q1_ASSET_MANIFEST.json"

[[ -f "$LOCK" ]] || { echo "ERROR: scientific lock missing"; exit 1; }
[[ -f "$SCREEN" ]] || { echo "ERROR: completed screen audit missing"; exit 1; }
[[ -f "$Q1" ]] || { echo "ERROR: Q1 assets missing; run script 88 after scientific closure"; exit 1; }

# If screen promoted a candidate, confirmation must exist before packaging.
python - "$SCREEN" "$CONFIRM" <<'PY'
import json,sys,os
s=json.load(open(sys.argv[1]))
winner=s.get("selected_confirmation_candidate")
if winner is not None and not os.path.isfile(sys.argv[2]):
    raise SystemExit("ERROR: screen promoted a candidate but confirmation audit is missing")
print("Scientific closure gate: PASS")
PY

rm -rf "$WORK"
mkdir -p "$WORK"

copy_tree_files () {
    local src="$1"
    local dst="$2"
    [[ -e "$src" ]] || return 0
    mkdir -p "$dst"
    if [[ -d "$src" ]]; then
        cp -a "$src"/. "$dst"/
    else
        cp -a "$src" "$dst"/
    fi
}

mkdir -p "$WORK/code" "$WORK/lock" "$WORK/cache_metadata" "$WORK/audits" \
         "$WORK/results" "$WORK/reports" "$WORK/parent_evidence" "$WORK/parent_sources" "$WORK/environment"

for f in \
    attempt5_nonlocalpair_common_v1.py \
    83_attempt5_build_nonlocalpair_cache_v1.py \
    84_attempt5_lock_nonlocalpair_gate_v1.py \
    85_attempt5_nonlocalpair_preflight_v1.py \
    86_attempt5_nonlocalpair_screen_v1.py \
    87_attempt5_nonlocalpair_confirm_v1.py \
    88_attempt5_nonlocalpair_q1_v1.py \
    89_pack_attempt5_nonlocalpair_evidence_v1.sh
do
    cp -a "$ROOT/code/$f" "$WORK/code/"
done


for f in \
    40_attempt5_lock_t4_target_prior_v1.py \
    41_attempt5_t4_target_prior_decision_audit_v1.py \
    63_attempt5_lock_biofusion700_v1_2.py \
    65_attempt5_biofusion700_matched_v1_2_1.py \
    attempt5_biofusion_common_v1_2.py
do
    cp -a "$ROOT/code/$f" "$WORK/parent_sources/"
done

cp -a "$LOCK" "$WORK/lock/"
cp -a "$ROOT/cache/attempt5_nonlocalpair_final_gate_v1/"*.json "$WORK/cache_metadata/"
copy_tree_files "$ROOT/audits/attempt5_nonlocalpair_final_gate_v1" "$WORK/audits"
copy_tree_files "$ROOT/results/attempt5_nonlocalpair_final_gate_v1" "$WORK/results"
copy_tree_files "$ROOT/reports/attempt5_nonlocalpair_final_gate_v1" "$WORK/reports"

# Include compact parent evidence that defines/reproduces G0/HIST without copying large caches.
cp -a "$ROOT/locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_LOCK_v1.2.json" "$WORK/parent_evidence/"
cp -a "$ROOT/audits/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json" "$WORK/parent_evidence/"
cp -a "$ROOT/locks/attempt5_biofusion700_v1_2/ATTEMPT5_BIOFUSION700_TECHNICAL_AMENDMENT_v1.2.1.json" "$WORK/parent_evidence/"
cp -a "$ROOT/audits/attempt5_biofusion700_v1_2/ATTEMPT5_TABPFN_ROW_ORDER_CANARY.json" "$WORK/parent_evidence/"
cp -a "$ROOT/locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json" "$WORK/parent_evidence/"
cp -a "$ROOT/audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json" "$WORK/parent_evidence/"

# Parent fold finals are small and make the matched-reference evidence self-contained.
mkdir -p "$WORK/parent_evidence/biofusion_folds"
find "$ROOT/results/attempt5_biofusion700_v1_2/checkpoints" -type f \
    \( -name 'FOLD_FINAL.json' -o -name 'FOLD_FINAL.npz' \) -print0 \
    | while IFS= read -r -d '' f; do
        rel="${f#"$ROOT/results/attempt5_biofusion700_v1_2/checkpoints/"}"
        mkdir -p "$WORK/parent_evidence/biofusion_folds/$(dirname "$rel")"
        cp -a "$f" "$WORK/parent_evidence/biofusion_folds/$rel"
      done

python - <<'PY' > "$WORK/environment/ENVIRONMENT.txt"
import platform, importlib.metadata as m
print("python", platform.python_version())
for x in ["numpy","pandas","scipy","scikit-learn","tabpfn","torch"]:
    try: print(x, m.version(x))
    except Exception: print(x, "MISSING")
try:
    import torch
    print("cuda", torch.version.cuda)
    print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
except Exception as e:
    print("torch_runtime_error", repr(e))
PY

cat > "$WORK/README.txt" <<'TXT'
BioB3P-Trust NonLocalPair final performance gate evidence.

Scientific branches:
  HIST = immutable historical T4+D1
  G0   = matched current-environment Fusion2121 -> MI700 -> TabPFN V2.6 reference
  G1   = Fusion2121 + CKSAAP(k=1,2,3) -> MI700 -> same TabPFN
  G2   = Fusion2121 + CKSAAP(k=1,2,3) + ASDC400 -> MI700 -> same TabPFN

The large deterministic descriptor .npy caches are intentionally omitted.
Their hashes and definitions are bound by the scientific lock and cache audit,
and they can be regenerated byte-for-byte by script 83.

Protected 85+85 benchmark artifacts are intentionally excluded.
TXT

# Safety check: no obvious protected-benchmark path/name may enter the package.
if find "$WORK" -type f | grep -Ei '85.?85|protected.?benchmark|protected.?test' >/dev/null; then
    echo "ERROR: protected-benchmark-like filename detected in evidence package"
    find "$WORK" -type f | grep -Ei '85.?85|protected.?benchmark|protected.?test' || true
    exit 1
fi

(
    cd "$WORK"
    find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
    find . -type f -printf '%s\t%P\n' | sort -n > PACKAGE_FILE_SIZES.tsv
)

rm -f "$OUT"
(
    cd "$(dirname "$WORK")"
    zip -qr "$OUT" "$(basename "$WORK")"
)

echo
echo "ATTEMPT5 NONLOCALPAIR FINAL GATE EVIDENCE ZIP: READY"
echo "ZIP    : $OUT"
echo "SHA256 : $(sha256sum "$OUT" | awk '{print $1}')"
echo "Size   : $(du -h "$OUT" | awk '{print $1}')"
echo "Files  : $(find "$WORK" -type f | wc -l)"
echo "Protected benchmark: NOT PACKAGED"
