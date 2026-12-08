#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(cd "$ROOT" && pwd)"

RES="$ROOT/results/attempt5_asymmetric_fusion_readiness_v1"
AUD="$ROOT/audits/attempt5_asymmetric_fusion_readiness_v1"
AUDJSON="$AUD/ATTEMPT5_ASYMFUSION_READINESS_AUDIT.json"
INV="$RES/TABLE_STAGE5A1_INNER_ARTIFACT_INVENTORY.csv"

for f in \
  "$AUDJSON" \
  "$INV" \
  "$RES/TABLE_T4_INNER_STATE_VERIFICATION.csv" \
  "$RES/TABLE_E2_150_INNER_OOF_MAPPING.csv" \
  "$RES/TABLE_STAGE5A1_SOURCE_HITS.csv" \
  "$RES/STAGE5A1_SOURCE_REFERENCE_HITS.txt"; do
  [[ -f "$f" ]] || { echo "ERROR missing $f" >&2; exit 2; }
done

python - "$AUDJSON" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["status"]=="PASS"
assert d["readiness_status"]=="NEEDS_MINIMAL_E2_150_INNER_OOF_RECONSTRUCTION"
assert d["t4_inner_state_ready"] is True
assert d["e2_150_inner_oof_ready"] is False
assert d["selected_sequence_expert"]=="E2_150"
assert d["protected_benchmark_accessed"] is False
assert d["new_model_training_performed"] is False
print("COMPACT PACK PREFLIGHT: PASS")
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Attempt5_AsymFusion_Readiness_COMPACT_v1_${STAMP}"
ZIP="$OUT.zip"
mkdir -p "$OUT"/{code,audits,results,locks,stage5a_source,stage5a_selected_candidates,authoritative,inventory}

# Readiness outputs: small and sufficient to reconstruct the exact local inventory.
cp -a "$AUD"/. "$OUT/audits/"
cp -a "$RES"/. "$OUT/results/"

# Current scripts.
for f in \
  72_attempt5_asymfusion_readiness_v1.py \
  73_pack_attempt5_asymfusion_readiness_evidence_v1.sh; do
  [[ -f "$ROOT/code/$f" ]] && cp -a "$ROOT/code/$f" "$OUT/code/"
done
[[ -f "$ROOT/code/73b_pack_attempt5_asymfusion_readiness_compact_v1.sh" ]] && \
  cp -a "$ROOT/code/73b_pack_attempt5_asymfusion_readiness_compact_v1.sh" "$OUT/code/"

# Critical scientific source used to understand/reconstruct Stage5A1.
for f in \
  39_stage5a_logic_selftest_v1.py \
  40_stage5a_sequence_env_gate_v1.py \
  41_stage5a_build_dev_manifest_v1.py \
  42_stage5a_cache_frozen_residues_v1.py \
  43_stage5a_lock_frozen_screen_v1.py \
  44_stage5a_frozen_screen_v1.py \
  stage5a_common_v1.py; do
  [[ -f "$ROOT/code/$f" ]] && cp -a "$ROOT/code/$f" "$OUT/stage5a_source/"
done

# Small authoritative parent artifacts.
for rel in \
  "locks/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_LOCK_v1.0.json" \
  "audits/attempt5_sequence_complementarity_v1/ATTEMPT5_SEQUENCE_COMPLEMENTARITY_AUDIT_SUMMARY.json" \
  "locks/stage5a_sequence_peft_v1/STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json" \
  "cache/stage5a_sequence_peft_v1/DEV_MANIFEST.csv" \
  "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_SUMMARY.csv" \
  "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OUTER_METRICS.csv" \
  "results/stage5a_sequence_peft_v1/STAGE5A1_FROZEN_OOF_PREDICTIONS.csv" \
  "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json" \
  "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv" \
  "locks/attempt5_bioview_expert_repr_v1/ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json"; do
  [[ -f "$ROOT/$rel" ]] || continue
  q="$OUT/authoritative/$rel"
  mkdir -p "$(dirname "$q")"
  cp -a "$ROOT/$rel" "$q"
done

# Select only candidate files likely to help recover E2_150 inner OOF.
# IMPORTANT:
# - exclude E2_650
# - exclude generic outer-only/final-only checkpoint payloads
# - include CSV/JSON/NPZ candidates if inventory says they mention inner/E2_150
#   or expose probability/index schema
# - include .pt/.pth ONLY when the path itself identifies E2_150 and an inner
#   fold/task/checkpoint. These may contain the trained inner head needed to
#   regenerate probabilities without retraining.
python - "$ROOT" "$INV" "$OUT/stage5a_selected_candidates" <<'PY'
import json,re,shutil,sys
from pathlib import Path
import pandas as pd

root=Path(sys.argv[1]); inv=Path(sys.argv[2]); dest=Path(sys.argv[3])
df=pd.read_csv(inv)
bad=re.compile(r'(test_pos\.fasta|test_neg\.fasta|protected|85[_x-]?85|heldout|external)',re.I)

selected=[]
for r in df.to_dict("records"):
    rel=str(r.get("path",""))
    if not rel: continue
    low=rel.lower()
    if bad.search(rel): continue
    if "e2_650" in low or "e2650" in low: continue
    p=root/rel
    if not p.is_file(): continue

    suffix=p.suffix.lower()
    inner=bool(r.get("mentions_inner",False)) or ("inner" in low)
    e150=bool(r.get("mentions_e2_150",False)) or ("e2_150" in low) or ("e2150" in low.replace("_",""))
    hasprob=bool(r.get("has_probability_alias_in_schema",False))
    hasidx=bool(r.get("has_index_alias_in_schema",False))

    take=False
    reason=[]
    if suffix in {".csv",".json",".npz"} and (inner or (e150 and (hasprob or hasidx))):
        take=True; reason.append("structured_inner_or_e150_schema")
    elif suffix in {".pt",".pth"} and e150 and inner:
        take=True; reason.append("e2_150_inner_checkpoint")
    if not take:
        continue

    # Keep the compact diagnostic pack bounded. If a single relevant trained
    # checkpoint is large, record it rather than bloating the upload; the audit
    # already carries its local path/hash and we can request that exact file later.
    if p.stat().st_size > 24*1024*1024:
        selected.append({
            "path":rel,"bytes":p.stat().st_size,"copied":False,
            "reason":"relevant_but_over_24MiB; hash/path only"
        })
        continue

    q=dest/rel
    q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,q)
    selected.append({
        "path":rel,"bytes":p.stat().st_size,"copied":True,
        "reason":";".join(reason)
    })

pd.DataFrame(selected).to_csv(dest/"SELECTED_CANDIDATE_COPY_LOG.csv",index=False)
print("Relevant candidate records:",len(selected))
print("Copied candidate files:",sum(bool(x["copied"]) for x in selected))
print("Copied candidate bytes:",sum(int(x["bytes"]) for x in selected if x["copied"]))
PY

# T4 state bytes are not required in this compact diagnostic upload:
# readiness already verified all 15 against hashes frozen by the BioView lock,
# and the source contract proves the inner_oof/inner_done schema. Keep hashes/table.
cat > "$OUT/README.txt" <<'EOF'
Compact pre-fusion readiness evidence.

Purpose: inspect the exact Stage5A1 E2_150 inner-OOF/checkpoint schema without
uploading hundreds of irrelevant checkpoint files.

The original project files MUST NOT be deleted.

This compact diagnostic package intentionally omits the 15 T4_STATE.npz bytes
because the readiness audit already verified all 15 states against hashes bound
by the immutable BioView lock. It also omits unrelated E2_650 and outer/final
checkpoint payloads.

.pt/.pth files are included only when their path identifies both E2_150 and an
inner-fit context. Such files may be useful to regenerate held-out inner
probabilities without retraining, so they are not categorically discarded.

If a relevant candidate is >24 MiB, the package records its path/hash/size but
does not copy its bytes. That exact file can be requested later if needed.
EOF

# Safety scan.
if find "$OUT" -type f | grep -Eqi '(test_pos\.fasta|test_neg\.fasta|protected.*\.(fasta|csv|npy|npz)|85[_x-]?85.*\.(fasta|csv|npy|npz)|heldout.*\.(fasta|csv|npy|npz))'; then
  echo "ERROR: compact package contains a potentially protected benchmark artifact" >&2
  exit 5
fi

(
  cd "$OUT"
  find . -type f ! -path './inventory/SHA256_PACKAGE_FILES.txt' -print0 \
    | sort -z | xargs -0 -r sha256sum
) > "$OUT/inventory/SHA256_PACKAGE_FILES.txt"

find "$OUT" -type f -printf '%s\t%p\n' | sort -n > "$OUT/inventory/PACKAGE_FILE_SIZES.tsv"

(cd "$(dirname "$OUT")"; zip -qr "$ZIP" "$(basename "$OUT")")
unzip -tq "$ZIP" >/dev/null

echo
echo "================================================================================================"
echo "ATTEMPT5 ASYMMETRIC FUSION READINESS COMPACT ZIP: READY"
echo "================================================================================================"
echo "ZIP    : $ZIP"
echo "SHA256 : $(sha256sum "$ZIP" | awk '{print $1}')"
echo "Size   : $(du -h "$ZIP" | awk '{print $1}')"
echo
echo "Upload this compact ZIP first. Keep the 212M full archive locally."
