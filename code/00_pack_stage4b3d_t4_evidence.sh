#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${1:-$HOME/BioB3P_Trust}"
[[ -d "$PROJECT_ROOT" ]] || { echo "ERROR: project root not found: $PROJECT_ROOT" >&2; exit 2; }
PROJECT_ROOT="$(cd "$PROJECT_ROOT" && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/BioB3P_Stage4B3D_T4_Evidence_${STAMP}"
PACK="$OUT/package"
ZIP="$OUT.zip"
mkdir -p "$PACK"/{selected_files,inventory,environment}

cat > "$PACK/README.txt" <<TXT
BioB3P-Trust Stage 4B3D / T4 five-seed evidence package
Created: $(date -Is)
Project root: $PROJECT_ROOT

Purpose: provide development-only T4 evidence for the target-prior decision audit.
Excluded intentionally: raw data, protected/heldout benchmark data, caches, model weights/checkpoints.
TXT

# Complete path/size inventory only (no contents copied here).
find "$PROJECT_ROOT" -type f -printf '%s\t%TY-%Tm-%TdT%TH:%TM:%TS\t%p\n' 2>/dev/null | sort -k3 \
  > "$PACK/inventory/all_project_files.tsv"

is_forbidden() {
  local s="${1,,}"
  [[ "$s" == *protected* || "$s" == *heldout* || "$s" == *holdout* ||
     "$s" == *85x85* || "$s" == *85_85* ||
     "$s" == *test_pos.fasta* || "$s" == *test_neg.fasta* ]]
}

is_relevant() {
  local s="${1,,}"
  [[ "$s" == *stage4b3d* || "$s" == *4b3d* || "$s" == *t4* ||
     "$s" == *fusion2121* || "$s" == *fusion700* || "$s" == *tabpfn* ||
     "$s" == *five_seed* || "$s" == *five-seed* || "$s" == *oof* ||
     "$s" == *feature_frequency* || "$s" == *paired* || "$s" == *manifest* ||
     "$s" == *lock* || "$s" == *integrity* || "$s" == *summary* ]]
}

allowed_ext() {
  local e="${1##*.}"; e="${e,,}"
  case "$e" in py|sh|json|csv|tsv|txt|md|log|yaml|yml|toml|ini|cfg|npz|tex) return 0;; *) return 1;; esac
}

copy_one() {
  local f="$1" rel="${1#$PROJECT_ROOT/}" d="$PACK/selected_files/${1#$PROJECT_ROOT/}"
  mkdir -p "$(dirname "$d")"
  cp -a "$f" "$d"
  echo "$rel" >> "$PACK/inventory/copied_files.txt"
}

: > "$PACK/inventory/copied_files.txt"
: > "$PACK/inventory/skipped_large_files.txt"

# Search only evidence/code namespaces. Never copy data/cache/model directories.
for dir in code results audits locks reports manifests configs documentation docs; do
  [[ -d "$PROJECT_ROOT/$dir" ]] || continue
  while IFS= read -r -d '' f; do
    b="$(basename "$f")"; sz="$(stat -c '%s' "$f")"
    is_forbidden "$b" && continue
    allowed_ext "$f" || continue

    if [[ "$dir" == code ]]; then
      low="${b,,}"
      [[ "$low" == *stage4* || "$low" == *4b3* || "$low" == *t4* || "$low" == *tabpfn* ||
         "$low" == *common* || "$low" == *metric* || "$low" == *threshold* || "$low" == *feature* ]] || continue
    else
      is_relevant "$b" || continue
    fi

    if (( sz > 104857600 )); then
      printf '%s\t%s\n' "$sz" "$f" >> "$PACK/inventory/skipped_large_files.txt"
      continue
    fi
    copy_one "$f"
  done < <(find "$PROJECT_ROOT/$dir" -type f -print0)
done

sort -u "$PACK/inventory/copied_files.txt" -o "$PACK/inventory/copied_files.txt"

{
  echo '===== OOF candidates ====='
  find "$PACK/selected_files" -type f \( -iname '*oof*.csv' -o -iname '*oof*.npz' \) -print | sort || true
  echo
  echo '===== Outer-fold / metric candidates ====='
  find "$PACK/selected_files" -type f \( -iname '*outer*.csv' -o -iname '*metric*.csv' -o -iname '*summary*.csv' -o -iname '*summary*.json' \) -print | sort || true
  echo
  echo '===== Lock candidates ====='
  find "$PACK/selected_files" -type f -iname '*lock*' -print | sort || true
  echo
  echo '===== Stage4/T4 code candidates ====='
  find "$PACK/selected_files/code" -type f 2>/dev/null | grep -Ei 'stage.?4|4b3d|t4|tabpfn' | sort || true
} > "$PACK/inventory/important_presence_check.txt"

(
  cd "$PACK/selected_files"
  find . -type f -print0 | sort -z | xargs -0 -r sha256sum
) > "$PACK/inventory/SHA256_SELECTED_FILES.txt"

{
  echo "created=$(date -Is)"
  echo "project_root=$PROJECT_ROOT"
  echo "conda_env=${CONDA_DEFAULT_ENV:-}"
  echo "CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-}"
  uname -a || true
} > "$PACK/environment/system.txt"
python --version > "$PACK/environment/python_version.txt" 2>&1 || true
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi > "$PACK/environment/nvidia_smi.txt" 2>&1 || true; fi

COUNT="$(find "$PACK/selected_files" -type f | wc -l)"
SIZE="$(du -sh "$PACK/selected_files" | awk '{print $1}')"
{
  echo "copied_file_count=$COUNT"
  echo "copied_payload_size=$SIZE"
  echo
  echo "If OOF files are missing, upload this ZIP anyway; all_project_files.tsv lets us locate the exact missing path without retraining."
} > "$PACK/PACK_SUMMARY.txt"

(cd "$OUT" && zip -qr "$ZIP" package)

echo
echo '============================================================'
echo 'STAGE 4B3D / T4 EVIDENCE ZIP READY'
echo '============================================================'
echo "$ZIP"
echo
sha256sum "$ZIP"
echo
echo "Files copied: $COUNT"
echo "Payload size: $SIZE"
echo
echo 'Upload this ZIP here.'
