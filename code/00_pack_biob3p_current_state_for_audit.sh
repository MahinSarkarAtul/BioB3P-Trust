#!/usr/bin/env bash
set -Eeuo pipefail

# BioB3P-Trust complete current-state audit packer
# Usage:
#   bash 00_pack_biob3p_current_state_for_audit.sh
# or
#   bash 00_pack_biob3p_current_state_for_audit.sh /path/to/BioB3P_Trust
#
# This intentionally DOES NOT copy raw/protected-test data or giant caches/model weights.
# It does collect code, locks, configs, audits, manifests, lightweight result artifacts,
# environment information, project trees, and metadata/hash inventories.

PROJECT_ROOT="${1:-$HOME/BioB3P_Trust}"

if [[ ! -d "$PROJECT_ROOT" ]]; then
  echo "ERROR: project root not found: $PROJECT_ROOT" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$PROJECT_ROOT" && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_BASE="${HOME}/BioB3P_Trust_Current_State_Audit_${STAMP}"
PACK_DIR="${OUT_BASE}/BioB3P_Trust_Audit"
ZIP_PATH="${OUT_BASE}.zip"

mkdir -p "$PACK_DIR"/{snapshot,inventory,environment,selected_files}

echo "============================================================"
echo "BioB3P-Trust complete current-state audit pack"
echo "Project : $PROJECT_ROOT"
echo "Output  : $ZIP_PATH"
echo "============================================================"

# ---------------------------------------------------------------------------
# 1) Readme / scope
# ---------------------------------------------------------------------------
cat > "$PACK_DIR/README_AUDIT_SCOPE.txt" <<'EOF'
BIOB3P-TRUST CURRENT-STATE AUDIT PACKAGE

Purpose
-------
Give the reviewer the current code, locks, audits, manifests, lightweight results,
and runtime/environment evidence needed to understand the project before any
Attempt-5 code is written.

Scientific safety
-----------------
This package intentionally DOES NOT copy:
- protected 85+85 test data;
- raw source datasets;
- giant sequence/feature caches;
- local Hugging Face model weights/checkpoints;
- large training checkpoints.

Instead, it records project trees, file sizes, and selected hash inventories so
those assets can be verified without exposing the protected set to development.

Important
---------
Do not delete or overwrite the existing Attempt-4 project after creating this pack.
This pack is read-only evidence for audit and transition planning.
EOF

# ---------------------------------------------------------------------------
# 2) Project structure / filesystem inventory
# ---------------------------------------------------------------------------
{
  echo "PROJECT_ROOT=$PROJECT_ROOT"
  echo "CREATED=$(date -Is)"
  echo
  echo "===== TOP LEVEL ====="
  find "$PROJECT_ROOT" -maxdepth 1 -mindepth 1 -printf '%y\t%s\t%p\n' | sort
  echo
  echo "===== DIRECTORY TREE (depth <= 4) ====="
  find "$PROJECT_ROOT" -maxdepth 4 -type d -printf '%p\n' | sort
} > "$PACK_DIR/inventory/project_structure.txt"

# Full metadata listing, but no file contents.
find "$PROJECT_ROOT" \
  -path "$PROJECT_ROOT/.git" -prune -o \
  -path "$PROJECT_ROOT/.git/*" -prune -o \
  -type f -printf '%s\t%TY-%Tm-%TdT%TH:%TM:%TS\t%p\n' \
  | sort -n > "$PACK_DIR/inventory/all_files_size_time.tsv"

# Large-file inventory.
awk -F'\t' '$1 >= 52428800 {print}' \
  "$PACK_DIR/inventory/all_files_size_time.tsv" \
  > "$PACK_DIR/inventory/files_ge_50MiB.tsv" || true

# ---------------------------------------------------------------------------
# 3) Copy code and lightweight scientific evidence.
# ---------------------------------------------------------------------------
copy_tree_if_exists() {
  local rel="$1"
  if [[ -d "$PROJECT_ROOT/$rel" ]]; then
    mkdir -p "$PACK_DIR/selected_files/$rel"
    # Preserve only ordinary evidence/code files. Avoid giant binary assets.
    while IFS= read -r -d '' f; do
      local size ext base lower
      size="$(stat -c '%s' "$f")"
      base="$(basename "$f")"
      lower="${base,,}"
      ext="${base##*.}"

      # Never package an obvious protected/test DATA artifact.
      # Code/docs may contain the word "protected"; those are safe and useful.
      case "$rel" in
        data*|cache*)
          if [[ "$lower" == *protected* || "$lower" == *heldout* || "$lower" == *holdout* || "$lower" == *85x85* || "$lower" == *85_85* ]]; then
            continue
          fi
          ;;
      esac

      # Keep lightweight text/tabular/NPZ evidence only.
      case "${ext,,}" in
        py|sh|md|txt|json|yaml|yml|toml|ini|cfg|csv|tsv|log|tex|npz)
          if (( size <= 52428800 )); then
            dest="$PACK_DIR/selected_files/${f#$PROJECT_ROOT/}"
            mkdir -p "$(dirname "$dest")"
            cp -a "$f" "$dest"
          fi
          ;;
      esac
    done < <(find "$PROJECT_ROOT/$rel" -type f -print0)
  fi
}

# The key development/evidence namespaces.
for rel in code configs locks audits manifests results reports documentation docs; do
  copy_tree_if_exists "$rel"
done

# Include the development manifest if it is present under cache, but do not copy other caches.
while IFS= read -r -d '' f; do
  base="$(basename "$f")"
  lower="${base,,}"
  if [[ "$lower" == "dev_manifest.csv" || "$lower" == *development*manifest*.csv ]]; then
    # Reject anything whose filename itself looks protected.
    if [[ "$lower" != *protected* && "$lower" != *heldout* && "$lower" != *holdout* ]]; then
      dest="$PACK_DIR/selected_files/${f#$PROJECT_ROOT/}"
      mkdir -p "$(dirname "$dest")"
      cp -a "$f" "$dest"
    fi
  fi
done < <(find "$PROJECT_ROOT/cache" -type f -print0 2>/dev/null || true)

# ---------------------------------------------------------------------------
# 4) Hash the files we actually copied.
# ---------------------------------------------------------------------------
(
  cd "$PACK_DIR/selected_files"
  find . -type f -print0 | sort -z | xargs -0 -r sha256sum
) > "$PACK_DIR/inventory/SHA256_SELECTED_FILES.txt"

# Hash small/medium project metadata files in-place without copying raw/caches.
# This gives provenance for important code/lock/audit/result files.
: > "$PACK_DIR/inventory/SHA256_PROJECT_EVIDENCE.txt"
for rel in code configs locks audits manifests results; do
  if [[ -d "$PROJECT_ROOT/$rel" ]]; then
    while IFS= read -r -d '' f; do
      size="$(stat -c '%s' "$f")"
      if (( size <= 262144000 )); then
        sha256sum "$f" >> "$PACK_DIR/inventory/SHA256_PROJECT_EVIDENCE.txt"
      fi
    done < <(find "$PROJECT_ROOT/$rel" -type f -print0)
  fi
done

# Cache/data inventory only: filenames + sizes. No protected/raw contents copied.
for rel in cache data; do
  if [[ -d "$PROJECT_ROOT/$rel" ]]; then
    find "$PROJECT_ROOT/$rel" -type f \
      -printf '%s\t%TY-%Tm-%TdT%TH:%TM:%TS\t%p\n' \
      | sort -n > "$PACK_DIR/inventory/${rel}_files_metadata.tsv"
  fi
done

# Explicitly record known Stage5A cache/lock/result evidence if present.
{
  echo "===== STAGE 5A RELEVANT PATHS ====="
  find "$PROJECT_ROOT" -type f \( \
      -iname '*STAGE5A1*' -o \
      -iname '*stage5a_common*' -o \
      -iname '*stage5a*frozen*' -o \
      -iname '*residue*' -o \
      -iname '*DEV_MANIFEST*' \
    \) -printf '%s\t%p\n' 2>/dev/null | sort -k2
} > "$PACK_DIR/inventory/stage5a_relevant_paths.tsv"

{
  echo "===== T4 / FUSION / TABPFN RELEVANT PATHS ====="
  find "$PROJECT_ROOT" -type f \( \
      -iname '*T4*' -o \
      -iname '*fusion700*' -o \
      -iname '*fusion2121*' -o \
      -iname '*tabpfn*' -o \
      -iname '*stage4b3*' \
    \) -printf '%s\t%p\n' 2>/dev/null | sort -k2
} > "$PACK_DIR/inventory/t4_relevant_paths.tsv"

# ---------------------------------------------------------------------------
# 5) Git status/history if applicable.
# ---------------------------------------------------------------------------
if [[ -d "$PROJECT_ROOT/.git" ]]; then
  (
    cd "$PROJECT_ROOT"
    git status --short
  ) > "$PACK_DIR/snapshot/git_status_short.txt" 2>&1 || true
  (
    cd "$PROJECT_ROOT"
    git log --oneline --decorate -n 50
  ) > "$PACK_DIR/snapshot/git_log_last50.txt" 2>&1 || true
  (
    cd "$PROJECT_ROOT"
    git rev-parse HEAD
  ) > "$PACK_DIR/snapshot/git_head.txt" 2>&1 || true
fi

# ---------------------------------------------------------------------------
# 6) Environment/runtime evidence.
# ---------------------------------------------------------------------------
{
  echo "DATE=$(date -Is)"
  echo "HOST=$(hostname)"
  echo "USER=$(id -un)"
  echo "PWD=$(pwd)"
  echo "PROJECT_ROOT=$PROJECT_ROOT"
  echo "SHELL=${SHELL:-}"
  echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-}"
  echo "CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-}"
  echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}"
  echo
  uname -a || true
} > "$PACK_DIR/environment/system.txt"

python --version > "$PACK_DIR/environment/python_version.txt" 2>&1 || true
which python > "$PACK_DIR/environment/python_path.txt" 2>&1 || true
pip freeze > "$PACK_DIR/environment/pip_freeze.txt" 2>&1 || true

if command -v conda >/dev/null 2>&1; then
  conda info > "$PACK_DIR/environment/conda_info.txt" 2>&1 || true
  conda list > "$PACK_DIR/environment/conda_list.txt" 2>&1 || true
  conda env export --no-builds > "$PACK_DIR/environment/conda_env_no_builds.yml" 2>&1 || true
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi > "$PACK_DIR/environment/nvidia_smi.txt" 2>&1 || true
fi

python - <<'PY' > "$PACK_DIR/environment/python_ml_stack.txt" 2>&1 || true
mods = [
    "torch", "numpy", "scipy", "pandas", "sklearn",
    "transformers", "tokenizers", "peft", "accelerate", "tabpfn"
]
import importlib
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"{m}\t{getattr(mod, '__version__', 'UNKNOWN')}")
    except Exception as e:
        print(f"{m}\tIMPORT_ERROR\t{type(e).__name__}: {e}")
try:
    import torch
    print(f"torch_cuda_available\t{torch.cuda.is_available()}")
    print(f"torch_cuda_version\t{torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"gpu_name\t{torch.cuda.get_device_name(0)}")
        print(f"bf16_supported\t{torch.cuda.is_bf16_supported()}")
except Exception:
    pass
PY

# ---------------------------------------------------------------------------
# 7) Protected-test safety report.
# ---------------------------------------------------------------------------
{
  echo "The package does not copy raw data or explicit protected/heldout data artifacts."
  echo
  echo "Potential protected/heldout paths found in project (METADATA ONLY):"
  find "$PROJECT_ROOT" -type f \( \
      -iname '*protected*' -o \
      -iname '*heldout*' -o \
      -iname '*holdout*' -o \
      -iname '*85x85*' -o \
      -iname '*85_85*' \
    \) -printf '%s\t%p\n' 2>/dev/null | sort -k2 || true
} > "$PACK_DIR/inventory/PROTECTED_PATHS_METADATA_ONLY.txt"

# ---------------------------------------------------------------------------
# 8) Pack summary.
# ---------------------------------------------------------------------------
{
  echo "Selected files copied:"
  find "$PACK_DIR/selected_files" -type f | wc -l
  echo
  echo "Selected payload size:"
  du -sh "$PACK_DIR/selected_files"
  echo
  echo "Pack total size before ZIP:"
  du -sh "$PACK_DIR"
} > "$PACK_DIR/snapshot/pack_summary.txt"

# Final ZIP.
(
  cd "$(dirname "$OUT_BASE")"
  zip -qr "$(basename "$ZIP_PATH")" "$(basename "$OUT_BASE")"
)

echo
echo "============================================================"
echo "BIOB3P-TRUST CURRENT-STATE AUDIT PACK: READY"
echo "============================================================"
echo "$ZIP_PATH"
echo
echo "SHA256:"
sha256sum "$ZIP_PATH"
echo
echo "Upload this ZIP here."
