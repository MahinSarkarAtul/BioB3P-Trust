#!/usr/bin/env bash
set -uo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(realpath "$ROOT")"
cd "$ROOT" || exit 2

HIST_OVERLAY="$ROOT/.runtime_overlays/tabpfn_7_1_1"
PROJECT_CODE="$ROOT/code"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/biob3p_xai_matplotlib

printf '%s\n' '========================================================================================================================'
printf '%s\n' 'BioB3P-Trust XAI v1.1.8 PRIMARY EXECUTION'
printf 'Root: %s\n' "$ROOT"
printf '%s\n' 'Ctrl+C: safe-stop requested; current atomic sub-block finishes and commits. Re-run this SAME command to resume.'
printf '%s\n' 'Power loss/reboot: re-run this SAME command; committed hash-verified sub-blocks are reused.'
printf '%s\n' '========================================================================================================================'

set +e
time env \
  PYTHONPATH="$HIST_OVERLAY:$PROJECT_CODE${PYTHONPATH:+:$PYTHONPATH}" \
  taskset -c 0-7 \
  python code/208_attempt5_xai_primary_crossfitted_v1_1_8.py \
  --root "$ROOT"
rc=$?
set -e

if [[ "$rc" -eq 130 ]]; then
  echo 'SAFE STOP COMPLETE. Re-run this exact RUN_PRIMARY_XAI_v1_1_8.sh command to resume.'
  exit 130
fi
if [[ "$rc" -ne 0 ]]; then
  echo "Primary XAI runner failed with exit code $rc. Analysis/freeze NOT started."
  exit "$rc"
fi

python code/209_attempt5_xai_primary_analyze_q1_v1_1_8.py --root "$ROOT"
python code/210_attempt5_freeze_xai_primary_conclusions_v1_1_8.py --root "$ROOT"

printf '%s\n' '========================================================================================================================'
printf '%s\n' 'BioB3P-Trust XAI v1.1.8 PRIMARY STAGE: COMPLETE + Q1 ANALYZED + FROZEN BEFORE PROTECTED CONFIRMATION'
printf '%s\n' 'Next scientific stage: protected 85+85 confirmatory XAI only.'
printf '%s\n' '========================================================================================================================'
