#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
cd "$ROOT"
HIST_OVERLAY="$ROOT/.runtime_overlays/tabpfn_7_1_1"
PROJECT_CODE="$ROOT/code"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/biob3p_xai_matplotlib
export PYTHONPATH="$HIST_OVERLAY:$PROJECT_CODE${PYTHONPATH:+:$PYTHONPATH}"

echo "========================================================================================================================"
echo "BioB3P-Trust XAI v1.1.10 FINAL STREAMLINED PRIMARY PIPELINE"
echo "ROOT=$ROOT"
echo "Core: all 25 folds | Faithfulness: fold1 of all 5 seeds | Donor + family-Shapley: seed101/fold1 targeted"
echo "Ctrl+C: current atomic block commits, then safe exit. Rerun this SAME command to resume."
echo "========================================================================================================================"

python code/213_attempt5_xai_runtime_scope_amendment_v1_1_10.py --root "$ROOT"
taskset -c 0-7 python code/214_attempt5_xai_primary_streamlined_v1_1_10.py --root "$ROOT"
python code/215_attempt5_xai_primary_analyze_q1_v1_1_10.py --root "$ROOT"
python code/216_attempt5_freeze_xai_primary_conclusions_v1_1_10.py --root "$ROOT"

echo "========================================================================================================================"
echo "BioB3P-Trust XAI v1.1.10 PRIMARY PIPELINE: COMPLETE"
echo "Primary XAI + Q1 tables/figures + pre-protected conclusion freeze are complete."
echo "Protected confirmation has NOT been run by this script."
echo "========================================================================================================================"
