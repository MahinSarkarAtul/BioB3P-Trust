#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
cd "$ROOT"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/biob3p_xai_matplotlib
export PYTHONPATH="$ROOT/.runtime_overlays/tabpfn_7_1_1:$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
taskset -c 0-7 python "$ROOT/code/219_attempt5_xai_all25_historical_fidelity_census.py" --root "$ROOT"
