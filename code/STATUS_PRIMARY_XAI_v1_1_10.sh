#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
cd "$ROOT"
PROJECT_CODE="$ROOT/code"
PYTHONPATH="$PROJECT_CODE${PYTHONPATH:+:$PYTHONPATH}" python code/214_attempt5_xai_primary_streamlined_v1_1_10.py --root "$ROOT" --status
