#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
ROOT="$(realpath "$ROOT")"
cd "$ROOT"
python code/208_attempt5_xai_primary_crossfitted_v1_1_8.py --root "$ROOT" --status
