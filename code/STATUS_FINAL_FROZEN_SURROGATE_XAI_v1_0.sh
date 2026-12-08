#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
D="$ROOT/results/attempt5_frozen_surrogate_interpretability_v1_0/checkpoints"
N=0
if [ -d "$D" ]; then
  N=$(find "$D" -maxdepth 1 -name 'seed_*_fold_*.json' | wc -l)
fi
echo "Committed surrogate folds: $N / 25"
if [ -f "$ROOT/results/attempt5_frozen_surrogate_interpretability_v1_0/FINAL_FROZEN_SURROGATE_INTERPRETABILITY_SUMMARY.json" ]; then
  echo "Final analysis: COMPLETE"
else
  echo "Final analysis: pending"
fi
