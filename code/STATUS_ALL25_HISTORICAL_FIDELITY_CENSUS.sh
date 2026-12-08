#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/BioB3P_Trust}"
D="$ROOT/audits/attempt5_xai_faithfulness_v1_1/historical_fidelity_census_v219"
N=0
if [[ -d "$D" ]]; then
  N=$(find "$D" -maxdepth 1 -type f -name 'seed*_fold*.json' | wc -l)
fi
echo "Committed historical-fidelity folds: $N / 25"
J=""
if [[ -f "$D/ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219.1.1.json" ]]; then
  J="$D/ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219.1.1.json"
elif [[ -f "$D/ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219.1.1_PARTIAL.json" ]]; then
  J="$D/ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219.1.1_PARTIAL.json"
elif [[ -f "$D/ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219.1.json" ]]; then
  J="$D/ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219.1.json"
fi
if [[ -n "$J" ]]; then
  python - "$J" <<'PY'
import json,sys
j=json.load(open(sys.argv[1]))
print("Summary file:",sys.argv[1])
print("Status:",j.get("status"))
print("Committed in summary:",j.get("folds_committed"))
print("Folds <=0.005:",j.get("folds_passing_parent_ceiling"))
print("Folds >0.005:",j.get("folds_exceeding_parent_ceiling"))
print("D1 mismatches:",j.get("d1_hard_mismatch_total"))
print("Classification:",j.get("classification"))
PY
fi
