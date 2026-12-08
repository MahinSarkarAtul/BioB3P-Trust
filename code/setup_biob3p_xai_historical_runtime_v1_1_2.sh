#!/usr/bin/env bash
set -Eeuo pipefail
SRC_ENV="${1:-fedssp_gpu}"
HIST_ENV="${2:-biob3p_xai_hist}"

command -v conda >/dev/null 2>&1 || { echo "ERROR: conda not found" >&2; exit 2; }

env_exists() { conda env list | awk '{print $1}' | grep -Fxq "$1"; }
verify_hist() {
  conda run -n "$HIST_ENV" python - <<'PY'
import importlib.metadata as md, platform, sys
import numpy, pandas, scipy, sklearn, torch
expected={
 "python":"3.10.19","numpy":"1.26.4","pandas":"2.3.3","scipy":"1.15.2",
 "scikit-learn":"1.7.2","torch":"2.7.0+cu128","cuda":"12.8","tabpfn":"7.1.1",
}
obs={"python":platform.python_version(),"numpy":numpy.__version__,"pandas":pandas.__version__,"scipy":scipy.__version__,"scikit-learn":sklearn.__version__,"torch":torch.__version__,"cuda":str(torch.version.cuda),"tabpfn":md.version("tabpfn")}
bad={k:(obs[k],v) for k,v in expected.items() if obs[k]!=v}
print("Historical XAI runtime observed:",obs)
if bad: raise SystemExit("HISTORICAL RUNTIME MISMATCH: "+repr(bad))
if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable in historical XAI runtime")
print("HISTORICAL XAI RUNTIME VERIFY: PASS")
PY
}

if env_exists "$HIST_ENV"; then
  echo "Historical environment already exists: $HIST_ENV"
  if verify_hist; then
    echo "No package changes needed."
    exit 0
  fi
  echo "Existing environment is not the exact historical runtime; only tabpfn will be restored to 7.1.1." >&2
else
  echo "Cloning trusted environment: $SRC_ENV -> $HIST_ENV"
  conda create -y -n "$HIST_ENV" --clone "$SRC_ENV"
fi

# Preserve the exact already-locked Python/NumPy/Pandas/SciPy/sklearn/Torch/CUDA stack.
# Change ONLY the TabPFN distribution from current 8.4.0 back to historical 7.1.1.
conda run -n "$HIST_ENV" python -m pip install --no-deps --force-reinstall 'tabpfn==7.1.1'
verify_hist

echo "============================================================================================================"
echo "BioB3P XAI v1.1.2 HISTORICAL RUNTIME: PASS"
echo "Environment: $HIST_ENV"
echo "Only TabPFN package lineage differs from fedssp_gpu: historical 7.1.1 is restored here."
echo "Do NOT upgrade packages in this environment."
echo "Next: conda activate $HIST_ENV"
echo "      python code/175_attempt5_xai_primary_crossfitted_v1_1_2.py --canary"
