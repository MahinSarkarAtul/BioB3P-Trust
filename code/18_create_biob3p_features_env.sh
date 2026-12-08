#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="biob3p_features"

echo "================================================================================"
echo "BioB3P-Trust — create isolated RichRep feature environment"
echo "================================================================================"
echo
echo "This does NOT modify fedssp_gpu."
echo "The environment is for deterministic iFeatureOmegaCLI extraction only."
echo

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "ERROR: conda environment '$ENV_NAME' already exists."
  echo "Remove it first only if you intentionally want a clean rebuild:"
  echo "  conda env remove -n $ENV_NAME -y"
  exit 2
fi

conda create -n "$ENV_NAME" python=3.10 pip -y

# iFeatureOmegaCLI has no version pin in the released B3BPFN repository.
# v1.0.2 is the latest public PyPI release (2022). We record this as a
# paper-faithful extraction environment, NOT an exact historical environment.
conda run -n "$ENV_NAME" python -m pip install --upgrade pip
conda run -n "$ENV_NAME" python -m pip install "iFeatureOmegaCLI==1.0.2"

echo
echo "Package snapshot:"
conda run -n "$ENV_NAME" python - <<'PY'
import sys
import importlib.metadata as md
print("Python:", sys.version.split()[0])
for p in ["iFeatureOmegaCLI","numpy","pandas","scipy","scikit-learn","matplotlib","networkx"]:
    try:
        print(f"{p:18s}: {md.version(p)}")
    except Exception as e:
        print(f"{p:18s}: <not found> ({e})")
import iFeatureOmegaCLI
print("iFeatureOmegaCLI import: PASS")
PY

mkdir -p "$HOME/BioB3P_Trust/protocols/environment"
conda run -n "$ENV_NAME" python -m pip freeze \
  > "$HOME/BioB3P_Trust/protocols/environment/biob3p_features_pip_freeze.txt"

sha256sum \
  "$HOME/BioB3P_Trust/protocols/environment/biob3p_features_pip_freeze.txt" \
  > "$HOME/BioB3P_Trust/protocols/environment/biob3p_features_pip_freeze.sha256"

echo
echo "FEATURE ENVIRONMENT CREATION: PASS"
echo "Activate with:"
echo "  conda activate $ENV_NAME"
