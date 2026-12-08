#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/BioB3P_Trust"

if [[ "${CONDA_DEFAULT_ENV:-}" != "fedssp_gpu" ]]; then
  echo "ERROR: activate fedssp_gpu first:"
  echo "  conda activate fedssp_gpu"
  exit 2
fi

PRE="protocols/environment/fedssp_gpu_pre_mamba_pip_freeze.txt"

if [[ ! -f "$PRE" ]]; then
  echo "ERROR: missing known-good pre-Mamba snapshot:"
  echo "  $PRE"
  exit 3
fi

echo "================================================================================"
echo "BioB3P-Trust — repair CUDA-12 runtime after Mamba package namespace collision"
echo "================================================================================"

echo
echo "1) Snapshot current state"
python -m pip freeze > protocols/environment/fedssp_gpu_before_cu12_runtime_repair.txt

echo
echo "2) Read exact CUDA-12 NVIDIA package versions from the known-good snapshot"
mapfile -t CUDA12_PKGS < <(grep -E '^nvidia-.*-cu12==' "$PRE" | sort)

if [[ "${#CUDA12_PKGS[@]}" -eq 0 ]]; then
  echo "ERROR: no nvidia-*-cu12 packages found in $PRE"
  exit 4
fi

printf '  %s\n' "${CUDA12_PKGS[@]}"

echo
echo "3) Force-reinstall ONLY those exact CUDA-12 runtime packages"
echo "   --no-deps is intentional: do not let pip alter Torch or the dependency graph."
python -m pip install \
  --force-reinstall \
  --no-deps \
  --index-url https://download.pytorch.org/whl/cu128 \
  "${CUDA12_PKGS[@]}"

echo
echo "4) Verify PyTorch/CUDA import"
python - <<'PY'
import numpy
import torch
import torchvision
import torchaudio
import triton

print("NumPy      :", numpy.__version__)
print("Torch      :", torch.__version__)
print("Torch CUDA :", torch.version.cuda)
print("Torchvision:", torchvision.__version__)
print("Torchaudio :", torchaudio.__version__)
print("Triton     :", triton.__version__)
print("CUDA works :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU        :", torch.cuda.get_device_name(0))
print("CXX11 ABI  :", torch._C._GLIBCXX_USE_CXX11_ABI)

# Force cuDNN initialization, not merely torch import.
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")
x = torch.randn(16, 16, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("CUDA tensor smoke test: PASS", float(y.mean().cpu()))
print("cuDNN version:", torch.backends.cudnn.version())
PY

echo
echo "5) pip check"
python -m pip check

echo
echo "6) Write recovered environment snapshot and exact diff"
POST="protocols/environment/fedssp_gpu_post_cu12_runtime_repair.txt"
python -m pip freeze > "$POST"

sort "$PRE" > /tmp/biob3p_pre_mamba_sorted.txt
sort "$POST" > /tmp/biob3p_post_repair_sorted.txt

echo
echo "----- PRESENT NOW BUT NOT PRE-MAMBA -----"
comm -13 /tmp/biob3p_pre_mamba_sorted.txt /tmp/biob3p_post_repair_sorted.txt || true

echo
echo "----- PRE-MAMBA BUT NOT PRESENT NOW -----"
comm -23 /tmp/biob3p_pre_mamba_sorted.txt /tmp/biob3p_post_repair_sorted.txt || true

echo
echo "7) Hash recovered environment"
sha256sum "$POST" > "${POST}.sha256"

echo
echo "================================================================================"
echo "REPAIR SCRIPT COMPLETE"
echo "================================================================================"
echo "Ideal final state:"
echo "  - PyTorch/CUDA smoke test PASS"
echo "  - pip check: No broken requirements found."
echo "  - both package-diff sections empty"
echo
echo "Do NOT install Mamba into fedssp_gpu again."
