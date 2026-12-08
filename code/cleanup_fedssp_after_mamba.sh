#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/BioB3P_Trust"

if [[ "${CONDA_DEFAULT_ENV:-}" != "fedssp_gpu" ]]; then
  echo "ERROR: activate fedssp_gpu first."
  echo "Run: conda activate fedssp_gpu"
  exit 2
fi

PRE="protocols/environment/fedssp_gpu_pre_mamba_pip_freeze.txt"
if [[ ! -f "$PRE" ]]; then
  echo "ERROR: missing known-good snapshot: $PRE"
  exit 3
fi

echo "=== 1) Snapshot current state before cleanup ==="
python -m pip freeze > protocols/environment/fedssp_gpu_before_exact_cleanup_pip_freeze.txt

echo
echo "=== 2) Remove packages introduced by the failed Mamba install ==="
python -m pip uninstall -y \
  annotated-doc \
  apache-tvm-ffi \
  backports.strenum \
  click \
  cloudpickle \
  cuda-core \
  cuda-python \
  cuda-toolkit \
  einops \
  hf-xet \
  huggingface-hub \
  markdown-it-py \
  mdurl \
  ninja \
  nvidia-cublas \
  nvidia-cuda-cupti \
  nvidia-cuda-nvdisasm \
  nvidia-cuda-nvrtc \
  nvidia-cuda-runtime \
  nvidia-cudnn-cu13 \
  nvidia-cufft \
  nvidia-cufile \
  nvidia-curand \
  nvidia-cusolver \
  nvidia-cusparse \
  nvidia-cusparselt-cu13 \
  nvidia-cutlass-dsl \
  nvidia-cutlass-dsl-libs-base \
  nvidia-cutlass-dsl-libs-core \
  nvidia-cutlass-dsl-libs-cu12 \
  nvidia-nccl-cu13 \
  nvidia-nvjitlink \
  nvidia-nvshmem-cu13 \
  nvidia-nvtx \
  protobuf \
  quack-kernels \
  regex \
  rich \
  safetensors \
  shellingham \
  tokenizers \
  torch-c-dlpack-ext \
  transformers \
  typer \
  z3-solver

echo
echo "=== 3) Restore packages whose versions were changed ==="
# --no-deps is intentional: these exact versions come from the known-good
# pre-Mamba snapshot, and we do not want pip to resolve a new dependency graph.
python -m pip install --force-reinstall --no-deps \
  "cuda-bindings==12.9.4" \
  "cuda-pathfinder==1.2.2" \
  "filelock==3.19.1" \
  "fsspec==2025.9.0" \
  "MarkupSafe==2.1.5" \
  "networkx==3.3" \
  "pillow==11.3.0" \
  "typing_extensions==4.15.0"

echo
echo "=== 4) Verify critical stack ==="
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
PY

echo
echo "=== 5) pip check ==="
python -m pip check

echo
echo "=== 6) Exact pre-vs-post package diff ==="
python -m pip freeze > protocols/environment/fedssp_gpu_post_exact_cleanup_pip_freeze.txt

sort "$PRE" > /tmp/biob3p_pre_mamba_sorted.txt
sort protocols/environment/fedssp_gpu_post_exact_cleanup_pip_freeze.txt \
  > /tmp/biob3p_post_cleanup_sorted.txt

echo "----- PRESENT NOW BUT NOT PRE-MAMBA -----"
comm -13 /tmp/biob3p_pre_mamba_sorted.txt /tmp/biob3p_post_cleanup_sorted.txt || true

echo
echo "----- PRE-MAMBA BUT NOT PRESENT NOW -----"
comm -23 /tmp/biob3p_pre_mamba_sorted.txt /tmp/biob3p_post_cleanup_sorted.txt || true

echo
echo "=== 7) Hash recovered snapshot ==="
sha256sum protocols/environment/fedssp_gpu_post_exact_cleanup_pip_freeze.txt \
  > protocols/environment/fedssp_gpu_post_exact_cleanup_pip_freeze.sha256

echo
echo "Cleanup/verification complete."
echo "If BOTH diff sections are empty and pip check says 'No broken requirements found.',"
echo "fedssp_gpu is package-equivalent to the saved pre-Mamba pip snapshot."
