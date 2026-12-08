#!/usr/bin/env python3
"""
BioB3P-Trust — Mamba2 CUDA preflight v2

This preflight deliberately uses Mamba2(use_mem_eff_path=False).

Reason:
mamba-ssm 2.2.6.post3 treats causal-conv1d as optional; its fused
memory-efficient path requires causal-conv1d helper functions. The isolated
environment currently has a valid Mamba2 installation but no causal-conv1d
CUDA extension. For our very short peptides (<=50 aa), the unfused Mamba2
path is preferable to adding another CUDA extension dependency.

No dataset is read.
"""

import json
import platform
import sys
import traceback

import torch


def reverse_valid(x, lengths):
    out = x.clone()
    for i, L in enumerate(lengths.tolist()):
        out[i, :L] = torch.flip(x[i, :L], dims=[0])
    return out


def main():
    print("=" * 100)
    print("BioB3P-Trust — Mamba2 CUDA Preflight v2 (non-fused conv path)")
    print("=" * 100)
    print("Python:", sys.version.split()[0])
    print("Torch :", torch.__version__)
    print("CUDA  :", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stage 4.")
    print("GPU   :", torch.cuda.get_device_name(0))
    print("Platform:", platform.platform())

    try:
        import mamba_ssm
        from mamba_ssm import Mamba2
    except Exception:
        print("\nMAMBA IMPORT: FAIL")
        traceback.print_exc()
        raise SystemExit(2)

    print("mamba_ssm:", getattr(mamba_ssm, "__version__", "unknown"))
    print("MAMBA IMPORT: PASS")

    try:
        import causal_conv1d
        causal_status = f"installed ({getattr(causal_conv1d, '__version__', 'unknown')})"
    except Exception:
        causal_status = "not installed (allowed for this protocol)"
    print("causal_conv1d:", causal_status)

    device = torch.device("cuda")
    torch.manual_seed(101)
    torch.cuda.manual_seed_all(101)

    B, L, D = 8, 50, 64
    lengths = torch.tensor([50, 43, 37, 31, 24, 18, 11, 5], device=device)
    x = torch.randn(B, L, D, device=device, dtype=torch.float32, requires_grad=True)

    kwargs = dict(
        d_model=64,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        chunk_size=64,
        use_mem_eff_path=False,
    )

    fwd = Mamba2(**kwargs).to(device)
    bwd = Mamba2(**kwargs).to(device)

    torch.cuda.reset_peak_memory_stats()

    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            yf = fwd(x)
            xr = reverse_valid(x, lengths)
            yr = bwd(xr)
            yb = reverse_valid(yr, lengths)
            y = torch.cat([yf, yb], dim=-1)
            loss = y.float().pow(2).mean()

        loss.backward()
        torch.cuda.synchronize()

        finite = bool(torch.isfinite(y).all().item())
        grad_finite = bool(torch.isfinite(x.grad).all().item())
        shape_ok = tuple(y.shape) == (B, L, 128)

        print("\nFORWARD/BACKWARD:")
        print("use_mem_eff_path:", False)
        print("output shape :", tuple(y.shape))
        print("finite output:", finite)
        print("finite grad  :", grad_finite)
        print("loss         :", float(loss.detach().cpu()))
        print(
            "peak VRAM MiB:",
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        )

        if not (finite and grad_finite and shape_ok):
            raise RuntimeError("Mamba2 preflight numerical/shape validation failed.")

    except Exception:
        print("\nMAMBA2 CUDA FORWARD/BACKWARD: FAIL")
        traceback.print_exc()
        raise SystemExit(3)

    result = {
        "status": "PASS",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "mamba_ssm": getattr(mamba_ssm, "__version__", "unknown"),
        "causal_conv1d": causal_status,
        "config": kwargs,
        "bidirectional_output_shape": list(y.shape),
        "finite_output": finite,
        "finite_gradient": grad_finite,
    }

    print("\nPREFLIGHT RESULT")
    print(json.dumps(result, indent=2))
    print("\nMAMBA2 PREFLIGHT v2: PASS")


if __name__ == "__main__":
    main()
