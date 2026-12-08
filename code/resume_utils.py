#!/usr/bin/env python3
"""Atomic checkpoint and graceful-pause helpers for BioB3P-Trust."""

from __future__ import annotations
from pathlib import Path
import os
import signal
import torch

STOP_REQUESTED = False
_STOP_COUNT = 0

def _signal_handler(signum, frame):
    global STOP_REQUESTED, _STOP_COUNT
    _STOP_COUNT += 1
    if _STOP_COUNT == 1:
        STOP_REQUESTED = True
        print(
            "\n[PAUSE REQUESTED] Finishing the current epoch, saving an atomic "
            "checkpoint, then exiting. Re-run the same command to resume.",
            flush=True,
        )
    else:
        print(
            "\n[FORCE STOP] Second interrupt received. Exiting immediately. "
            "The last completed-epoch checkpoint remains usable.",
            flush=True,
        )
        raise KeyboardInterrupt

def install_signal_handlers():
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

def stop_requested():
    return bool(STOP_REQUESTED)

def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)

class GracefulPause(RuntimeError):
    pass
