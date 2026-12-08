#!/usr/bin/env python3
from __future__ import annotations
import time

def _fmt(seconds: float) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "unknown"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

class Progress:
    def __init__(self, total: int, label: str, completed: int = 0):
        self.total = int(total)
        self.label = str(label)
        self.start = time.time()
        self.completed_at_start = int(completed)

    def update(self, completed: int, detail: str = ""):
        completed = int(completed)
        now = time.time()
        elapsed = now - self.start
        newly_done = max(0, completed - self.completed_at_start)
        rate = newly_done / elapsed if newly_done > 0 and elapsed > 0 else 0.0
        remaining = max(0, self.total - completed)
        eta = remaining / rate if rate > 0 else float("inf")
        pct = 100.0 * completed / self.total if self.total else 100.0
        suffix = f" | {detail}" if detail else ""
        print(
            f"[{self.label}] {completed}/{self.total} ({pct:5.1f}%) "
            f"| session elapsed {_fmt(elapsed)} | ETA {_fmt(eta)}{suffix}",
            flush=True,
        )
