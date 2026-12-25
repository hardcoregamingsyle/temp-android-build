"""How much memory this program holds, and giving it back. Linux only: elsewhere nothing is known and nothing happens."""
from __future__ import annotations

import ctypes
import gc
import sys
from pathlib import Path


def give_back():
    """What is no longer used goes back to the system now; otherwise the program keeps much of it for later."""
    gc.collect()
    if sys.platform == "linux":
        ctypes.CDLL(None).malloc_trim(0)


def held():
    """", memory 3.1 GB, at most 9.8 GB": now, and the most since the last time this was asked ("" where it cannot be read)."""
    try:
        lines = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        now, most = (int(lines[key].split()[0]) / 2**20 for key in ("VmRSS", "VmHWM"))
        Path("/proc/self/clear_refs").write_text("5")  # starts "the most" again from now
    except (OSError, KeyError):
        return ""
    return f", memory {now:.1f} GB, at most {most:.1f} GB"
