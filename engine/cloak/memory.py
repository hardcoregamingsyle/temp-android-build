"""How much memory is still free, how much this program holds, and giving it back (the last two on Linux only: elsewhere nothing happens)."""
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


class _Status(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong), *((name, ctypes.c_ulonglong) for name in (
        "all", "free", "all_with_file", "free_with_file", "all_virtual", "free_virtual", "extended"))]


def free():
    """GB that programs can still take without the computer starting to swap (None where that cannot be read)."""
    try:
        if sys.platform == "win32":
            status = _Status(size=ctypes.sizeof(_Status))
            return status.free / 2**30 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        lines = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return int(lines["MemAvailable"].split()[0]) / 2**20
    except (OSError, KeyError, ValueError, AttributeError):
        return None


def held():
    """", memory 3.1 GB, at most 9.8 GB": now, and the most since the last time this was asked ("" where it cannot be read)."""
    try:
        lines = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        now, most = (int(lines[key].split()[0]) / 2**20 for key in ("VmRSS", "VmHWM"))
        Path("/proc/self/clear_refs").write_text("5")  # starts "the most" again from now
    except (OSError, KeyError):
        return ""
    return f", memory {now:.1f} GB, at most {most:.1f} GB"
