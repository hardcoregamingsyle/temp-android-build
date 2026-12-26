"""Writes a painter as the one small file the phone app reads (app/native/painter.c).

    python painter_export.py <painter.pt> <painter.bin>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloak import painter  # noqa: E402

BLOCK = ("around.weight", "around.bias", "even.gain", "up.weight", "up.bias", "down.weight", "down.bias", "say")


def order(net):
    """The names of all its numbers, in the order the phone reads them."""
    deep, names = net.plan["depths"], ["enter.weight", "enter.bias", "wall"]
    names += [f"down.{i}.{j}.{part}" for i, n in enumerate(deep) for j in range(n) for part in BLOCK]
    names += [f"{kind}.{i}.{part}" for kind in ("shrink", "grow") for i in range(len(deep) - 1) for part in ("weight", "bias")]
    names += [f"up.{i}.{j}.{part}" for i, n in enumerate(deep[:-1]) for j in range(n) for part in BLOCK]
    return names + ["even.gain", "leave.weight", "leave.bias"]


def write(net, path):
    state, names = net.state_dict(), order(net)
    if sorted(names) != sorted(state):
        raise SystemExit(f"the painter and the phone's list differ: {sorted(set(names) ^ set(state))[:4]}")
    head = b"CLK3" + np.array([net.plan["width"], net.plan["tile"], *net.plan["depths"], 0], "<i4").tobytes()
    body = b"".join(state[n].detach().numpy().astype("<f2").tobytes() for n in names)
    Path(path).write_bytes(head + body)
    return len(head) + len(body)


if __name__ == "__main__":
    print(f"{write(painter.load(sys.argv[1])[0], sys.argv[2])} bytes")
