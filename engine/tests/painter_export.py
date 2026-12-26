"""Writes a painter as the one small file the phone app reads (app/native/painter.c).

    python painter_export.py <painter.pt> <painter.bin>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloak import painter  # noqa: E402

BLOCK = ("around.weight", "around.bias", "even.gain", "up.weight", "up.bias", "down.weight", "down.bias", "say")


def order(net):
    """The names of all its numbers, in the order the phone reads them."""
    deep, names = net.plan["depths"], ["enter.weight", "enter.bias", "wall"]
    names += [f"down.{i}.{j}.{part}" for i, n in enumerate(deep) for j in range(n) for part in BLOCK]
    names += [f"{kind}.{i}.{part}" for kind in ("shrink", "grow") for i in range(len(deep) - 1) for part in ("weight", "bias")]
    names += [f"up.{i}.{j}.{part}" for i, n in enumerate(deep[:-1]) for j in range(n) for part in BLOCK]
    return names + ["even.gain", "leave.weight", "leave.bias"] + ([] if net.skin is None else ["skin"]) + ([] if net.bank is None else ["bank"])


def write(net, path):
    state, names = net.state_dict(), order(net)
    if sorted(names) != sorted(state):
        raise SystemExit(f"the painter and the phone's list differ: {sorted(set(names) ^ set(state))[:4]}")
    head = b"CLK5" + np.array([net.plan["width"], net.plan["tile"], *net.plan["depths"], net.plan.get("skin", 0) // 4, net.kinds, net.level, net.plan.get("mix", 0)], "<i4").tobytes()
    body = b"".join(state[n].detach().numpy().astype("<f2").tobytes() for n in names)
    Path(path).write_bytes(head + body)
    return len(head) + len(body)


def read(data):
    """The painter back from the bytes of such a file (the phone test takes them out of the app)."""
    head = np.frombuffer(data[4:44], "<i4")
    if data[:4] != b"CLK5":
        raise ValueError("this is no painter file")
    net = painter.Painter(int(head[0]), tuple(int(n) for n in head[2:6]), int(head[1]), 4 * int(head[6]), int(head[7]), int(head[8]), int(head[9]))
    state, at = net.state_dict(), 44
    for name in order(net):
        n = state[name].numel()
        state[name] = torch.from_numpy(np.frombuffer(data, "<f2", n, at).astype(np.float32)).reshape(state[name].shape)
        at += 2 * n
    if at != len(data):
        raise ValueError("the painter file has another length than it says")
    net.load_state_dict(state)
    return net


if __name__ == "__main__":
    print(f"{write(painter.load(sys.argv[1])[0], sys.argv[2])} bytes")
