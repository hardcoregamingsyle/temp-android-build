"""A finder's inner picture: what its deepest layers hold while it reads a photo. For practice only.

Noise that must work on every photo learns little from "you must not find this person": every photo pulls another
way. "Whatever the photo, your inner picture must become the same everywhere" is one goal for all photos
(base.py, drowned). For that the training has to see the inner picture:

    inner = Inside(finder)
    finder.score(photo); inner.maps()      up to three of them, each 1 x layers x down x across

Which layers they are is found out with one reading: of the three coarsest sizes, the one worked out last.
"""
from __future__ import annotations

import torch

from .base import average_places
from .lite import Lite
from .onnx_net import Onnx

LEVELS, PLACES, LAYERS = 3, 4, 24  # so many maps; each at least so many places a side and so many layers (a finder's answers have fewer)
NAMED = {  # networks inside networks, or no maps at all: their deepest stages by name
    "u2net": ("stage4", "stage5", "stage6"), "u2netp": ("stage4", "stage5", "stage6"), "isnet": ("stage4", "stage5", "stage6"), "ormbg": ("stage4", "stage5", "stage6"),
    "eomt": ("layernorm",),
}


class Inside:
    def __init__(self, finder):
        self.finder, self.net, self.common = finder, finder.net, None
        self.program = isinstance(self.net, (Lite, Onnx))
        self.kept, self.order = {}, []
        names = NAMED.get(finder.name)
        if names:
            parts = dict(self.net.named_modules())
            self.names = [n for n in names if n in parts]
            if len(self.names) < len(names):
                raise RuntimeError(f"{finder.name}: it has no part called {set(names) - set(self.names)}")
        else:
            self.names = self._choose()
        if self.program:
            self.net.watch = set(self.names)
            self.kept = self.net.watched = {}
        else:
            parts = dict(self.net.named_modules())
            for n in self.names:
                parts[n].register_forward_hook(self._keep(n))

    def _keep(self, name):
        def hook(module, inputs, output):
            if torch.is_tensor(output):
                self.kept[name] = output
        return hook

    def _shape(self, t):
        """(places, layers) of a map, or None for anything else."""
        if not torch.is_tensor(t) or not t.is_floating_point() or t.ndim != 4 or t.shape[0] != 1:
            return None
        down, across, layers = t.shape[1:] if isinstance(self.net, Lite) else (*t.shape[2:], t.shape[1])
        return (down * across, layers) if min(down, across) >= PLACES and layers >= LAYERS else None

    @torch.no_grad()
    def _choose(self):
        seen, hooks = [], []
        if self.program:
            self.net.watch, self.net.watched = None, {}  # (None: everything)
        else:
            for name, part in self.net.named_modules():
                if not list(part.children()):
                    hooks.append(part.register_forward_hook(lambda m, i, o, name=name: seen.append((name, self._shape(o)))))
        side = self.finder.side
        self.finder.score(torch.rand(1, 3, side, side))
        for h in hooks:
            h.remove()
        if self.program:
            still = {o for s in self.net.file.steps if s.name == "DEQUANTIZE" for o in s.outputs} if isinstance(self.net, Lite) else set()  # (its weights, unpacked)
            seen = [(name, self._shape(t)) for name, t in self.net.watched.items() if name not in still]
            self.net.watched = {}
        last = {}
        for name, shape in seen:
            if shape:
                last[shape[0]] = name  # the later one of the same size wins
        if not last:
            raise RuntimeError(f"{self.finder.name}: no inner picture found")
        return [last[places] for places in sorted(last)[:LEVELS]]

    def maps(self):
        """The maps of the latest reading."""
        found = []
        for n in self.names:
            t = self.kept[n] if not self.program else self.net.watched[n]
            t = t.float()
            if t.ndim == 3:  # (EoMT: its questions first, then the places, tiles of 16 pixels, one row after the other)
                side = self.finder.side // 16
                t = t[:, -side * side :].transpose(1, 2).unflatten(2, (side, side))
            elif isinstance(self.net, Lite):
                t = t.permute(0, 3, 1, 2)
            found.append(t)
        return found

    def average(self, maps, shares=None):
        """The average place in its maps so far, one for every photo; these count as well from now on.
        shares: how much of every place lies under each texture (base.py, shares_of): then the average under each."""
        if shares is not None:
            self.common = average_places(maps, shares, self.common)
            return self.common
        here = [m.detach().mean((2, 3), keepdim=True) for m in maps]
        self.common = here if self.common is None else [0.9 * c + 0.1 * h for c, h in zip(self.common, here)]
        return self.common

    def __str__(self):
        kept = self.net.watched if self.program else self.kept
        return ", ".join(f"{n} ({'x'.join(str(v) for v in kept[n].shape[1:])})" if n in kept else str(n) for n in self.names)
