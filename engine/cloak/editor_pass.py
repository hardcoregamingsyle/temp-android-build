"""A faint grain on the face against the readers of AI picture editors (cloak/real/editors.py).

Such a tool works on its inner copy of a photo, a small stack of numbers. This pass looks for the
grain, one brightness value per pixel and never more than `limit` steps of 255, that throws the
numbers of the FACE as far off as it can, so that what the tool starts from is no longer you.
Every look is a window on the face at another size, most of them after an upload (shrunk or
enlarged, saved as JPEG), and goes through one of the readers in turn.

Two goals:
    away   the numbers go anywhere, as long as it is far from yours
    blur   they go to where they would be for a photo with a blurred face

Nothing in the face is moved or redrawn.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import transforms as T

GOALS = ("away", "blur")
UPLOADED = 0.7  # share of the looks that went through an app upload first
ZOOM = (0.55, 1.25)  # tools bring a photo to a size of their own


def _tensor(rgb):
    return torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]


def window(weight, side, rng):
    """(top, left, height, width) of a square of `side` pixels, or less where the photo ends, round a random spot of the face."""
    h, w = weight.shape
    ys, xs = np.nonzero(weight > 0.5)
    i = int(rng.integers(0, len(ys)))
    high, wide = min(side, h), min(side, w)
    return int(np.clip(ys[i] - high // 2, 0, h - high)), int(np.clip(xs[i] - wide // 2, 0, w - wide)), high, wide


def sixteens(high, wide, zoom):
    return max(64, round(high * zoom / 16) * 16), max(64, round(wide * zoom / 16) * 16)


def units(editor, x):
    """How much each of the copy's numbers usually varies from spot to spot: their yardstick."""
    with torch.no_grad():
        return editor.code(x).std((2, 3), keepdim=True).clamp_min(1e-3)


def off_by(code, clean, unit):
    """How far off the copy is, cell by cell: 1 = as far as two spots of the same photo usually are from each other."""
    return ((code - clean) / unit).square().mean(1, keepdim=True) / 2.0


def practise(original, picture, free, editors, steps=300, limit=4.0, goal="away", side=256, seed=0, lr=0.1, progress=None):
    """`picture` with the grain added (uint8, same size).

    original  the untouched photo (uint8, H x W x 3): what its copy is, is where the numbers must not stay
    picture   what the grain goes on: the photo itself, or one that already carries other noise
    free      H x W array in 0..1: the share of the limit each pixel may use (the face, 0 elsewhere)
    side      the readers see windows of about this many pixels across
    progress  called as progress(step, steps, {reader: how far off its copy of the face is})
    """
    if goal not in GOALS:
        raise ValueError(f"goal is {' or '.join(GOALS)}")
    if original.shape != picture.shape or original.shape[:2] != free.shape:
        raise ValueError("the photo, the picture and the map must have the same size")
    clean, base, weight = _tensor(original), _tensor(picture), np.asarray(free, np.float32)
    room = torch.from_numpy(weight)[None, None] * float(limit) / 255.0
    face = (room > 0).float()
    ys, xs = np.nonzero(weight > 0.5)
    across = float(xs.max() - xs.min() + 1)
    rng = np.random.default_rng(seed)
    # (it starts with a little grain at random: on the untouched photo itself there is no way that leads "away")
    raw = torch.from_numpy(rng.normal(0, 0.3, (1, 1, *weight.shape)).astype(np.float32)).requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    unit, now_off = {}, {}
    for step in range(1, steps + 1):
        editor = editors[(step - 1) % len(editors)]
        zoom = float(ZOOM[0] * (ZOOM[1] / ZOOM[0]) ** rng.random())
        top, left, high, wide = window(weight, round(side / zoom), rng)
        size, way = sixteens(high, wide, zoom), torch.from_numpy(rng.random(T.P_LEN).astype(np.float32))
        uploaded, turned = rng.random() < UPLOADED, rng.random() < 0.25

        def look(x):
            part = x[..., top : top + high, left : left + wide]
            if uploaded:
                part = T.upload(part, way)
            part = F.interpolate(part, size=size, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            return part.flip(-1) if turned else part

        opt.zero_grad()
        now = (base + torch.tanh(raw) * room).clamp(0, 1)
        with torch.no_grad():
            there = look(clean)
            real = editor.code(there)
            if editor.name not in unit:
                unit[editor.name] = units(editor, there)
            cells = F.interpolate(face[..., top : top + high, left : left + wide], size=real.shape[-2:], mode="area")
            cells = cells.flip(-1) if turned else cells
            aim = editor.code(T.gaussian_blur(there, across * zoom / 12, radius=min(int(across * zoom / 4), min(size) - 1))) if goal == "blur" else None
        code = editor.code(look(now))
        off = off_by(code, real, unit[editor.name])
        if goal == "away":  # the logarithm: cells that have hardly moved count most, so no part of the face is left out
            loss = -((off + 0.02).log() * cells).sum() / (cells.sum() + 1e-6)
        else:
            loss = (off_by(code, aim, unit[editor.name]) * cells).sum() / ((off_by(real, aim, unit[editor.name]) * cells).sum() + 1e-6)
        way_there = torch.autograd.grad(loss, raw)[0]
        raw.grad = way_there / (way_there.abs().sum() / face.sum() + 1e-20)  # every look pushes equally hard
        opt.step()
        far = float((off.detach() * cells).sum() / (cells.sum() + 1e-6))
        now_off[editor.name] = far if editor.name not in now_off else 0.8 * now_off[editor.name] + 0.2 * far
        if progress is not None:
            progress(step, steps, now_off)
    with torch.no_grad():
        added = (torch.tanh(raw) * room)[0, 0].numpy() * 255.0
    return np.clip(np.rint(picture.astype(np.float32) + (added * (weight > 0))[..., None]), 0, 255).astype(np.uint8)
