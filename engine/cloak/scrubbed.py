"""A photo after a real noise remover, to practise on: OpenCV's non-local means.

It replaces every pixel by an average of the pixels round it whose surroundings look alike. On a wall
that is all of them, and faint noise is gone; in hair, in patterned cloth and along edges it is hardly
any, and the noise stays. The picture here is exactly what the program makes; the way back goes through
the very averages it took, so practising moves the noise to where such a cleaner leaves it alone.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

PATCH, REACH = 7, 10  # the usual settings: surroundings of 7 x 7 pixels, compared within 21 x 21


def _alike(light, strength):
    """For half of the neighbours within reach (the other half mirrors these): the pixels, their
    neighbours, and how much the one counts in the other's average."""
    h, w = light.shape
    for down in range(min(REACH, h - 1) + 1):
        for across in range(-min(REACH, w - 1), min(REACH, w - 1) + 1):
            if down == 0 and across <= 0:
                continue
            here = slice(0, h - down), slice(max(0, -across), w - max(0, across))
            there = slice(down, h), slice(max(0, across), w - max(0, -across))
            gap = cv2.boxFilter(np.square(light[here] - light[there]), cv2.CV_32F, (PATCH, PATCH), borderType=cv2.BORDER_REFLECT_101)
            yield here, there, cv2.exp(gap * (-1.0 / strength**2))


def averaged(parts, light, strength, back=False):
    """The averages themselves, for a list of h x w arrays (back=True: the way back through them)."""
    total = np.ones_like(light)
    for here, there, alike in _alike(light, strength):
        total[here] += alike
        total[there] += alike
    start = [p / total for p in parts] if back else parts
    out = [p.copy() for p in start]
    for here, there, alike in _alike(light, strength):
        for o, s in zip(out, start):
            o[here] += alike * s[there]
            o[there] += alike * s[here]
    return out if back else [o / total for o in out]


class _Scrub(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        cv2.setNumThreads(torch.get_num_threads())
        seen = np.ascontiguousarray((x[0].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
        ctx.light, ctx.strength = cv2.cvtColor(seen, cv2.COLOR_LBGR2LAB)[..., 0].astype(np.float32), strength  # what it compares
        clean = cv2.fastNlMeansDenoisingColored(seen, None, strength, strength, PATCH, 2 * REACH + 1)
        return torch.from_numpy(clean).permute(2, 0, 1)[None].to(x.dtype) / 255.0

    @staticmethod
    def backward(ctx, slope):
        parts = averaged([np.ascontiguousarray(c) for c in slope[0].numpy().astype(np.float32)], ctx.light, ctx.strength, back=True)
        return torch.from_numpy(np.stack(parts))[None].to(slope.dtype), None


def scrubbed(x, strength):
    """x (1 x 3 x h x w, 0..1) after the noise remover (strength 3 gentle, 10 usual, 15 strong)."""
    return _Scrub.apply(x, float(strength))
