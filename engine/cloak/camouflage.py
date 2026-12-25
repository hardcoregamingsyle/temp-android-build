"""Changes that do not depend on any particular AI.

Adversarial noise exploits quirks of the models it practised on. An AI it has
never seen may not share them. But every cut-out AI, and every person, has to go
by what is in the picture: where colours and brightness change. So this paints:

  on you       irregular patches in the colours of your background
  round you    patches in your own colours, so your outline runs off into it
  elsewhere    one bold, clean-edged made-up object

It shows. How strongly it is applied is the trade between looks and protection.
"""
from __future__ import annotations

import cv2
import numpy as np


def _main_colours(pixels, rng, count=4):
    """A few typical colours of a set of pixels (N, 3)."""
    if len(pixels) == 0:
        return rng.uniform(0, 255, (count, 3)).astype(np.float32)
    take = pixels[rng.choice(len(pixels), size=min(2000, len(pixels)), replace=False)].astype(np.float32)
    cv2.setRNGSeed(int(rng.integers(1 << 30)))
    k = min(count, len(take))
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centres = cv2.kmeans(take, k, None, stop, 2, cv2.KMEANS_PP_CENTERS)
    return centres


def _cells(where, count, rng):
    """Cut the region `where` into `count` irregular patches: a label per pixel."""
    ys, xs = np.nonzero(where)
    pick = rng.choice(len(ys), size=min(count, len(ys)), replace=False)
    h, w = where.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # bend the grid so the patch edges are wavy, not straight
    for grid in (xx, yy):
        low = rng.normal(0, 1, (8, 8)).astype(np.float32)
        grid += cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC) * (0.035 * max(h, w))
    best = np.full((h, w), np.inf, np.float32)
    label = np.zeros((h, w), np.int32)
    for i, p in enumerate(pick):
        d = (xx - xs[p]) ** 2 + (yy - ys[p]) ** 2
        closer = d < best
        label[closer], best[closer] = i, d[closer]
    return label, len(pick)


def camouflage(canvas: np.ndarray, valid: np.ndarray, real: np.ndarray, fake: np.ndarray, rng) -> np.ndarray:
    """uint8 (S, S, 3): what the photo would look like fully camouflaged."""
    out = canvas.astype(np.float32).copy()
    photo = valid.astype(bool)
    size = canvas.shape[0]
    reach = max(5, size // 14) | 1
    ring_out = cv2.dilate(real.astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool) & photo
    background = photo & ~ring_out & ~fake
    if not background.any():
        background = photo & ~real
    around = _main_colours(canvas[background], rng)
    yours = _main_colours(canvas[real & photo], rng)

    label, count = _cells(ring_out, 45, rng)
    inside, ring = real & photo, ring_out & ~real
    for i in range(count):
        cell = label == i
        if rng.random() < 0.65:
            out[cell & inside] = around[rng.integers(len(around))]
        if rng.random() < 0.5:
            out[cell & ring] = yours[rng.integers(len(yours))]

    if fake.any():
        seen = np.concatenate([around, yours])
        tries = rng.uniform(0, 255, (60, 3)).astype(np.float32)
        colour = tries[np.argmax(((tries[:, None] - seen[None]) ** 2).sum(-1).min(1))]
        yy = np.mgrid[0:size, 0:size][0].astype(np.float32) / size
        out[fake] = np.clip(colour + 40 * (yy[fake, None] - 0.5), 0, 255)
        width = max(3, size // 80) | 1
        core = cv2.erode(fake.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool)
        out[fake & ~core] = 255 - colour if np.abs(127 - colour).mean() > 50 else 0
    return np.clip(out, 0, 255).astype(np.uint8)
