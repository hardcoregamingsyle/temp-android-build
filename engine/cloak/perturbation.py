"""The noise itself: stacked layers from very coarse to very fine.

Coarse layers (large soft blotches) survive compression, shrinking and blur.
Fine layers attack the detail models look at. A fixed share of the strength is
reserved for the coarse layers, so that wiping out fine noise leaves half of the
protection in place.

The fine layers change brightness only, because JPEG throws away most fine
colour detail.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .transforms import box, gaussian_blur, luma

COARSE_DIVISORS = (64, 32, 16, 8)  # colour; grid = canvas // divisor
FINE_DIVISORS = (4, 2, 1)  # brightness only
LAYER_LIMIT = 0.5  # with mix="clip": how much of the limit one layer may use alone

# (weakest allowed change, strongest allowed change), in 0..255 pixel steps
STRENGTHS = {
    "faint": (3, 6),
    "subtle": (4, 10),
    "light": (6, 14),
    "strong": (8, 20),
    "maximum": (14, 36),
    "fortress": (36, 48),
    "wall": (64, 80),
}


def layer_cells(finest=1):
    """The cell size (in working-size pixels) of every noise layer, coarse to fine."""
    return COARSE_DIVISORS + tuple(d for d in FINE_DIVISORS if d >= finest)


WRAP = 2  # cells a layer is repeated beyond each edge when read through a turned grid (bicubic reaches that far)


def cloud_blur(finest=1, cloud=0.0):
    """With `cloud`: how far every layer is blurred when it is drawn, in the
    layer's own values (None = the square-grid layers). The layer of single
    pixels is never blurred: single pixels read as grain, not as tiles."""
    if cloud <= 0:
        return None
    return [float(cloud) if d >= 2 else 0.0 for d in layer_cells(finest)]


def new_layers(generator, canvas, device="cpu", fine_colour=False, finest=1, cloud=0.0):
    """A random starting point, different for every photo.

    `finest` drops the layers finer than canvas // finest (1 keeps them all):
    coarser noise survives resizing better and leans less on one model's quirks.

    `cloud` above 0 makes the noise free of any grid. A layer whose values each
    cover a square cell can only draw square things: tiles, brick lines, a woven
    lattice, and that regular geometry is what a viewer spots first, at strengths
    where irregular blotches pass unseen. With `cloud` a layer holds twice as many
    values per side and is blurred by `cloud` of them (one is right) when it is
    drawn, so what it draws is soft shapes of any outline and direction, about 2.5
    old cells across at full strength, with borders about one old cell wide, and
    no pattern that repeats at the spacing of its values.
    """
    layers = []
    for divisor in COARSE_DIVISORS:
        g = canvas // (max(1, divisor // 2) if cloud > 0 else divisor)
        layers.append(torch.randn(1, 3, g, g, generator=generator) * 0.05)
    for divisor in (d for d in FINE_DIVISORS if d >= finest):
        g = canvas // (max(1, divisor // 2) if cloud > 0 else divisor)
        layers.append(torch.randn(1, 3 if fine_colour else 1, g, g, generator=generator) * 0.05)
    return [t.to(device).requires_grad_(True) for t in layers]


def organic_grids(seed, canvas, bend=0.75, finest=1, device="cpu"):
    """Where every layer is read from, so that its cells are not little squares.

    A layer laid out as a square grid can only draw square things well: tiles,
    brick lines, hatching along the picture's own axes. That regular geometry is
    what a viewer spots as artificial, on skin most of all. Here every layer gets
    its own turn (any angle), its own offset, and a soft random bend (about a
    third of `bend` cells as a rule, never more than `bend` cells each way), so
    its cells become irregular pebbles with curved borders, and no two layers
    share an axis. What the AI is shown can still be drawn; a ruler line cannot.

    Returns one entry per layer: a sampling grid (1 x canvas x canvas x 2) to read
    the layer with after it has been repeated WRAP cells beyond each edge (see
    _render), or None for the layer of single pixels, which is read as it is (a
    turned read would blur single pixels more in some places than in others). A
    turned canvas sticks out of the layer at its corners; there the layer simply
    repeats, as wallpaper does, so no mirror line can appear in the picture.
    """
    gen = torch.Generator().manual_seed(int(seed) % (2**62))
    half = torch.linspace(-1.0, 1.0, canvas + 1)[:-1] + 1.0 / canvas  # pixel centres
    ys, xs = torch.meshgrid(half, half, indexing="ij")
    grids = []
    for divisor in layer_cells(finest):
        if divisor == 1:
            grids.append(None)
            continue
        angle = float(torch.rand(1, generator=gen)) * math.pi
        cell = 2.0 * divisor / canvas  # one cell, in the -1..1 units of the grid
        # a soft bend: random pushes every few cells, smoothly joined. Sized by the
        # typical push, not by the largest one, so fine layers bend as much as coarse.
        knots = max(4, canvas // (divisor * 3))
        push = F.interpolate(torch.randn(1, 2, knots, knots, generator=gen), size=(canvas, canvas), mode="bicubic", align_corners=False)
        push = (push / push.std().clamp(min=1e-6) * (bend * cell / 2.5)).clamp(-bend * cell, bend * cell)
        shift = (torch.rand(2, generator=gen) - 0.5) * cell
        x = xs + push[0, 0] + shift[0]
        y = ys + push[0, 1] + shift[1]
        cos, sin = math.cos(angle), math.sin(angle)
        turned = torch.stack((cos * x - sin * y, sin * x + cos * y), -1)
        # wrap into the layer (0..2 across it), then address the copy that is WRAP cells wider on every side
        cells = canvas // divisor
        across = torch.remainder(turned + 1.0, 2.0)
        grids.append(((across * cells / 2.0 + WRAP) * 2.0 / (cells + 2 * WRAP) - 1.0)[None].to(device))
    return grids


def own_detail(photo, finest=1):
    """For every noise layer: how strong the photo's OWN detail of that layer's
    scale is around each pixel (one H x W map per layer, in 0..1 brightness units).

    What hides a pattern is detail of about the same scale right where it sits:
    curls hide grain, they do not hide a tile ten times their size, and a blurred
    wall hides nothing. `photo` is H x W x 3, 0..255, at working size. A layer
    whose cells are c pixels draws patterns about 2c to 4c pixels long, so it is
    matched with the photo's detail between 0.35c and 0.7c of blur. Texture is
    strong whichever way you step; a lone line between two plain areas is not, so
    the weakest spot within reach is what counts (no halo beside a door frame).
    And real texture has detail at every finer scale as well, while the soft
    shading of a plain wall or of a blurred background has none: so a layer never
    gets more than any finer layer does (a blotch is only hidden where grain is).
    """
    import cv2
    import numpy as np

    grey = photo.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
    maps = []
    for cell in layer_cells(finest):
        fine = grey if cell == 1 else cv2.GaussianBlur(grey, (0, 0), 0.35 * cell)
        band = fine - cv2.GaussianBlur(grey, (0, 0), 0.7 * cell)
        strength = np.sqrt(np.clip(cv2.GaussianBlur(band * band, (0, 0), max(1.0, float(cell))), 0, None))
        reach = 2 * max(3, min(cell, min(grey.shape) // 4)) + 1  # at least 3 pixels to each side: a sharp line is that wide
        least = cv2.erode(strength, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
        maps.append(cv2.GaussianBlur(least, (0, 0), max(1.0, 0.5 * cell)))
    for i in range(len(maps) - 2, -1, -1):  # from fine to coarse
        maps[i] = np.minimum(maps[i], maps[i + 1])
    return maps


def render(layers, budget, coarse_share=0.5, mix="split", chroma=1.0, coarse_keep=None, blue=None, keeps=None, grids=None, soft=None):
    """Turn the layers into a noise image that never exceeds `budget` per pixel.

    `soft` (see cloud_blur): blur every layer by that much before it is enlarged.

    `keeps` (one 0..1 map per layer, mix="clip" only) is the share of the
    allowance each layer may use at each pixel: with it a layer cannot draw where
    the photo has no detail of its own scale (see own_detail). It replaces
    `coarse_keep`. A layer alone then never moves a pixel by more than
    LAYER_LIMIT * keep * budget: the enlarged layer is cut back to LAYER_LIMIT,
    since enlarging overshoots between cells (by up to nine tenths).

    `grids` (see organic_grids): read every layer through its own turned grid.

    `coarse_keep` (a number or a per-pixel map, 0..1) is the largest share of a
    pixel's allowance the coarse layers may use: their soft bands are what shows
    on smooth skin, sky and plain walls, so they can be kept out of such places.
    The coarse part is limited first and scaled after, so growing the layers
    cannot win the share back.

    mix="split" reserves `coarse_share` of the budget for the coarse layers.
    mix="free" lets coarse and fine each use as much of it as they like.
    `chroma` below 1 (a number, or a per-pixel map of shares) keeps only that share
    of the noise's colour, the rest of it becoming a change of brightness: soft
    colour tints on skin and plain walls are what the eye catches first.
    """
    noise = _render(layers, budget, coarse_share, mix, coarse_keep, keeps, grids, soft)
    if (torch.is_tensor(chroma) or chroma < 1.0) and noise.shape[1] == 3:
        # a mix of two things that both keep within the limit keeps within it too
        noise = (1.0 - chroma) * luma(noise) + chroma * noise
    if blue is not None and noise.shape[1] == 3:
        # the eye is weakest at blue detail, so the blue channel may move further
        # (`blue`: a number or a per-pixel map, times the allowance)
        noise = torch.cat((noise[:, :2], noise[:, 2:3] * blue), 1)
    return noise


def _render(layers, budget, coarse_share, mix, coarse_keep=None, keeps=None, grids=None, soft=None):
    size = budget.shape[-2:]
    if grids is not None and len(grids) != len(layers):
        raise ValueError("one sampling grid per layer")
    if soft is not None and (grids is not None or len(soft) != len(layers)):
        raise ValueError("cloud layers: one blur per layer, and no turned grids")

    def enlarge(i):
        if soft is not None:
            # a blur of values that are each within the layer's limit stays within it
            layer = gaussian_blur(layers[i], soft[i], radius=max(1, math.ceil(3 * soft[i]))) if soft[i] > 0 else layers[i]
            return layer if layer.shape[-2:] == size else F.interpolate(layer, size=size, mode="bicubic", align_corners=False)
        if grids is None or grids[i] is None:
            return F.interpolate(layers[i], size=size, mode="bicubic", align_corners=False)
        # read through the layer's own turned and bent grid (see organic_grids);
        # the layer repeats beyond its edges, so nothing is read from outside it
        repeated = F.pad(layers[i], (WRAP, WRAP, WRAP, WRAP), mode="circular")
        return F.grid_sample(repeated, grids[i], mode="bicubic", padding_mode="border", align_corners=False)

    if keeps is not None:
        if mix != "clip" or len(keeps) != len(layers):
            raise ValueError('per-layer shares need mix="clip" and one map per layer')

        def bounded(i):  # cut back to the layer's limit, passing gradients as the sum's limit below does
            x = enlarge(i)
            return x + (x.clamp(-LAYER_LIMIT, LAYER_LIMIT) - x).detach()

        both = sum(k * bounded(i) for i, k in enumerate(keeps))
        return budget * (both + (both.clamp(-1.0, 1.0) - both).detach())

    def total(first, last):
        return sum(enlarge(i) for i in range(first, last))

    coarse = total(0, len(COARSE_DIVISORS))
    keep = 1.0
    if coarse_keep is not None:
        if mix == "clip":
            coarse = (coarse + (coarse.clamp(-1.0, 1.0) - coarse).detach()) * coarse_keep
        elif mix == "free":
            # the soft limit below would be applied a second time to an already
            # limited value, so the share is taken on the soft-limited value and
            # turned back: alone, the coarse part then reaches keep * tanh(coarse)
            coarse = torch.atanh((coarse_keep * torch.tanh(coarse)).clamp(-0.999999, 0.999999))
        else:
            keep = coarse_keep  # "split": applied to the limited coarse part below
    if len(layers) == len(COARSE_DIVISORS):  # no fine layers: the coarse ones get the whole limit
        if mix == "clip":
            return budget * (coarse + (coarse.clamp(-1.0, 1.0) - coarse).detach())
        return budget * keep * torch.tanh(coarse)
    fine = total(len(COARSE_DIVISORS), len(layers))
    if mix == "clip":
        # A hard limit that still passes gradients. With LAYER_LIMIT keeping every
        # layer small, a pixel can swing from one end of its limit to the other in
        # a few steps, where tanh takes dozens once it has saturated.
        both = coarse + fine
        return budget * (both + (both.clamp(-1.0, 1.0) - both).detach())
    if mix == "free":
        return budget * torch.tanh(coarse + fine)
    return budget * (coarse_share * keep * torch.tanh(coarse) + (1.0 - coarse_share) * torch.tanh(fine))


def limits(strength):
    """(weakest, strongest) allowed change in pixel steps: a named level, or "3-20"."""
    if strength in STRENGTHS:
        return STRENGTHS[strength]
    low, high = (float(v) for v in str(strength).split("-"))
    if not 0 <= low <= high <= 255:
        raise ValueError(f"not a strength: {strength!r}")
    return low, high


def busy_map(image, lone_edges=1.0, dark=0.0):
    """0 where the photo is smooth (skin, sky, a plain wall), 1 where it is busy.

    `dark` above 0 also counts very dark areas (black hair, deep shadow) as places
    that hide fine grain: the eye tells small steps apart worst there. 0.6 means a
    pitch-black area hides 60% as much as the busiest texture.

    `lone_edges` says how busy a single sharp line between two smooth areas
    counts (an arm against a wall): 1 = fully, as hair or leaves would; 0 = not
    at all. Noise along such a line shows as a halo, because nothing around it
    hides it; real texture stays busy whichever way you step, a lone edge does not.
    """
    grey = luma(image)
    mean = box(grey, 4)
    std = (box(grey * grey, 4) - mean * mean).clamp(min=0).sqrt()
    busy = (std / 0.08).clamp(0, 1)
    if lone_edges < 1.0:
        around = -F.max_pool2d(-busy, 13, stride=1, padding=6)  # the least busy spot within 6 pixels
        busy = lone_edges * busy + (1.0 - lone_edges) * around
    busy = gaussian_blur(busy, 4.0, radius=8).clamp(0, 1)
    if dark > 0:
        shade = ((0.31 - gaussian_blur(grey, 2.0, radius=4)) / 0.31).clamp(0, 1)  # 1 = black, 0 from brightness 80 of 255 up
        busy = torch.maximum(busy, dark * shade)
    return busy


def budget_map(image, valid, strength="strong", busy_power=1.0, lone_edges=1.0, dark=0.0):
    """How far each pixel may move. Busy areas hide noise, so they get more.

    `valid` is 1 where the canvas holds the photo and 0 in the padding.
    `busy_power` above 1 keeps the big allowance for the really busy places
    (hair, leaves, cloth folds) and leaves half-smooth ones (skin) near the
    weakest allowance.
    """
    low, high = (v / 255.0 for v in limits(strength))
    return (low + (high - low) * busy_map(image, lone_edges, dark) ** busy_power) * valid
