"""A noise layer on the face, against the AIs that read WHOSE face it is.

It pushes the face code (see cloak/real/faces.py) that recognisers read from the photo as far
away from your real code as the limits allow, for every recogniser it practises on and after
the edits photos go through on their way (another size, JPEG, blur, filters, a mirror).

Recognisers look at a face as a 112 to 160 pixel picture, however big the photo is, so finer
noise than that is wasted: the layer is drawn on a grid of about that size and stretched
smoothly over the face. Where skin is smooth it may change a pixel's brightness by `plain` steps
of 255 at most, on eyes, lips, beard and hair (which hide more) by up to `limit`. Colour has a
limit of its own (`tint`, for each of the two colour channels of a JPEG; red may move 1.4 times
and blue 1.8 times that far), because eyes are poor at seeing small colour changes.

With quiet=1 those limits are only the outer walls. A model of the eye (cloak/eye.py) says how
visible the layer is, and the layer is squeezed until it is as hard to see as it can be while every
practised recogniser still stays at `goal` or below: the squeeze grows while they do and gives way
as soon as one of them knows you again.

The layer is grain and nothing else. Left free, the squeeze found a way to hide that is worse than being
seen: it reshaped the face (a second eyebrow, another nose, other eyes; 25 Dec 2026), which the eye model
calls quiet, but the photo then shows somebody else. So everything broader than `grain` units (of the 112 a
face cut-out measures; 8, never above 12) is taken out: it can roughen skin, but not draw or shade a
feature. `redrawn` measures what is left of such a change; above REDRAWN a picture is thrown away.

Experimental: what was measured is in results/research/round1_screening.md. Not used by the app.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import transforms as T
from .eye import Eye
from .perturbation import busy_map
from .real.faces import fit, mirrored, moved, points_of
from .visibility import hiding

AROUND = 1.7  # the part of the picture that is worked on, in face cut-outs
WORK = 3.5  # a bigger face is worked on at this many pixels per unit of the 112 a face cut-out measures, and the layer enlarged
PHONE = 77.0 / 1024.0  # pixels per degree of view, per pixel of the photo's longer side: the photo filling a phone's screen
REDRAWN = 3.0  # steps of 255: more broad change than this in a face means that it was redrawn, not covered with grain
EDGE = 10.0  # the layer fades out over this many units (of the 112 a face cut-out measures) at the rim of the cut-out


def _tensor(rgb):
    return torch.from_numpy(np.asarray(rgb, np.float32) / 255.0).permute(2, 0, 1)[None]


def _square(points, shape):
    """The part of the picture round the face: top, bottom, left, right."""
    there = fit(points)
    back = np.linalg.inv(there[:, :2])
    cx, cy = back @ (np.array([56.0, 56.0]) - there[:, 2])
    half = 56.0 * AROUND * float(np.sqrt(abs(np.linalg.det(back))))
    h, w = shape
    return max(0, int(cy - half)), min(h, int(cy + half) + 1), max(0, int(cx - half)), min(w, int(cx + half) + 1)


def _share(points, shape):
    """1 inside the face cut-out, fading to 0 at its rim (H x W)."""
    there = fit(points)
    ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    u = there[0, 0] * xs + there[0, 1] * ys + there[0, 2]
    v = there[1, 0] * xs + there[1, 1] * ys + there[1, 2]
    inside = np.minimum(np.minimum(u, 112.0 - u), np.minimum(v, 112.0 - v))
    t = np.clip(inside / EDGE, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _blur(v, sigma):
    reach = max(1, math.ceil(3.0 * sigma))
    t = torch.arange(-reach, reach + 1, dtype=v.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, 1, -1)
    v = F.pad(v, (reach,) * 4, mode="replicate")
    return F.conv2d(F.conv2d(v, k), k.transpose(2, 3))


def _look(x, row, rng):
    """The face as the next tool may get it: uploaded, blurred, filtered, mirrored; and found a little off."""
    p = torch.from_numpy(rng.random(T.P_LEN).astype(np.float32))
    roll = rng.random()
    if roll < 0.65:
        x = T.upload(x, p)
    elif roll < 0.75:
        x = T.gaussian_blur(x, 0.3 + 1.5 * float(p[0]))
    if rng.random() < 0.3:
        x = T.color(x, torch.from_numpy(rng.random(T.P_LEN).astype(np.float32)))
    row = np.array(row, np.float64)
    if rng.random() < 0.3:
        x, row = x.flip(-1), mirrored(row, x.shape[-1])
    row[4:14] += rng.normal(0.0, 0.025 * float(np.hypot(row[4] - row[6], row[5] - row[7])), 10)
    row[:4] += rng.normal(0.0, 0.04, 4) * [row[2], row[3], row[2], row[3]]
    return x.clamp(0, 1), row


def _way(reader, rng):
    """One of the ways this recogniser may be handed the face."""
    if "box" in reader.ways and rng.random() < 0.4:
        return "box"
    return "single" if rng.random() < 0.45 else "careful"


def practise(original, picture, row, readers, steps=300, limit=10.0, plain=5.0, tint=8.0, fine=1.0, looks=1, lr=0.12, seed=0,
             goal=-1.0, quiet=0.0, grain=8.0, progress=None):
    """`picture` with the face layer added (uint8, same size).

    original  the untouched photo: whose face it really is
    picture   what the layer is added to
    row       where the face is (box and five points, in picture pixels: cloak.real.faces.FaceSpotter)
    readers   the recognisers to practise on
    limit, plain, tint   how far brightness may move where the face is busy / smooth, and colour (steps of 255)
    fine      how fine the layer's grid is: 1 = as fine as a 112 pixel cut-out of the face
    goal      stop pushing a recogniser's likeness to the real code below this
    quiet     above 0: be as hard to see as possible while the goal is met (1 = the usual pace of the squeeze)
    grain     nothing broader than this many units (of the 112 a face cut-out measures) is changed
    """
    if not 3.0 <= grain <= 12.0:
        raise ValueError("grain must be 3 to 12: a broader layer redraws the face instead of covering it")
    if original.shape != picture.shape:
        raise ValueError("the photo and the picture must have the same size")
    top, bottom, left, right = _square(points_of(row), original.shape[:2])
    clean, base = _tensor(original[top:bottom, left:right]), _tensor(picture[top:bottom, left:right])
    here, full = moved(row, -left, -top), clean.shape[-2:]
    per = 1.0 / float(np.sqrt(np.linalg.det(fit(points_of(here))[:, :2])))  # picture pixels per unit of the 112 pixel cut-out
    if per > WORK:  # recognisers see nothing finer, so a big face is worked on at a smaller size
        size = tuple(round(v * WORK / per) for v in full)
        clean, base = (F.interpolate(t, size=size, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1) for t in (clean, base))
        here = np.array(here, np.float64)
        here[[0, 2, 4, 6, 8, 10, 12]] *= size[1] / full[1]
        here[[1, 3, 5, 7, 9, 11, 13]] *= size[0] / full[0]
    h, w = clean.shape[-2:]
    share = torch.from_numpy(_share(points_of(here), (h, w)))[None, None]
    shrunk = h / full[0]
    per = 1.0 / float(np.sqrt(np.linalg.det(fit(points_of(here))[:, :2])))
    with torch.no_grad():  # what is busy is judged at the same size for every face, however big it is in the picture
        small = F.interpolate(clean, size=(max(24, round(h / per)), max(24, round(w / per))), mode="bilinear", align_corners=False, antialias=True)
        busy = F.interpolate(busy_map(small), size=(h, w), mode="bilinear", align_corners=False)
        light = (plain + (limit - plain) * busy) * share / 255.0
        colour = torch.full_like(light, tint / 255.0) * share
    cell = max(1.0, per / fine)  # picture pixels per grid cell
    grid = (max(4, round(h / cell)), max(4, round(w / cell)))
    rng = np.random.default_rng(seed)
    raw = torch.from_numpy(rng.normal(0.0, 0.3, (1, 3, *grid)).astype(np.float32)).requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    slow = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)
    with torch.no_grad():  # the real codes: the untouched face, read each way
        real = [{way: r.code(clean, here, way) for way in r.ways} for r in readers]

    def layer():
        y, cb, cr = torch.tanh(F.interpolate(raw, size=(h, w), mode="bicubic", align_corners=False)).split(1, 1)
        y, cb, cr = y * light, cb * colour, cr * colour
        # half of a wave as long as `grain` goes, nearly all of a longer one; then the limits are laid on again
        y, cb, cr = (torch.maximum(torch.minimum(v - _blur(v, 0.1875 * grain * per), most), -most) for v, most in ((y, light), (cb, colour), (cr, colour)))
        return torch.cat([y + 1.402 * cr, y - 0.344 * cb - 0.714 * cr, y + 1.772 * cb], 1)

    eye, squeeze = None, 0.03
    if quiet > 0:
        phone = PHONE * max(original.shape[:2]) * shrunk  # as large as on a phone's screen, and zoomed in twice
        hide = hiding(np.rint(clean[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        eye = Eye(clean, share, torch.from_numpy(np.asarray(hide, np.float32))[None, None], views=(phone, phone / 2.0))
    likeness = None
    for step in range(1, steps + 1):
        opt.zero_grad()
        now = (base + layer()).clamp(0, 1)
        total = 0.0
        for _ in range(looks):
            look, found = _look(now, here, rng)
            wide, ways = float(rng.uniform(0.94, 1.10)), [_way(r, rng) for r in readers]
            each = torch.stack([(r.code(look, found, way, wide) * real[i][way]).sum() for i, (r, way) in enumerate(zip(readers, ways))])
            pushed = each.clamp(min=goal)
            total = total + (0.5 * pushed.mean() + 0.5 * pushed.max()) / looks
            now_like = [float(v) for v in each]
            likeness = now_like if likeness is None else [0.9 * a + 0.1 * b for a, b in zip(likeness, now_like)]
        if eye is not None:
            seen = sum((m + m * m) * share for m in eye.seen((clean + layer()).clamp(0, 1))) / len(eye.views)  # 1 = just noticeable
            total = total + squeeze * seen.sum() / share.sum()
            met = max(likeness) <= goal + 0.05
            squeeze = min(30.0, max(1e-3, squeeze * (1.0 + 0.04 * quiet if met else 1.0 / (1.0 + 0.06 * quiet))))
        total.backward()
        opt.step()
        slow.step()
        if progress is not None:
            progress(step, steps, likeness)
    with torch.no_grad():
        added = layer()
        if added.shape[-2:] != full:
            added = F.interpolate(added, size=full, mode="bicubic", align_corners=False)
        added = added[0].permute(1, 2, 0).numpy() * 255.0
    out = picture.astype(np.float32)
    out[top:bottom, left:right] += added
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def change(original, protected, row):
    """(dB, average change of a channel) inside the face cut-out only, where the layer is."""
    share = _share(points_of(row), original.shape[:2])[..., None]
    off = protected.astype(np.float64) - original
    whole = 3.0 * share.sum()
    return float(10 * np.log10(255.0**2 / max(float((off**2 * share).sum() / whole), 1e-9))), float((np.abs(off) * share).sum() / whole)


def redrawn(original, protected, row):
    """How far the layer shades or draws, not just roughens: the largest change of brightness (steps of 255) in the
    face cut-out that is left when everything finer than an eyebrow is smoothed away."""
    share = _share(points_of(row), original.shape[:2])
    per = 1.0 / float(np.sqrt(np.linalg.det(fit(points_of(row))[:, :2])))
    off = (protected.astype(np.float32) - original.astype(np.float32)) @ np.array([0.299, 0.587, 0.114], np.float32)
    return float((_blur(torch.from_numpy(off)[None, None], 3.0 * per)[0, 0].abs().numpy() * share).max())


def side_by_side(original, protected, row, height=520):
    """A picture of the face before and after, for people to look at."""
    top, bottom, left, right = _square(points_of(row), original.shape[:2])
    parts = [Image.fromarray(p[top:bottom, left:right]) for p in (original, protected)]
    parts = [p.resize((max(1, round(p.width * height / p.height)), height), Image.LANCZOS) for p in parts]
    page = Image.new("RGB", (sum(p.width for p in parts) + 8, height), "white")
    page.paste(parts[0], (0, 0))
    page.paste(parts[1], (parts[0].width + 8, 0))
    return page
