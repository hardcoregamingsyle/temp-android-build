"""A second, very faint noise layer against the sticker button's "main subject" finder.

The cut-out AIs' noise (engine.py) leaves the finder alone: in the measured strong
picture it still found 97-100% of the person after every edit. This pass deals with
the finder on its own, on top of whatever picture it is given: one brightness value
per pixel, at most `limit` steps of 255 (2), and `plain` steps (1) on smooth
background (walls, road, sky), where the eye is quickest to catch a pattern.

What was measured (results/research/round1_screening.md, 25 Dec 2026; the bench is
tests/finder_layer.py): the finder it practised on loses the person in the picture as
it is, after JPEG down to quality 50, after resizing and after mild filters. It finds
the person again after a crop, a mirror, a border, a turn, a strong denoiser, and when
it is fed another input size than its own 320 x 320. So it guards the photo as it was
posted, against this finder; it is no general shield. Blind viewers could not tell a
picture with only this layer from the original (one sample photo, limits 2 and 1).

It is quick (150 looks through a 4.7 MB model) next to the hours the cut-out AIs
take, so it runs after them.

`reframe=True` practises on moved looks as well: crops, a mirror, small turns, borders and
other input sizes, two looks per step (400 steps), and lets the noise be stronger (`busiest`,
8) where the person is busiest (hair, patterned cloth) and hides it. On the strong picture of
sample photo 1 the finder then still made a good outline after 4 of 33 edits instead of 12.

A list of finders (cloak/real/more_finders.py, people.py, crowd.py) makes every look go through one of them,
drawn at random, so the noise cannot lean on one model's own weak spots. With `even=True` every look
pushes equally hard, whatever scale its finder scores on, and finders that still see much of the
person are drawn more often than those that have long lost sight of it.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import transforms as T
from .perturbation import busy_map
from .scrubbed import scrubbed

PLAIN_LOOKS = 0.3  # share of the practice looks at the picture as it is; the rest go through the app-upload edit
# other sizes a finder may be fed, by its own size: (from, up to but not including, unit)
SIZES = {320: (7, 18, 32), 384: (8, 16, 32), 520: (10, 21, 32), 1024: (10, 17, 64)}
RIM = 8  # pixels round the person that keep the full limit
SPARE = 0.2  # even=True: what a finder that sees nothing of the person any more still counts when the next one is drawn
SURE = 2.0  # the finder's raw score on the person is pushed below minus this (a 12% "yes")
# with reframe=True: the shares of looks as it is / only uploaded / moved (6 in 10 of those uploaded as well),
# and of looks shrunk for the finder another way than its own
MOVED_LOOKS = dict(plain=0.15, upload=0.30, upload_moved=0.6, other_shrink=0.6)
CLEANER = 8.0, 18.0  # with cleaned=: how strong the noise remover may be (10 is usual, 15 strong)


def _working_size(shape, canvas):
    h, w = shape[:2]
    scale = canvas / max(h, w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def _small(rgb, size):
    """The picture at the working size, as a 1 x 3 x h x w tensor in 0..1 (the way the engine shrinks it)."""
    nh, nw = size
    img = Image.fromarray(rgb) if rgb.shape[:2] == (nh, nw) else Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC)
    return torch.from_numpy(np.array(img, np.float32) / 255.0).permute(2, 0, 1)[None]


def limit_map(clean, you, limit, plain, free=None, busiest=None, most=None):
    """How far each pixel may move, in 0..1 units (1 x 1 x h x w).

    The person and a rim round it: `limit`, rising to `busiest` (when given) where the
    person is busy (hair, patterned cloth). Background: `plain` where it is smooth,
    up to `limit` where it is busy. `free` (same shape, 0..1) scales it: 0 keeps a
    pixel exactly as it is (a shielded face). `most` (same shape) is a ceiling in steps.
    """
    with torch.no_grad():
        busy = busy_map(clean)
        near_you = F.max_pool2d(you, 2 * RIM + 1, stride=1, padding=RIM)
        room = min(plain, limit) + (limit - min(plain, limit)) * busy
        room = torch.where(near_you > 0, torch.full_like(room, limit), room)
        if busiest is not None and busiest > limit:
            room = torch.where(you > 0, limit + (busiest - limit) * busy, room)
        if free is not None:
            room = room * free.clamp(0, 1)
        if most is not None:
            room = torch.minimum(room, most)
    return room / 255.0


def _another_shrink(rng, own=320):
    """Another way an app may bring a photo to its finder: another filter, another size (see SIZES;
    a finder whose own size is not listed there takes no other)."""
    mode = ("bilinear", "bicubic", "area")[int(rng.integers(0, 3))]
    side = own
    if rng.random() >= 0.25 and own in SIZES:
        low, high, unit = SIZES[own]
        side = int(rng.integers(low, high)) * unit
    smooth = rng.random() < 0.85

    def shrink(t):
        if mode == "area":
            return F.interpolate(t, size=(side, side), mode="area")
        return F.interpolate(t, size=(side, side), mode=mode, align_corners=False, antialias=smooth).clamp(0, 1)
    return shrink


def _crop(look, mask, rng):
    """A random crop (three in ten: a tight one round the person) that keeps at least a third of the person."""
    h, w = look.shape[-2:]
    you = mask[:, :1].clamp(max=1)  # (the face, marked 2, counts like the rest; further maps are only taken along)
    whole = float(you.sum())
    ys, xs = torch.nonzero(mask[0, 0] > 0, as_tuple=True)
    for _ in range(4):
        if rng.random() < 0.3:
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            up, down = rng.random(2) * 0.25 * (y1 - y0)
            back, on = rng.random(2) * 0.25 * (x1 - x0)
            top, bottom, left, right = max(0, int(y0 - up)), min(h, int(y1 + down)), max(0, int(x0 - back)), min(w, int(x1 + on))
        else:
            ch, cw = round(h * (0.55 + 0.45 * rng.random())), round(w * (0.55 + 0.45 * rng.random()))
            top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
            bottom, right = top + ch, left + cw
        if float(you[..., top:bottom, left:right].sum()) >= 0.35 * whole:
            return look[..., top:bottom, left:right], mask[..., top:bottom, left:right]
    return look, mask


def _moved(look, mask, rng):
    """The picture framed another way, and the person's outline moved with it."""
    if rng.random() < 0.8 and float(mask[:, :1].sum()) > 0:
        look, mask = _crop(look, mask, rng)
    if rng.random() < 0.25:
        look, mask = look.flip(-1), mask.flip(-1)
    if rng.random() < 0.2:
        angle = math.radians((rng.random() * 2 - 1) * 10.0)
        h, w = look.shape[-2:]
        cos, sin = math.cos(angle), math.sin(angle)
        theta = torch.tensor([[[cos, -sin * h / w, 0.0], [sin * w / h, cos, 0.0]]], dtype=look.dtype)
        grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
        inside = F.grid_sample(torch.ones(1, 1, h, w), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        corners = float(rng.random() < 0.5)  # black or white
        look = F.grid_sample(look, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + (1 - inside) * corners
        mask = F.grid_sample(mask, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    if rng.random() < 0.25:
        h, w = look.shape[-2:]
        pads = [int(rng.random() * 0.3 * side) for side in (w, w, h, h)]  # left, right, top, bottom
        kind = rng.random()
        colour = [0.004] * 3 if kind < 0.4 else [1.0] * 3 if kind < 0.7 else [float(v) for v in rng.random(3)]
        frame = torch.tensor(colour, dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, h + pads[2] + pads[3], w + pads[0] + pads[1]).clone()
        frame[..., pads[2] : pads[2] + h, pads[0] : pads[0] + w] = look
        look, mask = frame, F.pad(mask, pads)
    return look.float(), mask.float()


def _tap_on(mask, rng):
    """A tap somewhere on the person: (across, down) as shares of the picture."""
    ys, xs = torch.nonzero(mask[0, 0] > 0.5, as_tuple=True)
    if not len(ys):
        return 0.5, 0.5
    i = int(rng.integers(0, len(ys)))
    return (int(xs[i]) + 0.5) / mask.shape[-1], (int(ys[i]) + 0.5) / mask.shape[-2]


def practise(original, picture, you, finder, steps=150, limit=2.0, plain=1.0, free=None, seed=0, progress=None, canvas=1024, lr=0.1,
             reframe=False, busiest=None, looks=1, even=False, most=None, face=None, cleaned=0.0):
    """`picture` with the finder layer added (uint8, same size).

    original  the untouched photo (uint8, H x W x 3): what hides noise is judged on it
    picture   what the layer is added to: the untouched photo, or one that already
              carries the cut-out AIs' noise (same size)
    you       where the person is (bool, H x W)
    finder    the finder to practise on (cloak.real.u2netp.Finder), or a list of them
    free      optional H x W array in 0..1: the share of the limit each pixel may
              use; 0 = stays exactly as it is
    reframe   also practise on crops, mirrors, turns, borders and other input sizes
    busiest   the limit where the person is busiest (None: `limit` everywhere on the person)
    looks     looks averaged in every step
    even      every look pushes equally hard; finders that still see the person come up more often
    most      optional H x W array: no pixel changes by more than this many steps of 255
    face      optional outline of the face (bool, H x W): cut-out AIs made with face=True (pointed.py) are then
              also asked for the face alone
    cleaned   the share of looks that go through a real noise remover last (scrubbed.py)
    progress  called as progress(step, steps) after every step
    """
    if original.shape != picture.shape or original.shape[:2] != you.shape:
        raise ValueError("the photo, the picture and the person's outline must have the same size")
    if steps < 1 or limit <= 0:
        return picture.copy()
    finders = list(finder) if isinstance(finder, (list, tuple)) else [finder]
    size = _working_size(original.shape, canvas)
    clean, base = _small(original, size), _small(picture, size)
    mask = torch.from_numpy(np.array(Image.fromarray(you.astype(np.uint8) * 255).resize(size[::-1], Image.NEAREST), np.float32) / 255.0)[None, None]
    share = None
    if free is not None:
        share = torch.from_numpy(np.array(Image.fromarray(np.clip(np.asarray(free, np.float32), 0, 1), "F").resize(size[::-1], Image.BILINEAR), np.float32))[None, None]
    ceiling = None
    if most is not None:
        ceiling = torch.from_numpy(np.array(Image.fromarray(np.asarray(most, np.float32), "F").resize(size[::-1], Image.BILINEAR), np.float32))[None, None]
    room = limit_map(clean, mask, float(limit), float(plain), share, busiest, ceiling)
    outline = mask  # 1 where the person is (and 2 on the face): moved along with every look
    if face is not None:
        if face.shape != you.shape:
            raise ValueError("the photo and the face's outline must have the same size")
        outline = mask * (1 + torch.from_numpy(np.array(Image.fromarray(np.asarray(face).astype(np.uint8) * 255).resize(size[::-1], Image.NEAREST), np.float32) / 255.0)[None, None])
    rng = np.random.default_rng(seed)
    raw = torch.zeros((1, 1, *size), requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    left = np.ones(len(finders))  # the share of the person each finder saw in its latest looks
    for step in range(1, steps + 1):
        opt.zero_grad()
        now = (base + torch.tanh(raw) * room).clamp(0, 1)
        loss, pull = 0.0, torch.zeros_like(raw)
        for _ in range(looks):
            if even:
                now = (base + torch.tanh(raw) * room).clamp(0, 1)
            look, who, shrink = now, outline, None
            if len(finders) == 1:
                which = 0
            elif even:
                which = int(rng.choice(len(finders), p=(left + SPARE) / (left + SPARE).sum()))
            else:
                which = int(rng.integers(0, len(finders)))
            eye = finders[which]
            roll = rng.random()
            if not reframe:
                uploaded = roll >= PLAIN_LOOKS
            elif roll >= MOVED_LOOKS["plain"] + MOVED_LOOKS["upload"]:
                look, who = _moved(look, who, rng)
                uploaded = rng.random() < MOVED_LOOKS["upload_moved"]
            else:
                uploaded = roll >= MOVED_LOOKS["plain"]
            if uploaded:
                look = T.upload(look, torch.from_numpy(rng.random(T.P_LEN).astype(np.float32)))
            if cleaned and rng.random() < cleaned:
                look = scrubbed(look, CLEANER[0] + (CLEANER[1] - CLEANER[0]) * rng.random())
            own = getattr(eye, "own_ways", False)  # a face finder (cloak/real/face_finders.py) or a cut-out AI (pointed.py): shrinks and counts by itself
            on_face = None
            if face is not None:
                on_face, who = (who > 1.5).float(), who.clamp(max=1)
            if own:
                eye.outline = who
                if on_face is not None:
                    eye.face = on_face
            elif reframe and rng.random() < MOVED_LOOKS["other_shrink"]:
                shrink = _another_shrink(rng, eye.side)
            if getattr(eye, "tapped", False):
                eye.tap = _tap_on(who, rng)
            score = eye.score(look) if shrink is None else eye.score_at(shrink(look))
            if own:
                part, still = eye.against(score)
            else:
                seen = F.interpolate(who, size=score.shape[-2:], mode="area")
                part = (F.relu(score + SURE) * seen).sum() / (seen.sum() + 1.0)
                still = ((score > 0) * seen).sum() / (seen.sum() + 1.0)
            if not part.requires_grad:
                continue  # nothing of the person (or of the face) is left in this look: nothing to learn from it
            if even:
                way = torch.autograd.grad(part, raw)[0]
                pull += way / (way.abs().mean() + 1e-20) * min(1.0, float(part)) / looks  # (the last bit of the way is taken gently)
                left[which] += 0.2 * (float(still) - left[which])
            else:
                loss = loss + part / looks
        if even:
            raw.grad = pull
        elif torch.is_tensor(loss):
            loss.backward()
        opt.step()
        if progress is not None:
            progress(step, steps)
    with torch.no_grad():
        field = torch.tanh(raw) * room
        full = tuple(original.shape[:2])
        if full != size:
            # stretch the NOISE, never the picture; stretching overshoots at sharp turns, so the limit is laid on again
            top = F.interpolate(room, size=full, mode="bilinear", align_corners=False)
            field = F.interpolate(field, size=full, mode="bicubic", align_corners=False, antialias=True)
            field = torch.maximum(torch.minimum(field, top), -top)
        added = field[0, 0].numpy() * 255.0
    if free is not None:
        # a part that must stay as it is stays exactly so, also where shrinking and stretching the limit spilled over its edge
        added = added * (np.asarray(free) > 0)
    return np.clip(np.rint(picture.astype(np.float32) + added[..., None]), 0, 255).astype(np.uint8)
