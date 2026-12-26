"""The fast way: one small network looks at a photo once and draws all the noise in one go.

The slow way (engine.py, finder_pass.py) practises from scratch on every photo, hundreds of
times, against big AIs: over an hour a photo on a laptop. Here that practice is done once, on
thousands of public photos (tests/painter_train.py), and this network keeps what it learned.
A photo then costs one pass through it: no AI is asked, none has to be on the device.

The noise is held by the same rule as before: every pixel has an allowance, small where the
photo is smooth and larger where its own detail hides a change (allowance()). A painter with several
textures lays them out in fake patches, anew for every photo; with one texture the patches differ in their shifts (patches.py). Everything here is
made of plain operations, so the whole of it can be exported and run on a phone.
"""
from __future__ import annotations

import secrets

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .patches import CELL, lay
from .perturbation import budget_map
from .transforms import luma

CANVAS = 1024  # the photo's longer side while the noise is drawn
UNIT = 32  # sides of the network's input are multiples of this
STRENGTH = "3-16"  # the allowance, in steps of 255: on a smooth place, on the busiest
CHROMA = 0.25  # share of the noise's colour that is kept, the rest becomes brightness


class Even(nn.Module):
    """Brings the channels of every pixel to the same overall size (steadies the practice)."""

    def __init__(self, channels):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x):
        return x * self.gain / torch.sqrt((x * x).mean(1, keepdim=True) + 1e-6)


class Block(nn.Module):
    """Looks round every pixel, then thinks about it on its own; added to what was there."""

    def __init__(self, channels, reach=5, wider=2):
        super().__init__()
        self.around = nn.Conv2d(channels, channels, reach, padding=reach // 2, groups=channels)
        self.even = Even(channels)
        self.up, self.down = nn.Conv2d(channels, wider * channels, 1), nn.Conv2d(wider * channels, channels, 1)
        self.say = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x):
        return x + self.say * self.down(F.relu(self.up(self.even(self.around(x)))))


def repeated(tile, size):
    """The tile side by side until it covers `size`."""
    return tile.repeat(1, 1, *(-(-n // t) for n, t in zip(size, tile.shape[-2:])))[..., : size[0], : size[1]]


def laid(tiles, plan, size):
    """The textures (kinds x channels x t x t) where the layout has them; without a layout the first one, side by side."""
    if plan is None:
        return repeated(tiles[:1], size)
    t, which = tiles.shape[-1], plan.which
    y, x = np.arange(size[0])[:, None], np.arange(size[1])[None]
    at = (plan.kind[which] * t + (y + plan.down[which]) % t) * t + (x + plan.over[which]) % t
    return tiles.transpose(0, 1).reshape(tiles.shape[1], -1)[:, torch.from_numpy(at.ravel())].reshape(1, -1, *size)


def mixed(bank, plan, much):
    """Every cell of 4 x 4 pixels gets its own mixture of the textures in the bank (mix x 48 x t x t): much says how much of each
    (1 x mix x h x w). Returns 1 x 48 x h x w. (Cells at the same place of the tile are done together, as one matrix product.)"""
    (mix, deep, t, _), (h, w) = bank.shape, much.shape[-2:]
    y, x = np.arange(h)[:, None], np.arange(w)[None]
    down, over = (0, 0) if plan is None else (plan.down[plan.which], plan.over[plan.which])
    at = (((y + down) % t) * t + (x + over) % t).ravel()
    order, count = np.argsort(at, kind="stable"), np.bincount(at, minlength=t * t)
    most, first = int(count.max()), np.cumsum(count) - count
    slot = at[order] * most + np.arange(h * w) - first[at[order]]  # the cells of every place side by side, filled up to the same number
    asked = much.new_zeros(t * t * most, mix).index_copy(0, torch.from_numpy(slot), much[0].flatten(1).t()[torch.from_numpy(order)])
    found = torch.bmm(asked.view(t * t, most, mix), bank.flatten(2).permute(2, 0, 1)).view(-1, deep)
    back = np.empty_like(slot)
    back[order] = slot
    return found[torch.from_numpy(back)].t().reshape(1, deep, h, w)


class Painter(nn.Module):
    """photo (1 x 3 x h x w, 0..1; h and w multiples of UNIT) and its allowance -> the noise, within +-1 of it."""

    def __init__(self, width=48, depths=(2, 3, 4, 5), tile=64, skin=0, kinds=1, level=0, mix=0):
        super().__init__()
        self.kinds = kinds  # so many textures; each has its own `wall` and `skin`
        # 1: the network's own answer may not be the same in every cell of 4 x 4 pixels (stripes: the first thing it falls for);
        # more: nor in all cells of a square of so many cells
        self.level = level
        self.only_skin = False  # (while only the skin is taught, the network is silent and is not asked)
        sizes = [width, 2 * width, 4 * width, 6 * width]  # at a quarter, an eighth, a 16th and a 32nd of the photo
        self.plan = dict(width=width, depths=tuple(depths), tile=tile, **({"skin": skin} if skin else {}), **({"kinds": kinds} if kinds > 1 else {}), **({"level": level} if level else {}), **({"mix": mix} if mix else {}))
        self.enter = nn.Conv2d(4 * 16, width, 3, padding=1)
        self.down = nn.ModuleList(nn.Sequential(*(Block(c) for _ in range(n))) for c, n in zip(sizes, depths))
        self.shrink = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(sizes, sizes[1:]))
        self.grow = nn.ModuleList(nn.Conv2d(b, a, 1) for a, b in zip(sizes, sizes[1:]))
        self.up = nn.ModuleList(nn.Sequential(*(Block(c) for _ in range(n))) for c, n in zip(sizes, depths[:-1]))
        self.wall = nn.Parameter(torch.randn(kinds, width, tile, tile) * 0.02)  # a pattern of its own, repeated over the whole photo: what helps on every photo
        self.even = Even(width)
        self.leave = nn.Conv2d(width, mix or 3 * 16, 3, padding=1)
        nn.init.normal_(self.leave.weight, std=0.001 if mix else 0.01)
        nn.init.zeros_(self.leave.bias)
        # and a pattern laid over the answer itself, repeated every `skin` pixels: the quickest thing to learn
        self.skin = nn.Parameter(torch.randn(kinds, 3 * 16, skin // 4, skin // 4) * 0.1) if skin else None
        # with a bank of so many textures the network does not draw pixels, it says how much of each texture every cell gets
        self.bank = nn.Parameter(torch.randn(mix, 3 * 16, skin // 4, skin // 4)) if mix else None

    def forward(self, photo, room, plan=None):
        if self.only_skin:
            return F.pixel_shuffle(laid(self.skin, plan, tuple(n // 4 for n in photo.shape[-2:])), 4)
        x = F.pixel_unshuffle(torch.cat((photo * 2 - 1, room * (255 / 16)), 1), 4)
        x, kept = self.enter(x), []
        for i, blocks in enumerate(self.down):
            x = blocks(x if i == 0 else self.shrink[i - 1](x))
            kept.append(x)
        for i in range(len(self.up) - 1, -1, -1):
            x = kept[i] + F.interpolate(self.grow[i](x), scale_factor=2.0, mode="nearest")
            if i == 0:
                x = x + laid(self.wall, plan, x.shape[-2:])
            x = self.up[i](x)
        x = self.leave(self.even(x))
        if self.level == 1:
            x = x - x.mean((2, 3), keepdim=True)
        elif self.level:
            n = min(self.level // 2, min(x.shape[-2:]) - 1)
            x = x - F.avg_pool2d(x, 2 * n + 1, 1, n, count_include_pad=False)
        if self.bank is not None:
            x = mixed(self.bank, plan, x)
        return F.pixel_shuffle(x if self.skin is None else x + laid(self.skin, plan, x.shape[-2:]), 4)


class Held(torch.autograd.Function):
    """tanh, but the way back stays open: where it is flat, a pull that leads away from the limit still arrives.
    (With the plain one a painter ran into its limits within a minute and learned nothing from then on.)"""

    OPEN = 0.5

    @staticmethod
    def forward(ctx, raw):
        held = torch.tanh(raw)
        ctx.save_for_backward(raw, held)
        return held

    @staticmethod
    def backward(ctx, pull):
        raw, held = ctx.saved_tensors
        slope = 1.0 - held * held
        return pull * torch.where(pull * raw > 0, slope.clamp(min=Held.OPEN), slope)


def allowance(photo, strength=STRENGTH):
    """How far each pixel may move, in 0..1 units (1 x 1 x h x w)."""
    return budget_map(photo, torch.ones_like(photo[:, :1]), strength)


def new_plan(net, photo, seed):
    """Another layout for this photo (patches.py): where its fake patches lie, and how far each texture is shifted."""
    return lay(*(-(-n // UNIT) * UNIT // CELL for n in photo.shape[-2:]), net.kinds, seed)


def drawn(net, photo, room, plan=None):
    """The noise for a photo of any size up to CANVAS: (noise in 0..1 units, the network's raw answer)."""
    h, w = photo.shape[-2:]
    spare = (0, -w % UNIT, 0, -h % UNIT)
    raw = net(F.pad(photo, spare, mode="replicate"), F.pad(room, spare, mode="replicate"), plan)[..., :h, :w].float()
    noise = Held.apply(raw)
    noise = (1.0 - CHROMA) * luma(noise) + CHROMA * noise
    return noise * room, raw


def working_copy(rgb, canvas=CANVAS):
    """The photo with its longer side at `canvas`, as a 1 x 3 x h x w tensor in 0..1."""
    h, w = rgb.shape[:2]
    scale = canvas / max(h, w)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    small = rgb if size == (w, h) else np.asarray(Image.fromarray(rgb).resize(size, Image.BICUBIC))
    return torch.from_numpy(np.array(small, np.float32) / 255.0).permute(2, 0, 1)[None]


def paint(net, rgb, more=1.0, seed=None):
    """The protected photo (uint8, same size). `more`: times the allowance (below 1 gentler, above 1 stronger).
    seed: of the layout of the fake patches; not given: a secret one, as on the phone."""
    with torch.no_grad():
        photo = working_copy(rgb)
        room = allowance(photo) * more
        noise, _ = drawn(net, photo, room, new_plan(net, photo, secrets.randbits(64) if seed is None else seed))
        return laid_on(rgb, noise, room)


def laid_on(rgb, noise, room):
    """The photo in its own size with the noise that was drawn at the canvas's size."""
    full = rgb.shape[:2]
    if tuple(noise.shape[-2:]) != tuple(full):
        # the NOISE is stretched, never the photo; stretching overshoots at sharp turns, so the allowance is laid on again
        top = F.interpolate(room, size=full, mode="bilinear", align_corners=False)
        noise = F.interpolate(noise, size=full, mode="bicubic", align_corners=False, antialias=True)
        noise = torch.maximum(torch.minimum(noise, top), -top)
    return np.clip(np.rint(rgb.astype(np.float32) + noise[0].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)


def save(net, path, **notes):
    torch.save({"plan": net.plan, "strength": STRENGTH, "notes": notes, "weights": {k: v.detach().half() for k, v in net.state_dict().items()}}, path)


def load(path):
    """(the network, its notes), read as data only."""
    kept = torch.load(path, map_location="cpu", weights_only=True)
    if kept["strength"] != STRENGTH:
        raise ValueError(f"this network was made for the allowance {kept['strength']}, not {STRENGTH}")
    net = Painter(**kept["plan"])
    net.load_state_dict({k: v.float() for k, v in kept["weights"].items()})
    return net, kept["notes"]
