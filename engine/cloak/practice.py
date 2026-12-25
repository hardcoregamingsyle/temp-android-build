"""Tiny practice cut-out AIs, trained on drawn pictures.

They let the whole method be tested on this machine. They are NOT Meta's model:
beating them shows the machinery works, and nothing about Instagram.
Training happens in memory; no pictures or model files are saved.

Three very different designs are provided, so that "does it work on an AI it
never saw" can be asked properly: a U-Net, a dilated network and a small
transformer.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import transforms as T
from .engine import to_canvas
from .removers import crop_to
from .surrogates import Segmenter

DATA = 160  # size the practice pictures are stored at


def _colour(rng):
    return [int(v) for v in rng.integers(20, 236, 3)]


def _fill(img, mask, rng):
    """Paint a mask with a shaded, sometimes striped, colour."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a, b = np.array(_colour(rng), np.float32), np.array(_colour(rng), np.float32)
    angle = rng.uniform(0, np.pi)
    ramp = (xx * np.cos(angle) + yy * np.sin(angle)) / max(h, w)
    if rng.random() < 0.3:
        mix = (np.sin(ramp * rng.uniform(30, 90)) > 0).astype(np.float32) * 0.5
    else:
        mix = np.clip(ramp * 0.8, 0, 1)
    paint = a + (b - a) * mix[..., None]
    img[mask] = paint[mask]


def _blob(h, w, cx, cy, r, rng):
    n = int(rng.integers(5, 12))
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 0.5, n)
    radii = r * rng.uniform(0.7, 1.25, n)
    pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    return mask.astype(bool)


def practice_photo(rng, h=256, w=320):
    """(rgb uint8, subject mask, [mask of every object], face mask or None).

    The subject is the biggest object.
    """
    base = rng.uniform(40, 215, 3).astype(np.float32)
    low = rng.normal(0, 22, (6, 8, 3)).astype(np.float32)
    img = np.clip(base + cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC), 0, 255)
    short = min(h, w)

    objects = []
    for _ in range(int(rng.integers(1, 5))):
        r = short * rng.uniform(0.05, 0.11)
        mask = _blob(h, w, rng.uniform(r, w - r), rng.uniform(r, h - r), r, rng)
        _fill(img, mask, rng)
        objects.append(mask)

    cx, cy = w * rng.uniform(0.28, 0.72), h * rng.uniform(0.38, 0.62)
    face_mask = None
    if rng.random() < 0.6:  # a person: head, shoulders, face
        head = short * rng.uniform(0.11, 0.17)
        hy = cy - head * 0.9
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (int(cx), int(cy + head * 1.9)), (int(head * 1.8), int(head * 2.1)), 0, 0, 360, 1, -1)
        _fill(img, m.astype(bool), rng)
        face = np.zeros((h, w), np.uint8)
        cv2.ellipse(face, (int(cx), int(hy)), (int(head * 0.85), int(head)), 0, 0, 360, 1, -1)
        skin = np.clip(np.array([205, 160, 130]) + rng.normal(0, 35) + rng.normal(0, 10, 3), 0, 255)
        img[face.astype(bool)] = skin
        for side in (-1, 1):
            cv2.circle(img, (int(cx + side * head * 0.32), int(hy - head * 0.12)), max(1, int(head * 0.09)), (35.0, 25.0, 20.0), -1)
        cv2.ellipse(img, (int(cx), int(hy + head * 0.45)), (int(head * 0.3), max(1, int(head * 0.1))), 0, 0, 360, (150.0, 60.0, 70.0), -1)
        subject = (m | face).astype(bool)
        face_mask = face.astype(bool)
    else:  # an object
        r = short * rng.uniform(0.2, 0.34)
        subject = _blob(h, w, cx, cy, r, rng)
        _fill(img, subject, rng)

    objects = [o & ~subject for o in objects] + [subject]
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, subject, objects, face_mask


# ---------------------------------------------------------------- the networks
INPUTS = 5  # colour (3), clicks, box


def _block(i, o, k=3, stride=1, dilation=1):
    pad = dilation * (k // 2)
    return nn.Sequential(nn.Conv2d(i, o, k, stride, pad, dilation), nn.GroupNorm(4, o), nn.SiLU())


def _up(t, like):
    return F.interpolate(t, size=like.shape[-2:], mode="bilinear", align_corners=False)


class UNet(nn.Module):
    """A very small U-Net with a whole-picture summary at the bottom."""

    def __init__(self, widths=(16, 32, 64), kernel=3):
        super().__init__()
        a, b, c = widths
        self.e1 = _block(INPUTS, a, kernel, 2)
        self.e2 = _block(a, b, 3, 2)
        self.e3 = _block(b, c, 3, 2)
        self.mid = _block(c, c, 3, 2)
        self.summary = nn.Conv2d(c, c, 1)
        self.d3 = _block(c * 2, b)
        self.d2 = _block(b * 2, a)
        self.d1 = _block(a * 2, a)
        self.out = nn.Conv2d(a, 1, 3, padding=1)

    def encode(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        mid = self.mid(e3)
        mid = mid + self.summary(mid.mean(dim=(2, 3), keepdim=True))
        return e1, e2, e3, mid

    def features(self, x):
        return list(self.encode(x)[2:])

    def forward(self, x):
        e1, e2, e3, mid = self.encode(x)
        y = self.d3(torch.cat((_up(mid, e3), e3), 1))
        y = self.d2(torch.cat((_up(y, e2), e2), 1))
        y = self.d1(torch.cat((_up(y, e1), e1), 1))
        return self.out(_up(y, x))


class DilatedNet(nn.Module):
    """No shrinking tower: stays at half size and widens its view with gaps."""

    def __init__(self, width=32):
        super().__init__()
        self.stem = _block(INPUTS, width, 5, 2)
        self.blocks = nn.ModuleList([_block(width, width, 3, 1, d) for d in (1, 2, 4, 8, 4, 1)])
        self.summary = nn.Conv2d(width, width, 1)
        self.out = nn.Conv2d(width, 1, 3, padding=1)

    def features(self, x):
        y, kept = self.stem(x), []
        for i, block in enumerate(self.blocks):
            y = y + block(y)
            if i == 2:
                y = y + self.summary(y.mean(dim=(2, 3), keepdim=True))
            if i in (2, 5):
                kept.append(y)
        return kept

    def forward(self, x):
        return _up(self.out(self.features(x)[-1]), x)


class PatchNet(nn.Module):
    """A small transformer: the picture as a grid of patches that talk."""

    def __init__(self, size=128, patch=8, dim=96, depth=4):
        super().__init__()
        self.grid = size // patch
        self.embed = nn.Conv2d(INPUTS, dim, patch, patch)
        self.pos = nn.Parameter(torch.randn(1, self.grid**2, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, 0.0, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.reduce = _block(dim, 32)
        self.detail = _block(INPUTS, 16, 5, 2)
        self.merge = _block(48, 24)
        self.out = nn.Conv2d(24, 1, 3, padding=1)

    def features(self, x):
        tokens = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        tokens = self.encoder(tokens)
        return [tokens.transpose(1, 2).reshape(x.shape[0], -1, self.grid, self.grid)]

    def forward(self, x):
        coarse = self.reduce(self.features(x)[0])
        detail = self.detail(x)
        y = self.merge(torch.cat((_up(coarse, detail), detail), 1))
        return _up(self.out(y), x)


class _Mixer(nn.Module):
    """One MLP-Mixer layer: patches swap information, then channels do."""

    def __init__(self, tokens, dim):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.across = nn.Sequential(nn.Linear(tokens, tokens // 2), nn.GELU(), nn.Linear(tokens // 2, tokens))
        self.within = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, t):
        t = t + self.across(self.n1(t).transpose(1, 2)).transpose(1, 2)
        return t + self.within(self.n2(t))


class MixerNet(nn.Module):
    """Patches again, but no attention and no convolutions between them."""

    def __init__(self, size=128, patch=8, dim=80, depth=4):
        super().__init__()
        self.grid = size // patch
        self.embed = nn.Conv2d(INPUTS, dim, patch, patch)
        self.layers = nn.ModuleList([_Mixer(self.grid**2, dim) for _ in range(depth)])
        self.reduce = _block(dim, 32)
        self.detail = _block(INPUTS, 16, 5, 2)
        self.merge = _block(48, 24)
        self.out = nn.Conv2d(24, 1, 3, padding=1)

    def features(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)
        for layer in self.layers:
            t = layer(t)
        return [t.transpose(1, 2).reshape(x.shape[0], -1, self.grid, self.grid)]

    def forward(self, x):
        coarse = self.reduce(self.features(x)[0])
        detail = self.detail(x)
        return _up(self.out(self.merge(torch.cat((_up(coarse, detail), detail), 1))), x)


class PyramidNet(nn.Module):
    """Looks at the picture in 1, 4 and 16 big tiles as well as up close."""

    def __init__(self, width=32):
        super().__init__()
        self.stem = _block(INPUTS, 16, 5, 2)
        self.down = _block(16, width, 3, 2)
        self.body = nn.ModuleList([_block(width, width) for _ in range(3)])
        self.bins = nn.ModuleList([nn.Conv2d(width, 10, 1) for _ in range(3)])
        self.fuse = _block(width + 30, width)
        self.merge = _block(width + 16, 24)
        self.out = nn.Conv2d(24, 1, 3, padding=1)

    def _encode(self, x):
        low = self.stem(x)
        y = self.down(low)
        for block in self.body:
            y = y + block(y)
        tiles = [_up(conv(F.adaptive_avg_pool2d(y, n)), y) for n, conv in zip((1, 2, 4), self.bins)]
        return low, y, self.fuse(torch.cat([y, *tiles], 1))

    def features(self, x):
        return list(self._encode(x)[1:])

    def forward(self, x):
        low, _, fused = self._encode(x)
        return _up(self.out(self.merge(torch.cat((_up(fused, low), low), 1))), x)


class _Wide(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.wide = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(4, dim)
        self.mix = nn.Sequential(nn.Conv2d(dim, dim * 2, 1), nn.GELU(), nn.Conv2d(dim * 2, dim, 1))

    def forward(self, x):
        return x + self.mix(self.norm(self.wide(x)))


class BigKernelNet(nn.Module):
    """Wide 7x7 views, one channel at a time (the ConvNeXt idea)."""

    def __init__(self, dim=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(INPUTS, dim, 4, 4), nn.GroupNorm(4, dim))
        self.near = nn.Sequential(_Wide(dim), _Wide(dim))
        self.down = nn.Sequential(nn.GroupNorm(4, dim), nn.Conv2d(dim, dim * 2, 2, 2))
        self.far = nn.Sequential(_Wide(dim * 2), _Wide(dim * 2), _Wide(dim * 2))
        self.detail = _block(INPUTS, 16, 5, 2)
        self.merge = _block(dim * 3 + 16, 32)
        self.out = nn.Conv2d(32, 1, 3, padding=1)

    def features(self, x):
        near = self.near(self.stem(x))
        return [near, self.far(self.down(near))]

    def forward(self, x):
        near, far = self.features(x)
        detail = self.detail(x)
        both = torch.cat((_up(near, detail), _up(far, detail), detail), 1)
        return _up(self.out(self.merge(both)), x)


class ClassicCutter(Segmenter):
    """Not a neural net at all: OpenCV's GrabCut, which groups colours.

    It has no gradients, so nothing can ever practise against it. It is only a
    test of whether protection carries over to something completely different.
    """

    name = "grabcut"

    def logits(self, x, points, box=None):
        size = x.shape[-2:]
        full = np.rint(x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        used = full.sum(2) > 0  # the rest is padding
        nh = int(np.nonzero(used.any(1))[0].max()) + 1 if used.any() else size[0]
        nw = int(np.nonzero(used.any(0))[0].max()) + 1 if used.any() else size[1]
        img = np.ascontiguousarray(full[:nh, :nw, ::-1])
        mask = np.full((nh, nw), cv2.GC_PR_BGD, np.uint8)

        def pixels(left, top, right, bottom):
            return (
                slice(max(0, int(top * size[0])), min(nh, int(np.ceil(bottom * size[0])))),
                slice(max(0, int(left * size[1])), min(nw, int(np.ceil(right * size[1])))),
            )

        if box is not None:
            mask[:] = cv2.GC_BGD
            mask[pixels(*box)] = cv2.GC_PR_FGD
        elif points:
            reach = max(8, int(0.18 * min(nh, nw)))
            for u, v in points:
                cv2.circle(mask, (int(u * size[1]), int(v * size[0])), reach, int(cv2.GC_PR_FGD), -1)
            for u, v in points:
                cv2.circle(mask, (int(u * size[1]), int(v * size[0])), 3, int(cv2.GC_FGD), -1)
        else:  # no prompt: assume the main thing is somewhere in the middle
            mask[int(0.1 * nh) : int(0.9 * nh), int(0.1 * nw) : int(0.9 * nw)] = cv2.GC_PR_FGD
        if box is None:
            mask[:2], mask[-2:], mask[:, :2], mask[:, -2:] = [cv2.GC_BGD] * 4
        out = np.zeros(size, bool)
        kinds = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if kinds.any() and not kinds.all():
            cv2.setRNGSeed(0)
            cv2.grabCut(img, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
            out[:nh, :nw] = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        return torch.from_numpy(np.where(out, 10.0, -10.0).astype(np.float32))[None, None]


# ---------------------------------------------------------------- prompts
def draw_prompts(points, box, size, device="cpu"):
    """Clicks as soft dots and the box as a filled rectangle: (1, 2, size, size)."""
    ax = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size
    gy, gx = torch.meshgrid(ax, ax, indexing="ij")
    clicks = torch.zeros(size, size, device=device)
    for u, v in points or []:
        clicks = torch.maximum(clicks, torch.exp(-((gx - u) ** 2 + (gy - v) ** 2) / (2 * 0.025**2)))
    rect = torch.zeros(size, size, device=device)
    if box is not None:
        left, top, right, bottom = box
        rect = ((gx >= left) & (gx <= right) & (gy >= top) & (gy <= bottom)).float()
    return torch.stack((clicks, rect))[None]


class PracticeCutout(Segmenter):
    def __init__(self, net, name, size=128):
        super().__init__()
        self.net, self.name, self.size = net.eval(), name, size
        for p in self.parameters():
            p.requires_grad_(False)
        # "Ghost networks": while noise is being made, turn each channel of the
        # model up or down a little at random, so it cannot lean on one quirk.
        self.jitter = 0.0
        for module in net.modules():
            if isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
                module.register_forward_hook(self._wobble)

    def _wobble(self, module, inputs, output):
        if not self.jitter:
            return output
        shape = [1] * output.dim()
        channel = 1 if isinstance(module, nn.GroupNorm) else output.dim() - 1
        shape[channel] = output.shape[channel]
        return output * (1.0 + self.jitter * (2.0 * torch.rand(shape, device=output.device) - 1.0))

    def _input(self, x, points, box):
        small = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        return torch.cat((small - 0.5, draw_prompts(points, box, self.size, x.device)), 1)

    def logits(self, x, points, box=None):
        return self.net(self._input(x, points, box))

    def features(self, x):
        return self.net.features(self._input(x, None, None))


# ---------------------------------------------------------------- training
def practice_data(seed, count):
    """(pictures, subject masks, object masks) on the square canvas, in memory."""
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(count):
        h, w = (int(v) for v in rng.choice([(256, 320), (320, 256), (256, 256), (240, 320)]))
        img, subject, objects, _ = practice_photo(rng, h, w)
        masks = [np.repeat((m * 255).astype(np.uint8)[..., None], 3, axis=2) for m in objects]
        if rng.random() < 0.3:  # close-ups, so a tight crop is nothing new to it
            margin = float(rng.uniform(0.05, 0.5))
            img = crop_to(img, subject, margin)
            masks = [crop_to(m, subject, margin) for m in masks]
        x = to_canvas(img, DATA)[0][0]
        shrunk = torch.stack([to_canvas(m, DATA)[0][0, :1] > 0.5 for m in masks]).float()
        data.append((x, shrunk[-1], shrunk))
    return data


def _lesson(subject, objects, rng):
    """One question for the net: which clicks or box, and what should the answer be?"""

    def inside(mask, count):
        idx = torch.nonzero(mask[0] > 0.5)
        if len(idx) == 0:
            return []
        rows = idx[rng.integers(len(idx), size=count)]
        return [((x + 0.5) / DATA, (y + 0.5) / DATA) for y, x in rows.tolist()]

    def around(mask):
        idx = torch.nonzero(mask[0] > 0.5)
        if len(idx) == 0:
            return None
        (top, left), (bottom, right) = idx.min(0).values.tolist(), idx.max(0).values.tolist()
        wob = [float(v) for v in rng.uniform(-0.03, 0.03, 4)]
        return (left / DATA + wob[0], top / DATA + wob[1], (right + 1) / DATA + wob[2], (bottom + 1) / DATA + wob[3])

    chosen = objects[int(rng.integers(len(objects)))]
    roll = rng.random()
    if roll < 0.35:
        return [], None, subject
    if roll < 0.5:
        return inside(subject, 1), None, subject
    if roll < 0.65:
        return inside(subject, 5), None, subject
    if roll < 0.75:
        return [], around(subject), subject
    if roll < 0.85:
        return inside(chosen, 1), None, chosen
    if roll < 0.92:
        return [], around(chosen), chosen
    background = 1.0 - objects.amax(0)
    return inside(background, 1), None, torch.zeros_like(subject)


def train_cutout(net, size, data, seed, steps=1500, batch=16, lr=4e-3, log=print):
    """Train one practice opponent. It also sees damaged pictures, so it is not fragile."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)
    damage = [n for n in T.EDITS if n != "identity" and n not in T.GEOMETRIC]
    net.train()

    def fit(t):
        return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)

    for step in range(steps):
        xs, prompts, targets = [], [], []
        for i in rng.integers(len(data), size=batch):
            x, subject, objects = data[int(i)]
            points, box, target = _lesson(subject, objects, rng)
            xs.append(x)
            prompts.append(draw_prompts(points, box, size)[0])
            targets.append(target)
        x = fit(torch.stack(xs))
        if rng.random() < 0.6:  # one random edit for the whole batch
            name = damage[int(rng.integers(len(damage)))]
            with torch.no_grad():
                x = T.EDITS[name](x, torch.from_numpy(rng.random(T.P_LEN).astype(np.float32)))
        logits = net(torch.cat((x - 0.5, torch.stack(prompts)), 1))
        target = (fit(torch.stack(targets)) > 0.5).float()
        prob = torch.sigmoid(logits)
        dice = 1 - (2 * (prob * target).sum((1, 2, 3)) + 1) / (prob.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
        loss = F.binary_cross_entropy_with_logits(logits, target) + dice.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if log and (step + 1) % 500 == 0:
            log(f"    step {step + 1}/{steps}, loss {float(loss.detach()):.3f}")
    return net.eval()
