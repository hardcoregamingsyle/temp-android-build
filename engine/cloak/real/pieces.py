"""A cut-out AI that reads only a piece of a photo, for practice: four times as quick, and just as telling.

These AIs bring every photo to 1024 pixels and look at it in small tiles, so what they make of a spot hardly
depends on what is far away. Here they are given a piece half as wide and half as high, at the enlargement it has
within the whole photo; where they add "this is the top left" to what they read, they get the part that belongs to
the piece. The exams always show them the whole photo.

    small = Pieces(Pointed(MobileSam()))      then used like the Pointed in it
"""
from __future__ import annotations

import math
from types import MethodType

import torch
import torch.nn.functional as F

STEPS = 32  # a piece may begin at every 32nd of the photo's sides: every 32 pixels of the 1024, as the AIs' own tiles do
HALF = STEPS // 2


def window(look, who, rng, stretched):
    """Where a piece with some of the person in it could lie: ((top, left) in 32nds, (top, bottom, left, right) in pixels), or None.

    who: 0 off the person, 1 on it, 2 on the face; three times in ten the piece holds some of the face."""
    h, w = look.shape[-2:]
    unit = (h / STEPS, w / STEPS) if stretched else (max(h, w) / STEPS,) * 2
    wanted = who[0, 0] > (1.5 if rng.random() < 0.3 else 0.5)
    spots = torch.nonzero(wanted)
    if not len(spots):
        spots = torch.nonzero(who[0, 0] > 0.5)
    if not len(spots):
        return None
    spot, steps, edges = spots[int(rng.integers(len(spots)))].tolist(), [], []
    for p, n, u in zip(spot, (h, w), unit):
        side = min(n, round(HALF * u))
        low, high = max(0, math.ceil((p - side + 1) / u)), min(math.floor((n - side) / u + 1e-6), math.floor(p / u))
        k = int(rng.integers(low, high + 1)) if high >= low else max(0, min(low, math.floor((n - side) / u + 1e-6)))
        start = min(round(k * u), n - side)
        steps.append(k)
        edges += [start, start + side]
    return tuple(steps), tuple(edges)


def _tiny_vit(self, x):
    """TinyViT's own steps; the last of its pictures is a 16th of the input, whatever the input's size."""
    x = self.layers[0](self.patch_embed(x))
    for layer in self.layers[1:]:
        x = layer(x)
    side = self.img_size // 16
    return self.neck(x.view(x.shape[0], side, side, -1).permute(0, 3, 1, 2))


def _own_places(whole, at, side, scale):
    """The part of the whole photo's "where is this" numbers (1 x h x w x c) that belongs to the piece."""
    top, left = (scale * v for v in at)
    return whole[:, top : top + side, left : left + side]


def _smaller_mobile(net, sam):
    encoder = net.image_encoder
    encoder.img_size //= 2
    for module in encoder.modules():
        if hasattr(module, "input_resolution"):
            module.input_resolution = tuple(v // 2 for v in module.input_resolution)
    encoder.forward_features = MethodType(_tiny_vit, encoder)
    return net.prompt_encoder


def _smaller_sam2(net, sam):
    trunk = net.image_encoder.trunk
    own = trunk._get_pos_embed
    trunk._get_pos_embed = lambda hw: _own_places(own((2 * hw[0], 2 * hw[1])), sam.at, hw[0], 8)  # (patches of 4 pixels)
    return net.sam_prompt_encoder


def _smaller_efficient(net, sam):
    from efficient_sam.efficient_sam_encoder import get_abs_pos

    encoder = net.image_encoder
    encoder.img_size //= 2

    def forward(self, x):
        x = self.patch_embed(x).permute(0, 2, 3, 1)
        side = x.shape[1]
        x = x + _own_places(get_abs_pos(self.pos_embed, self.pretrain_use_cls_token, [2 * side, 2 * side]), sam.at, side, 2)  # (patches of 16)
        x = x.reshape(x.shape[0], side * side, -1)
        for block in self.blocks:
            x = block(x)
        return self.neck(x.reshape(x.shape[0], side, side, -1).permute(0, 3, 1, 2))

    encoder.forward = MethodType(forward, encoder)
    return net.prompt_encoder


def _smaller_vit(net, sam):
    for module in net.image_encoder.modules():
        if type(module).__name__ == "UpSampleLayer" and module.size is not None:
            module.size = [v // 2 for v in module.size]
    return net.prompt_encoder


KINDS = {"MobileSam": _smaller_mobile, "Sam2Tiny": _smaller_sam2, "EfficientSam": _smaller_efficient, "EfficientVitSam": _smaller_vit}


def can(sam):
    return any(kind.__name__ in KINDS for kind in type(sam).__mro__)


class Pieces:
    """A Pointed (pointed.py) whose AI reads one piece of the look; pick() says which, before the look is edited further."""

    own_ways = True
    wide = 0.0  # the share of looks at all of it at half the size instead: coarser, but four times as much of it

    def __init__(self, eye):
        self.eye, self.sam, self.name = eye, eye.sam, eye.name
        kind = next(k.__name__ for k in type(self.sam).__mro__ if k.__name__ in KINDS)
        prompts = KINDS[kind](self.sam.net, self.sam)
        self.sam.input_size //= 2
        self.sam.at = (0, 0)
        prompts.image_embedding_size = tuple(v // 2 for v in prompts.image_embedding_size)
        prompts.input_image_size = tuple(v // 2 for v in prompts.input_image_size)

    @property
    def rng(self):
        return self.eye.rng

    @rng.setter
    def rng(self, value):
        self.eye.rng = value

    def pick(self, look, who, rng):
        """(top, bottom, left, right) of the piece in the look, or None when nobody is in it."""
        if self.wide and rng.random() < self.wide:
            self.sam.at = (int(rng.integers(HALF + 1)), int(rng.integers(HALF + 1)))
            return 0, look.shape[-2], 0, look.shape[-1]
        found = window(look, who, rng, self.sam.stretched)
        if found is None:
            return None
        self.sam.at = found[0]
        return found[1]

    def score(self, piece, outline, face, clean=None, patch=None, kind=None, kinds=1):
        """clean: the same piece of the photo without noise; then the AI's inner pictures of the two count as well.
        patch, kind, kinds: the fake patches in the piece; then these are what the AI should see and answer with."""
        self.eye.outline, self.eye.face, self.sam.apart = outline, face, None
        self.eye.patch, self.eye.kind, self.eye.kinds = patch, kind, kinds
        if clean is not None:
            h, w = clean.shape[-2:]
            self.sam._seen = None
            with torch.no_grad():
                self.sam.apart = [f.detach() for f in self.sam.features(F.pad(clean, (0, max(h, w) - w, 0, max(h, w) - h)))]
            self.sam._seen = None
        return self.eye.score(piece)

    def against(self, score):
        """As in pointed.py; the share is None when no question was asked."""
        part, still = self.eye.against(score)
        return part, still if self.eye.held else None
