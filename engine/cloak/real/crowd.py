"""Finders of still other builds, so the noise meets as many different kinds as possible.

What was measured on 25 Dec 2026: a finder is only fooled when it, or a near copy, was practised
on. Most AIs start from one of a few ready-made "readers", so here is one finder for each popular
reader that u2netp.py, more_finders.py and people.py do not cover yet. To practise on:

    eomt         names every thing in a photo, a person being one of 133 (MIT, github.com/tue-mps/eomt);
                 a transformer that starts from Meta's DINOv2
    tracer       "what stands out here" (Apache-2.0, github.com/Karel911/TRACER); starts from EfficientNet
    inspyrenet   background remover of the transparent-background tool, its "fast" version (MIT,
                 github.com/plemeri/transparent-background); starts from Swin-B, another transformer

and two that only judge (nothing is ever practised on them), each a relative of one above:

    ben2         background remover (MIT, huggingface.co/PramaLLC/BEN2), starts from Swin-B as well
    rfdetr       finds and outlines single things, people among them (Apache-2.0,
                 github.com/roboflow/rf-detr), starts from DINOv2 as well

All run their makers' own code, with their makers' own way of shrinking a photo. The first two
kinds of code expect a graphics card or a download; what is swapped for that is said below.
eomt and rfdetr need the pip package transformers. A model counts only once its file is in
models/weights/crowd.
"""
from __future__ import annotations

import random
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .base import CODE, WEIGHTS, alone, load_state, resize
from .u2netp import Finder

FOLDER = WEIGHTS / "crowd"


def grow(t, times):
    return F.interpolate(t, scale_factor=times, mode="bilinear", align_corners=False)


class Eye(Finder):
    """`score_at` for practising (raw scores, slopes kept), `sure` for judging (0..1, from a PIL photo).

    `sure` is the model's bare answer. Some makers' programs (InSPyReNet's, BEN2's) then stretch it until its
    surest spot counts as fully sure: finders_exam.py and people_check.py read every answer both ways."""

    code = ()
    way = Image.BILINEAR

    def normal(self, small):
        return (small - small.new_tensor(self.mean).view(1, 3, 1, 1)) / small.new_tensor(self.std).view(1, 3, 1, 1)

    def size_for(self, h, w):
        return self.side, self.side

    def read(self, photo):
        """A PIL photo at the size the model reads, 0..1."""
        h, w = self.size_for(photo.height, photo.width)
        return torch.from_numpy(np.asarray(photo.resize((w, h), self.way), np.float32) / 255.0).permute(2, 0, 1)[None]

    def shrink(self, photo):
        return resize(photo, self.size_for(*photo.shape[-2:]))

    @torch.no_grad()
    def sure(self, photo):
        return torch.sigmoid(self.score_at(self.read(photo)))[0, 0].numpy()


def from_folder(kind, folder):
    """A transformers model from a folder on this machine; nothing may be missing or left over."""
    net, notes = kind.from_pretrained(str(folder), local_files_only=True, output_loading_info=True)
    odd = {what: list(names)[:5] for what, names in notes.items() if names}
    if odd:
        raise RuntimeError(f"{folder.name}: the file does not fit the model: {odd}")
    return net.float()


class Eomt(Eye):
    """200 questions, each answered with "what is it" and "where"; the person's share of all that is seen in a spot counts."""

    name = "eomt"
    file = FOLDER / "eomt" / "model.safetensors"
    code = (FOLDER / "eomt" / "config.json",)
    package = "transformers"
    side = 640
    any_size = False
    person = 0

    def build(self):
        from transformers import EomtForUniversalSegmentation

        return from_folder(EomtForUniversalSegmentation, self.file.parent), None

    def size_for(self, h, w):
        """The longer side becomes 640, the shape stays; the rest of the square is black."""
        return max(1, round(h * self.side / max(h, w))), max(1, round(w * self.side / max(h, w)))

    def score_at(self, small):
        h, w = small.shape[-2:]
        out = self.net(pixel_values=self.normal(F.pad(small, (0, self.side - w, 0, self.side - h))))
        what = out.class_queries_logits.softmax(-1)[0, :, :-1]  # (the last kind is "nothing")
        where = out.masks_queries_logits[0].sigmoid()
        mine = what[:, self.person]
        me = torch.einsum("q,qhw->hw", mine, where)
        rest = torch.einsum("q,qhw->hw", what.sum(1) - mine, where)
        score = torch.log(me + 1e-4) - torch.log(rest + 1e-4)
        rows, cols = (max(1, round(n * size / self.side)) for n, size in zip((h, w), score.shape))
        return score[None, None, :rows, :cols]  # without the black rest


class Tracer(Eye):
    """Its code asks for a graphics card in one place, downloads a starter file that the full one replaces,
    and reads its settings from the command line; all three are swapped out, the rest runs as it is."""

    name = "tracer"
    file = FOLDER / "TRACER-Efficient-0.pth"
    code = tuple(CODE / "TRACER" / f for f in ("model/EfficientNet.py", "model/TRACER.py", "modules/att_modules.py", "modules/conv_modules.py", "util/effi_utils.py", "util/utils.py"))
    side = 320

    def build(self):
        settings = types.SimpleNamespace(arch="0", frequency_radius=16, denoise=0.93, gamma=0.1, RFB_aggregated_channel=[32, 64, 128])
        config = types.ModuleType("config")
        config.getConfig = lambda: settings
        with alone("TRACER", ("model", "modules", "util"), {"config": config}):
            from model.EfficientNet import EfficientNet
            from model.TRACER import TRACER
            from modules.att_modules import Frequency_Edge_Module

        EfficientNet.from_pretrained = classmethod(lambda cls, name, **_: cls.from_name(name))
        Frequency_Edge_Module.mask_radial = lambda self, img, r: OnThisMachine(disc(*img.shape[-2:], r))
        net = TRACER(settings)
        net.load_state_dict({name.removeprefix("module."): t for name, t in load_state(self.file).items()}, strict=True)
        return net, None

    def shrink(self, photo):
        return F.interpolate(photo, (self.side, self.side), mode="bilinear", align_corners=False)  # as OpenCV does: nothing is averaged

    def read(self, photo):
        return self.shrink(torch.from_numpy(np.asarray(photo, np.float32) / 255.0).permute(2, 0, 1)[None])

    def score_at(self, small):
        """Its own last steps, stopped just before the squashing to 0..1."""
        net, x = self.net, self.normal(small)
        (a, b, c, d), _ = net.model.get_blocks(net.model.initial_conv(x), *x.shape[-2:])
        first = net.agg(net.rfb4(d), net.rfb3(c), net.rfb2(b))
        second = net.ObjectAttention2(first, b)
        third = net.ObjectAttention1(grow(second, 2), a)
        return (grow(third, 4) + grow(second, 8) + grow(first, 8)) / 3


def disc(rows, cols, r):
    """What TRACER's mask_radial works out pixel by pixel (both distances are taken from the middle of the rows, as there)."""
    down, across = torch.arange(rows) - rows / 2, torch.arange(cols) - rows / 2
    return (torch.sqrt(down[:, None] ** 2 + across[None] ** 2) < r).float()


class OnThisMachine:
    """Stands in for a tensor that is about to be sent to the graphics card, and hands it back as it is."""

    def __init__(self, tensor):
        self.tensor = tensor

    def cuda(self):
        return self.tensor


class Inspyrenet(Eye):
    name = "inspyrenet"
    file = FOLDER / "inspyrenet_fast.pth"
    code = tuple(CODE / "InSPyReNet" / "transparent_background" / f for f in ("InSPyReNet.py", "backbones/SwinTransformer.py", "modules/attention_module.py", "modules/context_module.py", "modules/decoder_module.py", "modules/layers.py"))
    side = 384

    def build(self):
        # two functions of the kornia package are named at the top of its code but only used for photos far above this size
        unused = types.ModuleType("kornia.morphology")
        unused.dilation = unused.erosion = None
        with alone("InSPyReNet", ("transparent_background",), {"kornia": types.ModuleType("kornia"), "kornia.morphology": unused}):
            from transparent_background.InSPyReNet import InSPyReNet_SwinB

        net = InSPyReNet_SwinB(depth=64, pretrained=False, threshold=None, base_size=[self.side, self.side])
        net.load_state_dict(load_state(self.file), strict=True)
        return net, None

    def score_at(self, small):
        """The same sum as its own (a coarse answer, refined three times), but its code cuts the slope between the
        steps, which would leave the noise nothing but the finest one to work on; so the sum is done again here."""
        out = self.net.forward_inspyre(self.normal(small))
        answer = out["saliency"][0]
        for finer in out["laplacian"]:
            answer = self.net.image_pyramid.reconstruct(answer, finer)
        return answer


class Ben2(Eye):
    """Judges only: its code runs without slopes."""

    name = "ben2"
    file = FOLDER / "ben2.safetensors"
    code = (CODE / "BEN2" / "BEN2.py",)
    side = 1024
    way = Image.LANCZOS

    def build(self):
        from safetensors.torch import load_file

        dice = random.getstate(), np.random.get_state(), torch.get_rng_state()  # its code sets them all when it is loaded
        with alone("BEN2", ("BEN2",)):
            from BEN2 import BEN_Base
        random.setstate(dice[0])
        np.random.set_state(dice[1])
        torch.set_rng_state(dice[2])
        net = BEN_Base()
        net.load_state_dict(load_file(self.file), strict=True)
        return net, None

    @torch.no_grad()
    def sure(self, photo):
        return self.net(self.normal(self.read(photo)))[0, 0].float().numpy()


class RfDetr(Eye):
    """Judges only. Sure of a spot: as sure as it is that there is a person, and that the person covers it."""

    name = "rfdetr"
    file = FOLDER / "rfdetr" / "model.safetensors"
    code = (FOLDER / "rfdetr" / "config.json",)
    package = "transformers"
    side = 384
    person = 1

    def build(self):
        from transformers import RfDetrForInstanceSegmentation

        return from_folder(RfDetrForInstanceSegmentation, self.file.parent), None

    @torch.no_grad()
    def sure(self, photo):
        out = self.net(pixel_values=self.normal(self.read(photo)))
        what, where = out.logits[0, :, self.person].sigmoid(), out.pred_masks[0].sigmoid()
        return torch.minimum(what[:, None, None], where).amax(0).float().numpy()


KINDS = {kind.name: kind for kind in (Eomt, Tracer, Inspyrenet)}
JUDGES = {**KINDS, **{kind.name: kind for kind in (Ben2, RfDetr)}}


def here(kinds=JUDGES):
    """The names whose files are on this machine."""
    return [name for name, kind in kinds.items() if kind.file.is_file()]
