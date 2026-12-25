"""Finders of PEOPLE, to practise on next to the "main subject" finders in more_finders.py.

Measured on 25 Dec 2026: noise practised on "main subject" finders beats those (and their close
copies), but AIs that look for a PERSON do not notice it at all. So here are some of that kind:

    g_selfie, g_parts, g_deeplab    Google's models for phones (Apache-2.0), rebuilt by lite.py
    lraspp, deeplab_mobile, deeplab_r50    torchvision's (BSD code; made with the COCO photos)
    ormbg                           a background remover made for people (Apache-2.0), built like IS-Net
    g_touch                         Google's first tap-to-cut model (Apache-2.0): it is asked with a tap

They are named like the judges in judges.py where both exist: a finder that was practised on
counts there as met. A model counts only once its file is in models/weights.
"""
from __future__ import annotations

import torch

from .base import WEIGHTS, load_state
from .lite import Lite, pick
from .more_finders import IsNet
from .u2netp import MEAN, STD, Finder

FOLDER = WEIGHTS / "people"
PHONE = WEIGHTS / "google"
VOC_PERSON = 15  # the person's place among the 21 things these models tell apart


def against_the_rest(raw, mine):
    """One score out of many layers: how much surer it is of `mine` than of all the others together."""
    rest = [i for i in range(raw.shape[1]) if i not in mine]
    return torch.logsumexp(raw[:, mine], 1, keepdim=True) - torch.logsumexp(raw[:, rest], 1, keepdim=True)


class Phone(Finder):
    code = ()
    side = 256
    low = 0.0  # its colours run from here to 1
    any_size = False  # it takes no other size than its own
    mine = ()  # the layers that are the person; none: there is only one layer

    def build(self):
        return Lite.read(self.file), None

    def shrink(self, photo):
        return pick(photo, (self.side, self.side))  # Google's way: single pixels are picked, nothing is averaged

    def score_at(self, small):
        raw = self.net.raw((small * (1 - self.low) + self.low).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return against_the_rest(raw, self.mine) if self.mine else raw


class Selfie(Phone):
    name = "g_selfie"
    file = PHONE / "selfie_segmenter.tflite"


class Parts(Phone):
    name = "g_parts"
    file = PHONE / "selfie_multiclass_256x256.tflite"
    low = -1.0
    mine = (1, 2, 3, 4, 5)  # hair, body, face, clothes, what is worn; 0 is the background


class Deeplab(Phone):
    name = "g_deeplab"
    file = PHONE / "deeplab_v3.tflite"
    side = 257
    low = -1.0
    mine = (VOC_PERSON,)


class Touch(Phone):
    """Tap-to-cut: it reads a fourth layer that is empty but for a dot where you tap."""

    name = "g_touch"
    file = FOLDER / "magic_touch.tflite"
    side = 512
    tapped = True
    dot = 1.5  # pixels of its 512
    tap = (0.5, 0.5)  # across, down; set anew for every look

    def score_at(self, small):
        at = [(torch.arange(self.side) + 0.5 - t * self.side) ** 2 for t in self.tap]
        dot = ((at[1][:, None] + at[0][None]) <= self.dot**2).to(small.dtype)[None, None]
        return super().score_at(torch.cat([small, dot], 1))


class Vision(Finder):
    """One of torchvision's models that tell 21 things apart, one of them a person."""

    code = ()  # (torchvision brings it)
    side = 520
    kind = ""
    spare = {}  # a second answer that only its makers' training needed

    def build(self):
        from torchvision.models import segmentation

        net = getattr(segmentation, self.kind)(weights=None, weights_backbone=None, num_classes=21, **self.spare)
        net.load_state_dict(load_state(self.file))
        if self.spare:
            net.aux_classifier = None
        return net, None

    def score_at(self, small):
        mean, std = small.new_tensor(MEAN).view(1, 3, 1, 1), small.new_tensor(STD).view(1, 3, 1, 1)
        return against_the_rest(self.net((small - mean) / std)["out"], (VOC_PERSON,))


class Lraspp(Vision):
    name, kind = "lraspp", "lraspp_mobilenet_v3_large"
    file = FOLDER / "lraspp_mobilenet_v3_large-d234d4ea.pth"


class DeeplabMobile(Vision):
    name, kind, spare = "deeplab_mobile", "deeplabv3_mobilenet_v3_large", {"aux_loss": True}
    file = FOLDER / "deeplabv3_mobilenet_v3_large-fc3c493d.pth"


class DeeplabR50(Vision):
    name, kind, spare = "deeplab_r50", "deeplabv3_resnet50", {"aux_loss": True}
    file = FOLDER / "deeplabv3_resnet50_coco-cd0a2569.pth"


class Ormbg(IsNet):
    name = "ormbg"
    mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    file = FOLDER / "ormbg.pth"


KINDS = {kind.name: kind for kind in (Selfie, Parts, Deeplab, Touch, Lraspp, DeeplabMobile, DeeplabR50, Ormbg)}


def here():
    """The names whose files are on this machine."""
    return [name for name, kind in KINDS.items() if kind.file.is_file()]
