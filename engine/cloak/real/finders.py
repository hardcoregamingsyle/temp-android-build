"""More "what is the main thing here" models, for practising on and for judging.

A sticker button first asks a model like these where the subject is. The more
differently built ones the noise has practised on, the better the chance that
it also misleads one it never met; and one that is kept out of practice gives
an honest score for the button.

    BigFinder      U2-Net full size, or the same network trained to find people
                   (code: github.com/xuebinqin/U-2-Net, already in models/code)
    PersonFinder   the PyTorch team's small person finders (LR-ASPP and DeepLabV3
                   on MobileNetV3; code ships with torchvision)

None of their weight files is on disk until tools/fetch_models.py is run on the
owner's say-so; building one without its file fails with a plain message.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..surrogates import Segmenter
from .base import WEIGHTS, load_state, photo_extent, resize, use_code

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

BIG = {
    "u2net": ("u2net", "u2net.pth"),
    "u2net_human": ("u2net_human_seg", "u2net_human_seg.pth"),
}
PERSON = {
    "lraspp": ("lraspp_mobilenet_v3_large", "lraspp_mobilenet_v3_large-d234d4ea.pth"),
    "deeplab": ("deeplabv3_mobilenet_v3_large", "deeplabv3_mobilenet_v3_large-fc3c493d.pth"),
}
PERSON_CLASS = 15  # "person" in the 21 Pascal VOC classes these two were trained on


def _weights(folder, file):
    path = WEIGHTS / folder / file
    if not path.exists():
        raise FileNotFoundError(f"{path} is not on disk; fetch it with tools/fetch_models.py first")
    return load_state(path)


def _freeze(net):
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def _normalised(photo):
    mean = photo.new_tensor(MEAN).view(1, 3, 1, 1)
    std = photo.new_tensor(STD).view(1, 3, 1, 1)
    return (photo - mean) / std


def _on_canvas(score, x, extent):
    """Scores for the photo, put back on the square canvas; the padding reads "no"."""
    h, w = extent
    score = F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)
    return F.pad(score, (0, x.shape[-1] - w, 0, x.shape[-2] - h), value=-14.0)


class BigFinder(Segmenter):
    """U2-Net at full size (176 MB): same family as the small finder, far more of it."""

    prompted = False

    def __init__(self, kind="u2net", state=None):
        super().__init__()
        self.name = kind
        use_code("U-2-Net")
        from model.u2net import U2NET

        self.net = U2NET(3, 1)
        if state is None:
            state = _weights(*BIG[kind])
        if state != "untrained":
            self.net.load_state_dict(state)
        _freeze(self.net)
        # the raw score, from the layer before the squashing to 0..1 (see u2netp.py)
        self._raw = None
        self.net.outconv.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        self._raw = output

    def logits(self, x, points=None, box=None):
        h, w = photo_extent(x)
        photo = resize(x[..., :h, :w], (320, 320))
        photo = photo / photo.amax().clamp(min=1e-3)
        self.net(_normalised(photo))
        return _on_canvas(self._raw, x, (h, w))

    def features(self, x):
        return []


class PersonFinder(Segmenter):
    """A model that labels every pixel with one of 21 things; "person" is one.

    Its answer here is how much more it believes "person" than its best other
    guess, so above zero means "this pixel is a person".
    """

    prompted = False
    side = 520  # the size these were trained at

    def __init__(self, kind="lraspp", state=None):
        super().__init__()
        self.name = kind
        from torchvision.models import segmentation

        builder, file = PERSON[kind]
        self.net = getattr(segmentation, builder)(weights=None, weights_backbone=None, aux_loss=kind == "deeplab")
        if state is None:
            state = _weights("torchvision", file)
        if state != "untrained":
            self.net.load_state_dict(state)
        _freeze(self.net)

    def logits(self, x, points=None, box=None):
        h, w = photo_extent(x)
        scale = self.side / min(h, w)
        size = (max(32, round(h * scale)), max(32, round(w * scale)))
        scores = self.net(_normalised(resize(x[..., :h, :w], size)))["out"]
        person = scores[:, PERSON_CLASS : PERSON_CLASS + 1]
        others = torch.cat([scores[:, :PERSON_CLASS], scores[:, PERSON_CLASS + 1 :]], 1)
        return _on_canvas(person - others.amax(1, keepdim=True), x, (h, w))

    def features(self, x):
        return []
