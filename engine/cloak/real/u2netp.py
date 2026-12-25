"""U2-NetP: the small "what is the main thing here" model (Apache-2.0, 4.7 MB).

Sticker apps use a model like this to decide where to click. Source:
github.com/xuebinqin/U-2-Net.
"""
from __future__ import annotations

import torch.nn.functional as F

from ..surrogates import Segmenter
from .base import WEIGHTS, load_state, photo_extent, resize, use_code

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Finder(Segmenter):
    name = "u2netp"
    prompted = False

    def __init__(self):
        super().__init__()
        use_code("U-2-Net")
        from model.u2net import U2NETP

        self.net = U2NETP(3, 1)
        self.net.load_state_dict(load_state(WEIGHTS / "u2netp" / "u2netp.pth"))
        self.net.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        # The model hands back its answer already squashed to 0..1, which is flat
        # (no slope to follow) exactly where it is most sure it sees you. So the
        # raw score is taken from the layer just before the squashing.
        self._raw = None
        self.net.outconv.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        self._raw = output

    def _run(self, x):
        h, w = photo_extent(x)
        photo = resize(x[..., :h, :w], (320, 320))  # it squashes the photo to a square
        photo = photo / photo.amax().clamp(min=1e-3)
        mean = photo.new_tensor(MEAN).view(1, 3, 1, 1)
        std = photo.new_tensor(STD).view(1, 3, 1, 1)
        self.net((photo - mean) / std)
        return self._raw, (h, w)

    def score(self, photo):
        """The raw score for a photo given on its own (no canvas round it, any size),
        at the model's own 320 x 320. Borders in the picture are part of the picture."""
        return self.score_at(resize(photo, (320, 320)))

    def score_at(self, small):
        """The raw score for a photo that is already at the size the model is to read it at."""
        small = small / small.amax().clamp(min=1e-3)
        mean = small.new_tensor(MEAN).view(1, 3, 1, 1)
        std = small.new_tensor(STD).view(1, 3, 1, 1)
        self.net((small - mean) / std)
        return self._raw

    def logits(self, x, points=None, box=None):
        score, (h, w) = self._run(x)
        score = F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)
        # back onto the square canvas; the padding reads as "no"
        return F.pad(score, (0, x.shape[-1] - w, 0, x.shape[-2] - h), value=-14.0)

    def features(self, x):
        return []
