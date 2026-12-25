"""U2-NetP: the small "what is the main thing here" model (Apache-2.0, 4.7 MB).

Sticker apps use a model like this to decide where to click. Source:
github.com/xuebinqin/U-2-Net.
"""
from __future__ import annotations

from importlib.util import find_spec

import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from ..surrogates import Segmenter
from .base import CODE, WEIGHTS, load_state, photo_extent, resize, use_code

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Finder(Segmenter):
    name = "u2netp"
    file = WEIGHTS / "u2netp" / "u2netp.pth"
    code = (CODE / "U-2-Net" / "model" / "u2net.py",)  # files of its makers' own code that it runs
    package = None  # a pip package it needs besides the usual ones
    prompted = False
    side = 320  # it reads every photo squashed to this square
    any_size = True  # it can also be fed other sizes
    tapped = False  # True: it answers "what is under this tap?", not "what is the main thing?"
    mean, std = MEAN, STD

    def build(self):
        """The model, and the last layer before its answer is squashed to 0..1."""
        use_code("U-2-Net")
        from model.u2net import U2NETP

        net = U2NETP(3, 1)
        net.load_state_dict(load_state(self.file))
        return net, net.outconv

    @classmethod
    def ready(cls):
        """Is everything it needs on this machine?"""
        return all(f.is_file() for f in (cls.file, *cls.code)) and (cls.package is None or find_spec(cls.package) is not None)

    def __init__(self):
        super().__init__()
        self.net, last = self.build()
        self.net.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        # The model hands back its answer already squashed to 0..1, which is flat
        # (no slope to follow) exactly where it is most sure it sees you. So the
        # raw score is taken from the layer just before the squashing.
        self._raw = None
        if last is not None:  # (None: a kind that works its score out itself, see people.py)
            last.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        self._raw = output

    def _run(self, x):
        h, w = photo_extent(x)
        return self.score_at(self.shrink(x[..., :h, :w])), (h, w)

    def shrink(self, photo):
        """The photo at the size it is read at, shrunk the way the model's own app does it."""
        return resize(photo, (self.side, self.side))

    def score(self, photo):
        """The raw score for a photo given on its own (no canvas round it, any size),
        at the model's own size. Borders in the picture are part of the picture."""
        return self.score_at(self.shrink(photo))

    def score_at(self, small):
        """The raw score for a photo that is already at the size the model is to read it at."""
        small = small / small.amax().clamp(min=1e-3)
        mean = small.new_tensor(self.mean).view(1, 3, 1, 1)
        std = small.new_tensor(self.std).view(1, 3, 1, 1)
        self.net((small - mean) / std)
        return self._raw

    def logits(self, x, points=None, box=None):
        score, (h, w) = self._run(x)
        score = F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)
        # back onto the square canvas; the padding reads as "no"
        return F.pad(score, (0, x.shape[-1] - w, 0, x.shape[-2] - h), value=-14.0)

    def features(self, x):
        return []


class Crew(Segmenter):
    """Several finders as ONE more practice partner of the main noise.

    Every look goes to one of them, mostly to one that still sees you. An empty answer is
    fine: a sticker button that finds nothing makes no sticker.
    """

    name = "finders"
    prompted = False
    SPARE = 0.15  # so much of a say keeps a finder that no longer sees you

    def __init__(self, finders):
        super().__init__()
        self.finders = nn.ModuleDict({f.name: f for f in finders})
        self.left = {f.name: 1.0 for f in finders}  # how much of you each still found lately

    @property
    def branches(self):  # the engine draws one of these for every look
        return {name: self.SPARE + share for name, share in self.left.items()}

    def logits(self, x, points=None, box=None):
        return next(iter(self.finders.values())).logits(x)

    def loss(self, x, scene, encoded, rng, push=1.0, branch=None):
        answer = self.finders[branch].logits(x)
        you = scene.real > 0.5
        if x.requires_grad and bool(you.any()):  # (the first readings, without noise, are no news; nor is a crop you are not in)
            self.left[branch] += 0.3 * (float((answer.detach()[you] > 0).float().mean()) - self.left[branch])
        return self.hide_terms(answer, scene.fake, scene, want_other=False)


class InTurn(Segmenter):
    """Several finders behind one name: every look goes to the next one, each once per round, in a new order every round."""

    name = "in turn"
    prompted = False

    def __init__(self, finders, seed=0):
        super().__init__()
        self.finders = nn.ModuleList(finders)
        self.rng, self.waiting = np.random.default_rng(seed), []

    def logits(self, x, points=None, box=None):
        if not self.waiting:
            self.waiting = [int(i) for i in self.rng.permutation(len(self.finders))]
        return self.finders[self.waiting.pop()].logits(x)

    def features(self, x):
        return []
