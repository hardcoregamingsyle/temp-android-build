"""A cut-out AI as a partner of the last, faint layer (cloak/finder_pass.py), beside the finders.

On its own the last layer practises on finders only. Made louder it hides you from more of them, but it
also stirs the main noise under it, and the cut-out AIs win a little back (results/research, 26 Dec 2026).
With them among its partners it cannot: every look at one of them asks what the main noise's hard questions
ask (five clicks on you three ways, a tap, two boxes), and every answer must leave you out.

It is a cheap place to meet the big ones as well: some fifty looks each instead of hundreds.

With face=True (and the face's outline handed to finder_pass.practise) every look also asks what somebody
after the face alone would ask: a tap on it and a box round it.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


class Pointed:
    own_ways = True  # it shrinks a look and counts what is left of you by itself
    outline = None  # where you are in the look (1 x 1 x h x w), set anew for every look
    face = None  # and where your face is, when it has questions of its own
    patch, kind, kinds = None, None, 1  # the fake patches in the look (cloak/patches.py): every pixel's patch plus 1, every patch's texture, how many textures

    def __init__(self, sam, margin=6.0, seed=0, face=False):
        sam.finder, sam.feature_weight, sam.objective = None, 0.0, "hide"  # only "someone points at you" is practised
        sam.face_questions, sam.face_goal, sam.ask_mix, sam.sure_no = face, "hide", "hard", margin
        self.sam, self.name = sam, sam.name
        self.rng, self.held = np.random.default_rng(seed), []
        self._answers, sam.decode_every = sam.decode_every, self._listen

    def _listen(self, enc, points, box):
        """The AI's own answers to one question; notes how much of you (or of your face) the best of them holds."""
        answers = self._answers(enc, points, box)
        with torch.no_grad():
            held = []
            for part in (self._you, self._face):
                if part is not None and float(part.sum()) >= 16:
                    part = F.interpolate(part, size=answers[0].shape[-2:], mode="area")
                    held += [float(((a > 0) * part).sum() / (part.sum() + 1e-6)) for a in answers]
            self.held.append(max(held))
        return answers

    def score(self, look):
        """How far the answers to all the questions still are from leaving you out (0: they do)."""
        h, w = look.shape[-2:]
        spare = (0, max(h, w) - w, 0, max(h, w) - h)  # the photo in the top-left corner of a square, as in the engine
        self._you, self.held = F.pad(self.outline, spare), []
        self._face = F.pad(self.face, spare) if self.sam.face_questions and self.face is not None else None
        if float(self._you.sum()) < 16:
            return look.new_zeros(())  # you are not in this look: nobody can point at you
        scene = SimpleNamespace(real=self._you, valid=F.pad(torch.ones_like(self.outline), spare), fake=None, face=self._face,
                                patch=None if self.patch is None else F.pad(self.patch, spare), kind=self.kind, kinds=self.kinds)
        return self.sam.loss(F.pad(look, spare), scene, None, self.rng)

    def against(self, score):
        """(what to bring down, the share of you still cut out, the mean over the questions)"""
        return score, float(np.mean(self.held)) if self.held else 0.0
