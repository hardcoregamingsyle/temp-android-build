"""Noise worked out on the spot: a few looks of one or a few small AIs at this one photo, as a phone could do it in seconds.

    ais=mobilesam+u2netp;looks=16;start=<painter.pt>;rate=0.2;centred=1;plain=0.4;...      (a recipe, for painter_exam.py)

It is what a step of painter_train.py does (the same edits, the same goals), but the noise itself is changed and no
network: what is learned holds for this photo only. It begins with what a painter draws in one go, or with nothing.
Where the people are nobody tells it: it goes by the answer of the finder among its AIs to the untouched photo (own=1),
or works everywhere alike.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import painter_train as P  # noqa: E402
import run_real as R  # noqa: E402
from cloak import painter  # noqa: E402
from cloak.real.hard import finder_team  # noqa: E402
from cloak.real.inside import Inside  # noqa: E402
from cloak.real.pieces import Pieces, can  # noqa: E402
from cloak.real.pointed import Pointed  # noqa: E402
from cloak.visibility import allowed_map  # noqa: E402


class Spot:
    ready = {}  # the AIs, shared by all recipes

    def __init__(self, words):
        self.how = dict(ais="mobilesam", looks=16, start="", rate=0.2, slow=0.3, centred=1.0, drown=1.0, asked=0.0, plain=0.4, cleaned=0.0, soften=0.0, own=1, decay=1.0, skip=1.0, together=1, keep=0.8)
        for word in words.split(";"):
            k, v = word.split("=", 1)
            self.how[k] = type(self.how[k])(v)
        names = self.how["ais"].split("+")
        self.cutters, self.finders = [n for n in names if n in R.MODELS], [n for n in names if n not in R.MODELS]
        self.met, self.net, self.took = names, None, []

    def _eyes(self):
        for n in self.cutters:
            if n not in Spot.ready:
                eye = Pointed(R.MODELS[n](), seed=1, face=True)
                Spot.ready[n] = Pieces(eye) if can(eye.sam) else eye
        for n in self.finders:
            if n not in Spot.ready:
                (eye,) = finder_team([n])
                Spot.ready[n], Spot.ready[n + " inside"] = eye, Inside(eye)
        for n in self.cutters:
            sam = Spot.ready[n].sam
            sam.feature_weight, sam.asked, sam.centred, sam.common = self.how["drown"], self.how["asked"], self.how["centred"], None
            sam.tricks(self.how["decay"], self.how["skip"])
        for n in self.finders:
            Spot.ready[n + " inside"].common = None  # (the average place so far: of this photo only)
        if self.how["start"] and self.net is None:
            self.net = painter.load(self.how["start"])[0]
        return [Spot.ready[n] for n in self.cutters + self.finders]

    def _people(self, photo):
        """What the first finder takes for the people of the untouched photo; all of it when there is none or it finds next to nothing."""
        h, w = photo.shape[-2:]
        if self.finders and self.how["own"]:
            with torch.no_grad():
                score = Spot.ready[self.finders[0]].score(photo).float()
            who = (F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False) > 0).float()
            if who.mean() > 0.01:
                return who
        return torch.ones(1, 1, h, w)

    def paint(self, rgb, more=1.0, seed=0):
        how, eyes = self.how, self._eyes()
        rng = np.random.default_rng(seed)
        torch.manual_seed(int(rng.integers(1 << 31)))
        photo = painter.working_copy(rgb)
        room = painter.allowance(photo) * more
        if self.net is None:
            raw = torch.randn_like(photo) * 0.1
        else:
            with torch.no_grad():
                raw = painter.drawn(self.net, photo, room, painter.new_plan(self.net, photo, seed))[1].clamp(-1.5, 1.5)
        began, who = time.time(), self._people(photo)
        small = np.rint(photo[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        threshold = torch.from_numpy(allowed_map(small).astype(np.float32))[None, None].clamp(min=1.0) if how["soften"] else None
        raw = raw.detach().requires_grad_(True)
        opt = torch.optim.Adam([raw], lr=how["rate"], betas=(how["keep"], 0.95))
        steps = max(1, how["looks"] // how["together"])
        for step in range(steps):
            opt.param_groups[0]["lr"] = how["rate"] * (1 - (1 - how["slow"]) * step / steps)
            held = painter.Held.apply(raw)
            noise = ((1 - painter.CHROMA) * painter.luma(held) + painter.CHROMA * held) * room
            now = (photo + noise).detach().clamp(0, 1).requires_grad_(True)
            pull, votes = torch.zeros_like(now), torch.zeros_like(now[:, :1])
            for k in range(how["together"]):
                eye = eyes[(step * how["together"] + k) % len(eyes)]
                part, _ = P.one_look(now, photo, who, who, eye, rng, how["cleaned"], False, how["plain"], Spot.ready.get(eye.name + " inside"), how["drown"], how["asked"], centred=how["centred"])
                if part.requires_grad:
                    (way,) = torch.autograd.grad(part, now)
                    seen = (way.abs().amax(1, keepdim=True) > 0).float()  # (a cut-out AI saw a piece only)
                    size = float((way.abs().mean(1, keepdim=True) * seen).sum() / seen.sum().clamp(min=1))
                    if np.isfinite(size) and size > 0:
                        pull, votes = pull + way / size, votes + seen
            pull = pull / votes.clamp(min=1)
            if threshold is not None:
                pull = pull + how["soften"] * P.pull_back(noise.detach(), threshold)
            (way,) = torch.autograd.grad(noise, raw, pull)
            far = raw.detach()
            raw.grad = way + way.abs().mean() * F.relu(far.abs() - 1.5) * far.sign()
            opt.step()
        self.took.append(time.time() - began)
        with torch.no_grad():
            held = torch.tanh(raw)
            return painter.laid_on(rgb, ((1 - painter.CHROMA) * painter.luma(held) + painter.CHROMA * held) * room, room)
