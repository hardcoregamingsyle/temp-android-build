"""Noise worked out on the spot: a few looks of one or a few small AIs at this one photo, as a phone could do it in seconds.

    ais=mobilesam+u2netp;looks=16;start=<painter.pt>;rate=0.2;centred=1;plain=0.4;...      (a recipe, for painter_exam.py)

It is what a step of painter_train.py does (the same edits, the same goals), but the noise itself is changed and no
network: what is learned holds for this photo only. It begins with what a painter draws in one go, or with nothing.
Where the people are nobody tells it: it goes by the answer of a finder to the untouched photo (near=, which is only asked
where they are; or, own=1, the first one among its AIs), or works everywhere alike.
blur: the way every pixel should go is smoothed so far (pixels) before it is followed; coarse: the noise has cells of so many
pixels. Both keep to what survives when an app makes the photo smaller and saves it anew. wide: the share of looks at which
a cut-out AI is shown all of the photo at half the size, not a piece of it. The AIs take turns in the order given.
asked: the share of looks at which an AI is also asked for the person (clicks, a tap, boxes), and must leave them out of its
answers. scraps: it should answer with a small scrap then, not with nothing: an app that gets nothing takes the whole photo.
decoy: how much it counts that a tap gets a piece well away from the person, not nothing (decoyall: every question does).
fdrown: how much a finder's inner picture counts (-1: as much as a cut-out AI's); with 0 it no longer pulls once it has lost
the people. fasked: how often a finder is also told not to see the person, besides having its inner picture drowned (-1: as
often as asked says; 0 is what the phone does). again: every AI sees a view so many times in a row (its reading without noise is needed only once).
hard: from the third round on they no longer take turns: who still finds more of the person is asked more often. fit: wide
counts only for people who are larger than a piece (half of the longer side); of others a piece shows all there is.
loud: the noise may be so many times as large (the app's Strong).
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
from cloak.transforms import gaussian_blur  # noqa: E402
from cloak.visibility import allowed_map  # noqa: E402


class Spot:
    ready = {}  # the AIs, shared by all recipes

    def __init__(self, words):
        self.how = dict(ais="mobilesam", looks=16, start="", rate=0.2, slow=0.3, centred=1.0, drown=1.0, asked=0.0, deep="", plain=0.4, cleaned=0.0, soften=0.0, own=1, decay=1.0, skip=1.0, together=1, keep=0.8, near="", blur=0.0, coarse=1, wide=0.0, scraps=0, decoy=0.0, decoyall=0.0, fdrown=-1.0, fasked=-1.0, again=1, hard=0, fit=0, loud=1.0)
        for word in words.split(";"):
            k, v = word.split("=", 1)
            self.how[k] = type(self.how[k])(v)
        names = self.how["ais"].split("+")
        self.cutters, self.finders = [n for n in names if n in R.MODELS], [n for n in names if n not in R.MODELS]
        self.met, self.net, self.took = names, None, []

    @staticmethod
    def _deep(sam, which):
        """MobileSAM's inner pictures at several depths (which: 0 to 3 = the ends of its four stages, 4 = what it answers from)."""
        encoder = sam.net.image_encoder
        if not hasattr(sam, "kept"):
            sam.kept = {}
            for i, layer in enumerate(encoder.layers):
                layer.blocks[-1].register_forward_hook(lambda m, x, out, i=i: sam.kept.__setitem__(i, out))

        def maps(enc):
            found = []
            for i in which:
                m = enc if i == 4 else sam.kept[i]
                if m.ndim == 3:
                    side = round(m.shape[1] ** 0.5)
                    m = m.transpose(1, 2).reshape(m.shape[0], -1, side, side)
                found.append(m)
            return found

        sam.feature_maps = maps

    def _eyes(self):
        for n in self.cutters:
            if n not in Spot.ready:
                eye = Pointed(R.MODELS[n](), seed=1, face=True)
                Spot.ready[n] = Pieces(eye) if can(eye.sam) else eye
        for n in self.finders:
            if n not in Spot.ready:
                (Spot.ready[n],) = finder_team([n])
            if n + " inside" not in Spot.ready:  # (it may have been a guide only so far)
                Spot.ready[n + " inside"] = Inside(Spot.ready[n])
        for n in self.cutters:
            sam = Spot.ready[n].sam
            sam.feature_weight, sam.asked, sam.centred, sam.common = self.how["drown"], self.how["asked"], self.how["centred"], None
            sam.tricks(self.how["decay"], self.how["skip"])
            sam.scraps = bool(self.how["scraps"])
            sam.decoy, sam.decoyall = self.how["decoy"], self.how["decoyall"]
            Spot.ready[n].wide = self.how["wide"]
            if n == "mobilesam":
                self._deep(sam, [int(i) for i in (self.how["deep"] or "4").split("+")])
        for n in self.finders:
            Spot.ready[n + " inside"].common = None  # (the average place so far: of this photo only)
        if self.how["start"] and self.net is None:
            self.net = painter.load(self.how["start"])[0]
        return [Spot.ready[n] for n in self.met]

    def _people(self, photo):
        """What the first finder takes for the people of the untouched photo; all of it when there is none or it finds next to nothing."""
        h, w = photo.shape[-2:]
        guide = self.how["near"] or (self.finders[0] if self.finders and self.how["own"] else "")
        if guide:
            if guide not in Spot.ready:
                (Spot.ready[guide],) = finder_team([guide])
            with torch.no_grad():
                score = Spot.ready[guide].score(photo).float()
            who = (F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False) > 0).float()
            if who.mean() > 0.01:
                return who
        return torch.ones(1, 1, h, w)

    def _fine(self, held, photo):
        return held if self.how["coarse"] < 2 else F.interpolate(held, size=photo.shape[-2:], mode="bilinear", align_corners=False)

    def paint(self, rgb, more=1.0, seed=0):
        how, eyes = self.how, self._eyes()
        rng = np.random.default_rng(seed)
        torch.manual_seed(int(rng.integers(1 << 31)))
        photo = painter.working_copy(rgb)
        room = painter.allowance(photo) * more * how["loud"]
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
        if how["coarse"] > 1:
            raw = F.avg_pool2d(raw.detach(), how["coarse"], ceil_mode=True).requires_grad_(True)
            opt = torch.optim.Adam([raw], lr=how["rate"], betas=(how["keep"], 0.95))
        steps, states, holds = max(1, how["looks"] // how["together"]), {}, np.ones(len(eyes))
        if how["fit"]:
            ys, xs = np.nonzero(who[0, 0].numpy())
            size = max(np.ptp(ys), np.ptp(xs)) / max(photo.shape[-2:])
            for n in self.cutters:
                Spot.ready[n].wide = how["wide"] * min(1.0, max(0.0, (size - 0.5) / 0.2))
        for step in range(steps):
            opt.param_groups[0]["lr"] = how["rate"] * (1 - (1 - how["slow"]) * step / steps)
            held = self._fine(painter.Held.apply(raw), photo)
            noise = ((1 - painter.CHROMA) * painter.luma(held) + painter.CHROMA * held) * room
            now = (photo + noise).detach().clamp(0, 1).requires_grad_(True)
            pull, votes = torch.zeros_like(now), torch.zeros_like(now[:, :1])
            for k in range(how["together"]):
                turn, number = divmod(step * how["together"] + k, len(eyes))
                if how["hard"] and turn > 1:
                    number = int(rng.choice(len(eyes), p=(holds + 0.1) / (holds + 0.1).sum()))
                eye, chance = eyes[number], rng
                if turn % how["again"]:  # the same view as last time
                    chance = np.random.default_rng(0)
                    chance.bit_generator.state = states[number]
                else:
                    states[number] = rng.bit_generator.state
                drown = how["fdrown"] if how["fdrown"] >= 0 and eye.name in self.finders else how["drown"]
                part, still = P.one_look(now, photo, who, who, eye, chance, how["cleaned"], False, how["plain"], Spot.ready.get(eye.name + " inside"), drown, how["fasked"] if how["fasked"] >= 0 and eye.name in self.finders else how["asked"], scraps=how["scraps"], centred=how["centred"])
                holds[number] = 0.5 * holds[number] + 0.5 * still
                if part.requires_grad:
                    (way,) = torch.autograd.grad(part, now)
                    seen = (way.abs().amax(1, keepdim=True) > 0).float()  # (a cut-out AI saw a piece only)
                    size = float((way.abs().mean(1, keepdim=True) * seen).sum() / seen.sum().clamp(min=1))
                    if np.isfinite(size) and size > 0:
                        pull, votes = pull + way / size, votes + seen
            pull = pull / votes.clamp(min=1)
            if threshold is not None:
                pull = pull + how["soften"] * P.pull_back(noise.detach(), threshold)
            if how["blur"]:
                pull = gaussian_blur(pull, torch.tensor(how["blur"]))
            (way,) = torch.autograd.grad(noise, raw, pull)
            far = raw.detach()
            raw.grad = way + way.abs().mean() * F.relu(far.abs() - 1.5) * far.sign()
            opt.step()
        self.took.append(time.time() - began)
        with torch.no_grad():
            held = self._fine(torch.tanh(raw), photo)
            return painter.laid_on(rgb, ((1 - painter.CHROMA) * painter.luma(held) + painter.CHROMA * held) * room, room)
