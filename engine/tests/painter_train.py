"""Teaches the painter (cloak/painter.py) to draw the noise, on many public photos.

    python painter_train.py <photos folder> <out folder> minutes=60 [name=value ...]

The photos folder holds photos with a map of the people in each (painter_masks.py made them, and
kept_*.json with their names). Every step takes one photo, lets the painter draw its noise, and shows the result
to a few practice AIs, each through its own random edit, as the slow tool's last layer does
(cloak/finder_pass.py; its edits are used as they are). What they ask to change goes back
through the painter, so it learns what works on photos in general.

Every photo is drawn at a strength of its own (weakest= to strongest=, times the allowance), so
the finished painter can be asked for a gentler or a stronger picture.

Many machines can practise side by side (worker=, shelf=): each on its own photos, and every few
minutes they swap what they learned (painter_mix.py). Each hands in what it changed and goes on
from the sum of everybody's changes, keeping what it learned meanwhile. A swap that fails costs
nothing: the machine goes on alone and hands it in next time. until= is the moment (seconds since
1970) at which all of them stop, also those that began late; the pace follows that common clock.

An AI is asked the more often the more of the person it still finds; with thrift= above 0 also
the less often the longer it takes (its odds are divided by its seconds to that power).

pieces=1: the cut-out AIs read a piece of the photo instead of all of it (cloak/real/pieces.py), several times as quick.
drown=: how much it counts that an AI's inner picture becomes unlike the one without noise and the same everywhere
(cloak/real/base.py, drowned), next to its answers; asked=: the share of the looks in which it has to answer at all.
(For the finders, and for the cut-out AIs when they read pieces.) centred=: so much of drown is about what tells the photo's
places apart, not about what they have in common (for one photo, MobileSAM, 12 steps: match 29 instead of 48 and 30 as against 28).
kinds=: with more than one texture the noise is laid out in fake patches (cloak/patches.py), anew in every step. The goals
are then: every place looks like its own texture and unlike the others; a tap or a box returns the fake patch there and not the
person (an empty answer is no good, the app would take the whole photo); a finder takes the patches of the first texture for people.
tell= weighs "the textures must be told apart". scraps=1: the same aim without patches: a tap returns a small scrap round it, and a
finder something that is nobody.
only_skin=1: only the repeated pattern is taught, the network stays silent; a later run can go on from there with the network.
level=1: the network's answer may not be the same in every 4 x 4 cell; level=17: nor in all of 17 x 17 cells.
mix=: a bank of so many textures as large as the skin; the network says how much of each every cell gets, instead of drawing pixels. (lr is the network's pace, wall_lr and skin_lr are times that:
with lr=1e-3 the network ran into stripes of 4 pixels within a minute and swung to and fro there for good, 26 Dec.)
readers=, reading=: AIs that only read a picture (cloak/real/readers.py), and the share of the looks they get.
check=: every so many seconds the same questions about the same few photos, which are kept out of the practice:
how well the cut-outs still match the person (100 = exactly), how many are still good, how many are empty or the whole photo.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak import finder_pass as L, painter, transforms as T  # noqa: E402
from cloak.real.base import drowned, patched, shares_of  # noqa: E402
from cloak.real.hard import finder_team  # noqa: E402
from cloak.real.inside import Inside  # noqa: E402
from cloak.real.pieces import Pieces, can  # noqa: E402
from cloak.real.pointed import Pointed  # noqa: E402
from cloak.real.readers import Reader, alike  # noqa: E402
from cloak.scrubbed import scrubbed  # noqa: E402
from cloak.verify import predict_all  # noqa: E402
from cloak.visibility import allowed_map  # noqa: E402

PEOPLE, FACE = 7, 8  # the map of the people: number of the person (1, 2, 3), plus 8 on a face
CUTTERS = "mobilesam,efficientsam,sam2,efficientvit"
FINDERS = "g_selfie,g_deeplab,lraspp,deeplab_mobile,ormbg,u2netp,u2net,isnet,eomt,tracer,inspyrenet,g_parts,g_touch,modnet,pphumanseg"
DEFAULTS = dict(minutes=60.0, seed=0, worker=0, threads=4, looks=2, lr=1e-3, lr_end=0.1, wall_lr=10.0, soften=0.5, weakest=0.7, strongest=1.4, cleaned=0.25, cutters=CUTTERS, finders=FINDERS,
                pointing=0.6, thrift=0.0, width=48, depths="2-3-4-5", start="", shelf="", swap=600.0, wait=180.0, until=0.0, photos=0, half="auto", say=20,
                pieces=0, plain=0.15, whole_cleaned=1.0, skin=0, skin_lr=100.0, check=0.0, check_photos=4, only_skin=0, drown=0.0, asked=1.0, hold=1.0, kinds=1, fakes=0.5, tell=1.0, scraps=0, lines=4.0, readers="", reading=0.15, level=0, mix=0, bank_lr=10.0, centred=0.0)
MARGIN = 32  # pixels round a piece that are edited with it and then cut off


def settings(argv):
    given = dict(a.split("=", 1) for a in argv)
    if set(given) - set(DEFAULTS):
        raise SystemExit(f"unknown settings: {', '.join(set(given) - set(DEFAULTS))}")
    return {k: type(v)(given.get(k, v)) for k, v in DEFAULTS.items()}


def edited(look, who, eye, rng, cleaned, plain):
    """The picture after one random edit, or the piece of it that a cut-out AI is to read: (picture, who is in it), or None: nobody is left."""
    small = isinstance(eye, Pieces)
    roll = (rng.random() - plain) / max(1e-9, 1.0 - plain)  # below 0: as it is; of the others a third only uploaded, two thirds moved
    if roll >= L.MOVED_LOOKS["upload"] / (1.0 - L.MOVED_LOOKS["plain"]):
        look, who = L._moved(look, who, rng)
        uploaded = rng.random() < L.MOVED_LOOKS["upload_moved"]
    else:
        uploaded = roll >= 0
    if small:
        place = eye.pick(look, who, rng)
        if place is None:
            return None
        (top, bottom, left, right), (h, w) = place, look.shape[-2:]
        off = min(MARGIN, top), min(MARGIN, h - bottom), min(MARGIN, left), min(MARGIN, w - right)
        look = look[..., top - off[0] : bottom + off[1], left - off[2] : right + off[3]]
        who = who[..., top:bottom, left:right]
    if uploaded:
        look = T.upload(look, torch.from_numpy(rng.random(T.P_LEN).astype(np.float32)))
    if rng.random() < cleaned:
        look = scrubbed(look, L.CLEANER[0] + (L.CLEANER[1] - L.CLEANER[0]) * rng.random())
    if small:
        look = look[..., off[0] : off[0] + bottom - top, off[2] : off[2] + right - left]
    return look, who


def one_look(now, photo, outline, everybody, eye, rng, cleaned, fast=False, plain=0.15, inner=None, drown=0.0, asked=1.0, plan=None, kinds=1, fakes=0.5, tell=1.0, scraps=0, centred=0.0):
    """One practice AI looks at the picture through one random edit:
    (what to bring down, the share of the person it still finds, or None when it was not asked).
    inner: the finder's inner picture (cloak/real/inside.py); then that has to be drowned as well.
    plan: the fake patches of this photo; `outline` and `everybody` then carry a second map, the number of every pixel's patch."""
    own, small = getattr(eye, "own_ways", False), isinstance(eye, Pieces)
    who, shrink, clean = outline if own else everybody, None, None  # (somebody points at one person; a finder takes everybody)
    reads = isinstance(eye, Reader)
    if inner or reads or small and eye.sam.feature_weight:  # the photo without noise goes the same way (but for the noise remover, which is slow)
        twin = np.random.default_rng(0)
        twin.bit_generator.state = rng.bit_generator.state
        with torch.no_grad():
            clean = edited(photo, who, eye, twin, 0.0, plain)
    found = edited(now, who, eye, rng, cleaned, plain)
    if found is None:
        return now.new_zeros(()), 0.0
    look, who = found
    who, patch = who[:, :1], who[:, 1:] if plan is not None else None
    on_face, who = (who > 1.5).float(), who.clamp(max=1)
    about = {} if plan is None else dict(patch=patch, kind=plan.kind, kinds=kinds)
    if small:
        pass
    elif own:
        eye.outline, eye.face = who, on_face
        eye.patch, eye.kind, eye.kinds = patch, plan.kind if plan is not None else None, kinds
    elif rng.random() < L.MOVED_LOOKS["other_shrink"]:
        shrink = L._another_shrink(rng, eye.side)
    if getattr(eye, "tapped", False):
        eye.tap = L._tap_on(who, rng)
    if reads:
        with torch.autocast("cpu", torch.bfloat16, enabled=fast):
            with torch.no_grad():
                before = eye.maps(clean[0])
            maps = eye.maps(look)
        if plan is None:
            goal = drowned(maps, before, eye.average(maps), centred)
        else:
            shares = shares_of(patch, plan.kind, kinds, [m.shape[-2:] for m in maps])
            goal = patched(maps, before, eye.average(maps, shares), shares, tell)
        (way,) = torch.autograd.grad(goal, look)
        carrier = (way / (way.abs().mean() + 1e-20) * look).sum()
        return carrier - carrier.detach() + 10.0 * goal.detach(), alike(maps, before)
    with torch.autocast("cpu", torch.bfloat16, enabled=fast):
        if inner and clean:
            with torch.no_grad():
                eye.score(clean[0]) if shrink is None else eye.score_at(shrink(clean[0]))
            before = inner.maps()
        score = eye.score(look, who, on_face, clean and clean[0], **about) if small else eye.score(look) if shrink is None else eye.score_at(shrink(look))
        if own:
            return eye.against(score)
    score = score.float()
    seen = F.interpolate(who, size=score.shape[-2:], mode="area")
    if plan is not None:  # the patches of the first texture are what it should take for people, wherever they lie
        fake = shares_of(patch, plan.kind, kinds, [score.shape[-2:]])[0][:1][None]
        seen, others = seen * (1 - fake), (1 - seen) * (1 - fake)
    part, still = (F.relu(score + L.SURE) * seen).sum() / (seen.sum() + 1.0), float(((score > 0) * seen).sum() / (seen.sum() + 1.0))
    if plan is not None:
        part = part + fakes * (F.relu(L.SURE - score) * fake).sum() / (fake.sum() + 1.0) + 0.25 * (F.relu(score + L.SURE) * others).sum() / (others.sum() + 1.0)
    elif scraps:  # it should find something, only not a person: whatever it is most inclined to take elsewhere
        elsewhere = score[seen < 0.05]
        if len(elsewhere) > 0.05 * score.numel():
            part = part + fakes * F.relu(L.SURE - elsewhere.topk(max(1, int(0.03 * score.numel()))).values).mean()
    if not (inner and clean):
        return part, still
    maps = inner.maps()
    if plan is None:
        goals = [(drown, drowned(maps, before, inner.average(maps), centred))]
    else:  # (its places cover the photo; EoMT has the photo in the corner of a square)
        h, w = patch.shape[-2:]
        whole = F.pad(patch, (0, max(h, w) - w, 0, max(h, w) - h)) if eye.name == "eomt" and shrink is None else patch
        shares = shares_of(whole, plan.kind, kinds, [m.shape[-2:] for m in maps])
        goals = [(drown, patched(maps, before, inner.average(maps, shares), shares, tell))]
    if rng.random() < asked and part.requires_grad and float(part) > 0:
        goals.append((1.0, part))
    change = 0.0
    for n, (weight, goal) in enumerate(goals):  # each of them equally loud, whatever its size
        (way,) = torch.autograd.grad(goal, look, retain_graph=n + 1 < len(goals))
        change = change + weight * way / (way.abs().mean() + 1e-20)
    carrier = (change * look).sum()
    return carrier - carrier.detach() + part.detach() + 10.0 * goals[0][1].detach(), still  # (so the pull does not fade once this finder is fooled)


def wish(part, now):
    """The change this look asks for, every look equally loud (the last bit of the way is taken gently)."""
    if not part.requires_grad:
        return None
    way = torch.autograd.grad(part, now)[0].float()
    size = float(way.abs().mean())
    return way * (min(1.0, float(part)) / size) if math.isfinite(size) and size > 0 else None


class Photos:
    """The practice photos of this machine, in a new order every round, framed a little differently every time."""

    def __init__(self, folder, rng, most=0, aside=0):
        self.folder, self.rng, self.order = Path(folder), rng, []
        self.names = sorted(n for f in self.folder.glob("kept_*.json") for n in json.loads(f.read_text()))
        self.names = self.names[:most] if most else self.names
        self.aside, self.names = self.names[:aside], self.names[aside:]  # (never practised on)

    def next(self):
        rng = self.rng
        if not self.order:
            self.order = [self.names[i] for i in rng.permutation(len(self.names))]
        name = self.order.pop()
        rgb = R.load_photo(self.folder / f"{name}.jpg")
        who = np.asarray(Image.open(self.folder / f"{name}.png").convert("L"))
        if who.shape != rgb.shape[:2]:
            raise ValueError(f"{name}: the photo and the map of its people differ in size")
        if rng.random() < 0.3:  # closer in: keep most of the people
            h, w = who.shape
            ch, cw = round(h * rng.uniform(0.6, 0.95)), round(w * rng.uniform(0.6, 0.95))
            top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
            part = who[top : top + ch, left : left + cw]
            if (part > 0).sum() > 0.6 * (who > 0).sum():
                rgb, who = rgb[top : top + ch, left : left + cw], part
        if rng.random() < 0.5:
            rgb, who = rgb[:, ::-1], who[:, ::-1]
        rgb = np.ascontiguousarray(rgb)
        scale = painter.CANVAS / max(rgb.shape[:2])
        if abs(scale - 1) > 1e-3:
            size = max(64, round(rgb.shape[1] * scale)), max(64, round(rgb.shape[0] * scale))
            rgb, who = np.array(Image.fromarray(rgb).resize(size, Image.BICUBIC)), np.array(Image.fromarray(np.ascontiguousarray(who)).resize(size, Image.NEAREST))
        return name, rgb, np.ascontiguousarray(who)


def outlines(who, rng):
    """(one of the people, everybody): 1 on a person, 2 on a face, as 1 x 1 x h x w."""
    person = who & PEOPLE
    sizes = np.bincount(person.ravel(), minlength=4)[1:4].astype(float)
    one = 1 + int(rng.choice(3, p=sizes / sizes.sum()))
    face = (who & FACE) > 0
    both = [((person == one), face), (person > 0, face)]
    return [torch.from_numpy((you * (1.0 + f)).astype(np.float32))[None, None] for you, f in both]


class Check:
    """The same questions about the same few photos every time: how well do the cut-outs still match the person?"""

    def __init__(self, photos, cutters, finders=(), readers=(), strength=1.0):
        self.sams, self.strength, self.began, self.shown = {n: R.MODELS[n]() for n in cutters}, strength, time.time(), []
        self.finders, self.size = [f for f in finders if not f.tapped], 0.0  # (these are asked for everybody in the photo)
        self.readers, self.read = readers, {}  # (how much of what they read without the noise they still read)
        for name in photos.aside:
            rgb = R.load_photo(photos.folder / f"{name}.jpg", painter.CANVAS)
            who = np.asarray(Image.open(photos.folder / f"{name}.png").convert("L")) & PEOPLE
            h, w = rgb.shape[:2]
            side = max(h, w)
            real = np.zeros((side, side), bool)
            real[:h, :w] = who == 1
            if real.sum() > 400:
                self.shown.append((painter.working_copy(rgb), real, who > 0, [q for asks in R.pointing(real).values() for q in asks[:1]]))
        self.before = self.ask(None)

    @torch.no_grad()
    def ask(self, net):
        found, sizes, self.kinds = {}, [], {}
        for number, (photo, real, people, questions) in enumerate(self.shown):
            picture = photo
            if net is not None:
                noise, _ = painter.drawn(net, photo, painter.allowance(photo) * self.strength, painter.new_plan(net, photo, 1000 + number))
                picture = ((photo + noise).clamp(0, 1) * 255).round() / 255
                sizes.append(float(-10 * torch.log10((picture - photo).pow(2).mean() + 1e-12)))
            h, w = photo.shape[-2:]
            square = F.pad(picture, (0, len(real) - w, 0, len(real) - h))
            for n, sam in self.sams.items():
                for points, box in questions:
                    mask = predict_all(sam, square, points, box)[0][:h, :w]
                    here = real[:h, :w]
                    fits, share, you = float((mask & here).sum() / max(1, (mask | here).sum())), float(mask.mean()), float(here.mean())
                    found.setdefault(n, []).append(fits)
                    good = fits >= 0.6 or share < 0.01 and you >= 0.6  # (as in painter_exam.answer)
                    self.kinds.setdefault(n, []).append((good, not good and (share < 0.01 or share > 0.7)))
                sam._seen = None
            for finder in self.finders:
                mask = F.interpolate(finder.score(picture).float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy() > 0
                found.setdefault(finder.name, []).append(float((mask & people).sum() / max(1, (mask | people).sum())))
            for reader in self.readers:
                maps = reader.maps(picture)
                found.setdefault(reader.name, []).append(alike(maps, self.read.setdefault((reader.name, number), maps)))
        self.size = float(np.mean(sizes)) if sizes else 0.0
        return found

    def say(self, net):
        now = self.ask(net)
        print(f"check at {(time.time() - self.began) / 60:.0f} min, noise {self.size:.1f} dB, on {len(self.shown)} photos kept aside, 100 = cut out exactly: "
              + ", ".join(f"{n} {100 * np.mean(v):.0f} (untouched {100 * np.mean(self.before[n]):.0f}" + ("; good %.0f, empty or whole %.0f" % tuple(100 * np.mean(self.kinds[n], 0)) if n in self.kinds else "") + ")"
                          for n, v in now.items()), flush=True)


def along(x, length, across):
    """The average over `length` pixels to both sides together, down the picture or across it."""
    pad = (length // 2, length // 2, 0, 0) if across else (0, 0, length // 2, length // 2)
    return F.avg_pool2d(F.pad(x, pad, mode="replicate"), (1, length) if across else (length, 1), stride=1)


def pull_back(noise, threshold, lines=0.0):
    """The pull towards noise the eye does not see (as in engine.py): stronger the more a change shows, soft broad shapes most.
    lines: and long straight lines this much, up and down or across; a repeated pattern easily makes a grid of them."""
    with torch.no_grad():
        shown = T.luma(noise) * 255.0 / threshold
        bands = T.gaussian_blur(T.gaussian_blur(shown, 3.0, radius=9), 3.0, radius=9)
        if lines:
            bands = bands + 0.5 * lines * sum(along(along(shown, 65, way), 65, way) for way in (False, True))
        return (shown + 2.0 * bands) / threshold


def met(notes):
    """The AIs a painter practised on, from its notes (the first ones did not write it down: they all had the usual teams)."""
    return list(notes.get("practised") or f"{CUTTERS},{FINDERS}".split(","))


def met_before(how):
    """Those the painter it starts from had practised on."""
    return met(painter.load(how["start"])[1]) if how["start"] else []


def beginning(how):
    """The painter everybody starts from: the same on every machine, only then can changes be added up."""
    if how["start"]:
        net, notes = painter.load(how["start"])
        print(f"going on from {how['start']}: {notes}", flush=True)
    else:
        torch.manual_seed(1234)
        net = painter.Painter(how["width"], tuple(int(d) for d in how["depths"].split("-")), skin=how["skin"], kinds=how["kinds"], level=how["level"], mix=how["mix"])
        if how["only_skin"]:
            torch.nn.init.zeros_(net.leave.weight)  # the network adds nothing yet
    net.only_skin = bool(how["only_skin"])
    return net


class Swap:
    """Trades what was learned with the other machines, beside the practice."""

    def __init__(self, shelf, worker, out, net, wait, practised=()):
        self.shelf, self.worker, self.out, self.wait, self.practised = shelf, worker, Path(out), wait, list(practised)
        self.thread, self.count, self.newest = None, 0, ""
        self.sent, self.given, self.mix = None, False, None
        here = self.out / f"here_w{worker:02d}.pt"
        torch.save(worker, here)
        try:  # say that this machine is there
            self.shelf.hand_in(here, tries=2)
        except Exception as e:
            print(f"    (could not say that it is here: {type(e).__name__}: {str(e)[:160]})", flush=True)
        for turn in range(5):  # when it comes late, it starts from what the others have learned by now
            try:
                self._fetch()
                break
            except Exception as e:
                print(f"    (no answer about an earlier sum: {type(e).__name__}: {str(e)[:160]})", flush=True)
                time.sleep(15 * (turn + 1))
        if self.mix is not None:
            net.load_state_dict(self.mix)
            print(f"    starting from {self.newest[:-3]}", flush=True)
        self.base, self.mix = self._copy(net), None

    @staticmethod
    def _copy(net):
        return {k: v.detach().clone() for k, v in net.state_dict().items()}

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, net, last=False):
        """Hand in what changed since the last common ground, and fetch the newest sum of all."""
        self.count += 1
        self.sent = self._copy(net)
        path = self.out / f"change_w{self.worker:02d}_{self.count:04d}.pt"
        torch.save({"worker": self.worker, "last": last, "practised": self.practised, "weights": {k: v - self.base[k] for k, v in self.sent.items()}}, path)
        self.thread = threading.Thread(target=self._trade, args=(path, last), daemon=True)
        self.thread.start()

    def _fetch(self):
        there = self.shelf.files()
        newest = max((n for n in there if n.startswith("mix_")), default="")
        if newest > self.newest:
            self.mix = torch.load(self.shelf.take(there[newest], self.out / "mix.pt"), map_location="cpu", weights_only=True)
            self.newest = newest

    def _trade(self, path, last):
        try:
            self.shelf.hand_in(path, tries=8 if last else 2)  # (the last one is worth waiting for: twelve minutes in all)
            self.given = True
            if last:
                return
            time.sleep(self.wait)  # by then the new sum holds this change as well
            self._fetch()
        except Exception as e:  # the next swap may work; until then this machine goes on alone
            print(f"    (a swap did not work: {type(e).__name__}: {str(e)[:160]})", flush=True)
        finally:
            for left in self.out.glob(f"*_w{self.worker:02d}*.pt"):
                left.unlink(missing_ok=True)

    def settle(self, net):
        """After a trade: go on from the sum of all, plus what was learned here since the change was handed in."""
        if self.busy() or not self.given:
            return False
        joined = self.mix is not None
        if joined:
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    v += self.mix[k] - self.sent[k]
        self.base, self.given, self.mix = self.mix if joined else self.sent, False, None
        return joined


def quicker(eyes, photos, rng):
    """Which AIs answer faster in half precision on this machine without asking for another change."""
    flags = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    if not ("avx512_bf16" in flags or "amx_bf16" in flags or " bf16 " in flags):
        print("half precision: this processor has none", flush=True)
        return set()
    _, rgb, who = photos.next()
    photo = painter.working_copy(rgb)
    now = photo.clone().requires_grad_(True)
    one, everybody = outlines(who, rng)
    chosen = set()
    for eye in eyes:
        ways, times = [], []
        if isinstance(eye, Pieces):  # (the test has to go through the questions as well)
            usual, eye.sam.asked = eye.sam.asked, 1.0
        for fast in (False, True, False, True):
            if hasattr(eye, "rng"):
                eye.rng = np.random.default_rng(5)
            began = time.time()
            try:
                ways.append(wish(one_look(now, photo, one, everybody, eye, np.random.default_rng(3), 0.0, fast)[0], now))
            except Exception as e:
                print(f"    {eye.name}: not in half precision ({type(e).__name__})", flush=True)
                ways.append(None)
            times.append(time.time() - began)
            if ways[-1] is None:
                break
        if isinstance(eye, Pieces):
            eye.sam.asked, eye.sam.common = usual, None
        if len(ways) == 4 and ways[-1] is not None:
            alike = float(F.cosine_similarity(ways[2].flatten(), ways[3].flatten(), dim=0))
            use = alike > 0.8 and times[3] < 0.85 * times[2]
            print(f"    {eye.name}: {times[2]:.1f} s a look, in half precision {times[3]:.1f} s, the same wish {alike:.2f}{' -> half' if use else ''}", flush=True)
            if use:
                chosen.add(eye.name)
        if hasattr(eye, "rng"):
            eye.rng = np.random.default_rng(int(rng.integers(1 << 30)))
        if isinstance(eye, Reader):
            eye.common = None
    return chosen


def quicker_painter(net, photos):
    """Is the painter itself quicker in half precision here, and learns the same? (it is most of what a step takes)"""
    if net.only_skin:
        return False
    photo = painter.working_copy(photos.next()[1])
    room, plan, ways, times = painter.allowance(photo), painter.new_plan(net, photo, 1), [], []
    pull = torch.randn(photo.shape, generator=torch.Generator().manual_seed(2))
    for fast in (False, True, False, True):
        began = time.time()
        net.zero_grad()
        with torch.autocast("cpu", torch.bfloat16, enabled=fast):
            noise, _ = painter.drawn(net, photo, room, plan)
        noise.backward(pull)
        ways.append(torch.cat([p.grad.flatten() / (p.grad.norm() + 1e-20) for p in net.parameters() if p.grad is not None]))
        times.append(time.time() - began)
    net.zero_grad()
    alike = float(F.cosine_similarity(ways[2], ways[3], dim=0))
    use = alike > 0.95 and times[3] < 0.85 * times[2]
    print(f"    the painter: {times[2]:.1f} s there and back, in half precision {times[3]:.1f} s, the same wish {alike:.3f}{' -> half' if use else ''}", flush=True)
    return use


def main():
    folder, out, how = Path(sys.argv[1]), Path(sys.argv[2]), settings(sys.argv[3:])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(how["threads"])
    net = beginning(how)
    rng = np.random.default_rng([how["seed"], how["worker"]])
    torch.manual_seed(int(rng.integers(1 << 31)))
    photos = Photos(folder, rng, how["photos"], how["check_photos"] if how["check"] else 0)
    cutters, finders = ([n for n in how[k].split(",") if n] for k in ("cutters", "finders"))
    R.with_extra(cutters)
    eyes = [Pointed(R.MODELS[n](), seed=int(rng.integers(1 << 30)), face=True) for n in cutters] + (finder_team(finders) if finders else [])
    readers = [Reader(n) for n in how["readers"].split(",") if n]
    check = Check(photos, cutters, eyes[len(cutters) :], readers) if how["check"] else None
    for e in eyes[: len(cutters)]:
        e.sam.tell, e.sam.scraps = how["tell"], bool(how["scraps"])
    if how["pieces"]:
        eyes = [Pieces(e) if isinstance(e, Pointed) and can(e.sam) else e for e in eyes]
        for e in eyes:
            if isinstance(e, Pieces):
                e.sam.feature_weight, e.sam.asked, e.sam.centred = how["drown"], how["asked"], how["centred"]
    inner = {e.name: Inside(e) for e in eyes[len(cutters) :]} if how["drown"] else {}
    for name, one in inner.items():
        print(f"    {name}'s inner picture: {one}", flush=True)
    practised = sorted({*cutters, *finders, *(r.name for r in readers), *met_before(how)})
    print(f"worker {how['worker']}: {len(photos.names)} photos, {len(cutters)} cut-out AIs, {len(finders)} finders, {len(readers)} readers, painter of {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M numbers", flush=True)
    fast = quicker(eyes + readers, photos, rng) if how["half"] == "auto" else set()
    half = how["half"] == "auto" and bool(fast) and quicker_painter(net, photos)
    rest = [p for name, p in net.named_parameters() if name not in ("wall", "skin", "bank")]
    groups = [] if how["only_skin"] else [{"params": rest, "pace": 1.0}, {"params": [net.wall], "pace": how["wall_lr"]}]
    groups += [] if net.bank is None or how["only_skin"] else [{"params": [net.bank], "pace": how["bank_lr"], "weight_decay": 0.0}]
    groups += [] if net.skin is None else [{"params": [net.skin], "pace": how["skin_lr"], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=how["lr"], betas=(0.9, 0.99), weight_decay=0.01)
    left = {e.name: 1.0 for e in eyes + readers}  # the share of the person each AI saw in its latest looks
    swap = None
    if how["shelf"]:
        from painter_mix import Shelf

        swap = Swap(Shelf(how["shelf"]), how["worker"], out, net, how["wait"], practised)
    began = swapped = said = time.time()
    end, step, seen, took, log, parts, checked = how["until"] or began + 60 * how["minutes"], 0, {}, {}, [], {}, began
    while time.time() < end:
        step += 1
        done = 1 - (end - time.time()) / (60 * how["minutes"])  # (on the common clock when there is one)
        for group in opt.param_groups:
            group["lr"] = group["pace"] * how["lr"] * min(1.0, step / 30) * (how["lr_end"] + (1 - how["lr_end"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, done)))))
        name, rgb, who = photos.next()
        one, everybody = outlines(who, rng)
        photo = painter.working_copy(rgb)
        more = how["weakest"] * (how["strongest"] / how["weakest"]) ** rng.random()
        room = painter.allowance(photo) * more
        plan = painter.new_plan(net, photo, int(rng.integers(1 << 62)))
        if net.kinds > 1:  # the number of every pixel's patch goes along with the outlines through every edit
            cells = torch.from_numpy(plan.which + 1).float()[None, None]
            patch = F.interpolate(cells, scale_factor=painter.CELL, mode="nearest")[..., : photo.shape[-2], : photo.shape[-1]]
            one, everybody = torch.cat((one, patch), 1), torch.cat((everybody, patch), 1)
        with torch.autocast("cpu", torch.bfloat16, enabled=half):
            noise, raw = painter.drawn(net, photo, room, plan)
        now = (photo + noise).detach().clamp(0, 1).requires_grad_(True)
        pull, votes = torch.zeros_like(now), 0
        for _ in range(how["looks"]):
            group = eyes[: len(cutters)] if len(cutters) and (rng.random() < how["pointing"] or not finders) else eyes[len(cutters) :]
            if readers and (rng.random() < how["reading"] or not group):
                group = readers
            usual = np.mean([np.mean(v) for v in took.values()]) if took else 1.0
            odds = np.array([(left[e.name] + L.SPARE) / (np.mean(took[e.name][-30:]) if e.name in took else usual) ** how["thrift"] for e in group])
            eye = group[int(rng.choice(len(group), p=odds / odds.sum()))]
            looked = time.time()
            pointed = eye in eyes[: len(cutters)]
            part, still = one_look(now, photo, one, everybody, eye, rng, how["cleaned"] * (1.0 if isinstance(eye, Pieces) else how["whole_cleaned"]), eye.name in fast, how["plain"], inner.get(eye.name), how["drown"], how["asked"], plan if net.kinds > 1 else None, net.kinds, how["fakes"], how["tell"], how["scraps"], how["centred"])
            parts.setdefault(pointed if group is not readers else None, []).append(float(part))
            if still is not None:
                left[eye.name] += 0.1 * (still - left[eye.name])
                seen.setdefault(eye.name, []).append(still)
            way = wish(part, now)
            took.setdefault(eye.name, []).append(time.time() - looked)
            if way is not None:
                pull, votes = pull + way, votes + 1
        opt.zero_grad()
        if votes:
            threshold = torch.from_numpy(allowed_map(rgb).astype(np.float32))[None, None].clamp(min=1.0)
            pull = pull / votes + how["soften"] * pull_back(noise, threshold, how["lines"])
            # what the picture should change by, sent back through the painter; answers past the end of their room
            # (tanh: 1.5 is 0.91 of it) are called back, the louder the further, or they would never turn round again
            (way,) = torch.autograd.grad(noise, raw, pull, retain_graph=True)
            far = raw.detach()
            way = way + how["hold"] * way.abs().mean() * F.relu(far.abs() - 1.5) * far.sign()
            raw.backward(way / way.numel() ** 0.5)
            for group in opt.param_groups:  # each on its own: the network's pull is far greater than the pattern's
                torch.nn.utils.clip_grad_norm_(group["params"], 1.0)
            opt.step()
        if swap and swap.settle(net):
            print(f"    {time.time() - began:6.0f}s: going on from {swap.newest[:-3]}", flush=True)
        if swap and time.time() - swapped > how["swap"] and not swap.busy() and end - time.time() > how["wait"] + 60:
            swapped = time.time()
            swap.start(net)
        if step % how["say"] == 0:
            with torch.no_grad():
                size = float(-10 * torch.log10(noise.pow(2).mean() + 1e-12))
            log.append(size + 20 * math.log10(more))
            groups = [np.mean([v for e in g for v in seen.get(e.name, [])] or [np.nan]) for g in (eyes[: len(cutters)], eyes[len(cutters) :])]
            asked = ", ".join(f"{np.mean(parts[k]):.2f} ({n})" for k, n in ((True, "cut-outs"), (False, "finders"), (None, "readers")) if k in parts)
            full = 100 * float((raw.detach().abs() > 2).float().mean())
            cells = F.pixel_unshuffle(raw.detach()[..., : raw.shape[-2] // 4 * 4, : raw.shape[-1] // 4 * 4], 4)
            stripes = 100 * float(cells.mean((2, 3)).pow(2).mean() / cells.pow(2).mean())  # the same in every 4 x 4 cell
            print(f"{time.time() - began:6.0f}s step {step}: {full:.0f} in 100 at the limit, {stripes:.0f} stripes, still found {100 * groups[0]:.0f} (cut-outs) {100 * groups[1]:.0f} (finders) in 100, noise {np.mean(log[-5:]):.1f} dB, {(time.time() - said) / how['say']:.1f} s a step, to bring down {asked}", flush=True)
            seen, said, parts = {}, time.time(), {}
        if check and time.time() - checked > how["check"]:
            check.say(net)
            checked = time.time()
        if step % 60 == 0:  # (should the machine be stopped, not everything is lost)
            painter.save(net, out / "painter.pt", steps=step, minutes=round((time.time() - began) / 60), practised=practised)
    painter.save(net, out / "painter.pt", steps=step, minutes=how["minutes"], practised=practised)
    if swap:
        if swap.thread:
            swap.thread.join(900)
        swap.settle(net)
        swap.start(net, last=True)
        swap.thread.join(900)
    if check:
        check.say(net)
    print("what each AI still saw at the end:", ", ".join(f"{k} {100 * v:.0f}" for k, v in sorted(left.items(), key=lambda t: -t[1])), flush=True)
    print("seconds a look:", ", ".join(f"{k} {np.mean(v):.1f}" for k, v in sorted(took.items(), key=lambda t: -np.mean(t[1]))), flush=True)


if __name__ == "__main__":
    main()
