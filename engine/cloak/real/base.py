"""What every real model adapter has in common.

All of them take the same square canvas the engine works on: (1, 3, S, S), RGB
in 0..1, photo at the top-left, the rest (bottom/right) exactly zero. Points and
boxes are fractions of that canvas. Masks come back covering the whole canvas.
"""
from __future__ import annotations

import collections
import pickle
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..surrogates import Segmenter, _fit, bounding_box, grow, middle_points, pick_point

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
CODE = MODELS_DIR / "code"
WEIGHTS = MODELS_DIR / "weights"


def use_code(folder: str):
    """Make one downloaded project importable."""
    path = str(CODE / folder)
    if path not in sys.path:
        sys.path.insert(0, path)


@contextmanager
def alone(folder: str, names=(), stand_ins=None):
    """Import from one downloaded project whose parts have everyday names (`names`: model, util, ...),
    which another project may use as well: neither gets to see the other's.
    `stand_ins`: {name: module} to be found instead of the real one meanwhile."""
    names = {*names, *(n.split(".")[0] for n in stand_ins or {})}
    path, kept = sys.path[:], {n: m for n, m in sys.modules.items() if n.split(".")[0] in names}
    for n in kept:
        del sys.modules[n]
    sys.modules.update(stand_ins or {})
    sys.path[:] = [str(CODE / folder)] + [p for p in path if not Path(p).resolve().is_relative_to(CODE.resolve())]
    try:
        yield
    finally:
        for n in [n for n in sys.modules if n.split(".")[0] in names]:
            del sys.modules[n]
        sys.modules.update(kept)
        sys.path[:] = path


_STORAGE = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


def _tensor_later(storage, offset, size, stride, *_unused):
    return ("tensor", storage, int(offset), tuple(size), tuple(stride))


class _PlainData(pickle.Unpickler):
    """Reads an old-style (before 2020) weights file strictly as data.

    Only tensors, their raw numbers and ordered dictionaries are accepted. Anything
    else in the file is refused, so the file cannot run code.
    """

    def __init__(self, file):
        super().__init__(file)
        self.kinds = {}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _tensor_later
        if module in ("torch", "torch.cuda") and name in _STORAGE:
            return _STORAGE[name]
        raise pickle.UnpicklingError(f"the weights file asks for {module}.{name}, which is not plain data")

    def persistent_load(self, record):
        kind, dtype, key, _where, _count, view = record
        if kind != "storage" or view is not None:
            raise pickle.UnpicklingError("unexpected record in the weights file")
        self.kinds[key] = dtype
        return key


def _load_old_format(path):
    with open(path, "rb") as f:
        if _PlainData(f).load() != 0x1950A86A20F9469CFC6C:
            raise pickle.UnpicklingError("not a PyTorch weights file")
        _PlainData(f).load()  # format version
        _PlainData(f).load()  # notes about the machine that saved it
        body = _PlainData(f)
        state = body.load()
        numbers = {}
        for key in _PlainData(f).load():
            count = int.from_bytes(f.read(8), "little")
            dtype = np.dtype(body.kinds[key])
            numbers[key] = torch.from_numpy(np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype).copy())
    out = collections.OrderedDict()
    for name, value in state.items():
        _, key, offset, size, stride = value
        out[name] = torch.as_strided(numbers[key], size, stride, offset).clone()
    return out


def load_state(path):
    """Read a weights file as data only, never as code."""
    if zipfile.is_zipfile(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    return _load_old_format(path)


def resize(t, size):
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False, antialias=True)


def photo_extent(x):
    """(height, width) of the photo inside the canvas; the padding is exactly zero."""
    used = x[0].detach().abs().sum(0) > 0
    if not bool(used.any()):
        return x.shape[-2], x.shape[-1]
    return int(torch.nonzero(used.any(1)).max()) + 1, int(torch.nonzero(used.any(0)).max()) + 1


class _Stop(Exception):
    """Ends a reading of the clean photo as soon as the early layer has been noted."""


def soften(out, share):
    """The same numbers, but only `share` of any pull on them is passed back."""
    return out * share + (out * (1.0 - share)).detach()


def drowned(feats, clean, common, centred=0.0):
    """How far an inner picture is from being drowned by the noise (4 to 0): it should be unlike the one without noise,
    and everywhere the same, whatever the photo. (Noise that must work on every photo hardly learns from "this answer
    must be wrong", because every photo pulls another way: Han et al., "SAM meets UAP", 2023, who use a contrastive
    loss. Here `common` is the average place in the pictures with noise so far.)
    centred: so much of the goal is about what tells the photo's places apart (each less the photo's average place), not
    about what they all have in common anyway: that is what a cut-out goes by."""
    left = 0.0
    if centred < 1.0:
        far = sum(1.0 + F.cosine_similarity(f, c, dim=1).mean() for f, c in zip(feats, clean))
        same = sum(1.0 - F.cosine_similarity(f, m.expand_as(f), dim=1).mean() for f, m in zip(feats, common))
        left = (1.0 - centred) * (far + same)
    if centred > 0.0:
        middles = [c.mean((2, 3), keepdim=True) for c in clean]
        left = left + centred * 2.0 * sum(1.0 + F.cosine_similarity(f - m, c - m, dim=1).mean() for f, c, m in zip(feats, clean, middles))
    return left / len(feats)


def shares_of(patch, kind, kinds, sizes):
    """How much of every place of an inner picture lies under each texture (kinds x h x w for each of the sizes).
    patch: 1 x 1 x h x w, the number of the fake patch plus 1, 0 where there is no photo; kind: every patch's texture."""
    texture = torch.from_numpy(np.concatenate(([0], np.asarray(kind) + 1)))[patch[0, 0].long()]
    each = F.one_hot(texture, kinds + 1)[..., 1:].permute(2, 0, 1)[None].float()
    return [F.interpolate(each, size=size, mode="area")[0] for size in sizes]


def average_places(feats, shares, before):
    """The average place under each texture, in every inner picture so far (kinds x channels); the newest look counts a tenth."""
    found = []
    for n, (f, s) in enumerate(zip(feats, shares)):
        pure = s * (s > 0.6)
        here = torch.einsum("chw,khw->kc", f[0].detach().float(), pure) / (pure.sum((1, 2))[:, None] + 1e-6)
        if before is None:
            found.append(torch.where(pure.sum((1, 2))[:, None] > 0.5, here, f[0].detach().float().mean((1, 2))[None]))
        else:
            found.append(torch.where(pure.sum((1, 2))[:, None] > 0.5, 0.9 * before[n] + 0.1 * here, before[n]))
    return found


def patched(feats, clean, common, shares, tell=1.0):
    """How far an inner picture is from showing nothing but the fake patches (patches.py): every place unlike the photo
    without noise, like the average place under its own texture, and (with weight `tell`) to be told from those under the others."""
    left = 0.0
    for f, c, m, s in zip(feats, clean, common, shares):
        f, covered, mid = f[0].float(), s.sum(0), m.mean(0, keepdim=True)
        far = 1.0 + F.cosine_similarity(f, c[0].float(), dim=0)
        like = 1.0 - F.cosine_similarity(f, torch.einsum("kc,khw->chw", m, s), dim=0)
        left = left + ((far + like) * covered).sum() / covered.sum().clamp(min=1.0)
        if tell:
            each = torch.einsum("chw,kc->khw", F.normalize(f - mid[0][:, None, None], dim=0), F.normalize(m - mid, dim=1))
            pure = s * (s > 0.6)
            left = left - tell * (F.log_softmax(each / 0.2, 0) * pure).sum() / pure.sum().clamp(min=1.0)
    return left / len(feats)


class RealSam(Segmenter):
    """A Segment-Anything style model: it needs a click or a box.

    Subclasses set `input_size` and write two functions, both differentiable:
      encode_image(x)            x is (1, 3, input_size, input_size) in 0..1;
                                 returns whatever decode_mask needs
      decode_mask(enc, points, box)
                                 points: list of (x, y) in input_size pixels or
                                 None; box: (left, top, right, bottom) in the
                                 same pixels or None. Returns mask logits
                                 (1, 1, h, w) covering the whole input square.
      feature_maps(enc)          list of (N, C, H, W) encoder features

    With no click and no box, the `finder` (a "what is the main thing here"
    model) answers instead, which is how sticker apps are built.
    """

    prompted = True
    input_size = 1024
    file, needs = None, ()  # its weights file, and the folders of its code in models/code

    @classmethod
    def available(cls):
        """Is everything it needs on this machine?"""
        return cls.file is not None and cls.file.is_file() and all((CODE / folder).is_dir() for folder in cls.needs)

    def __init__(self, finder=None):
        super().__init__()
        self.finder = finder
        self._seen = None  # (canvas tensor, encoding), reused between clicks

    def freeze(self):
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def pay_no_attention(self, on=True):
        """A published trick for noise that carries over to other AIs ("Pay No
        Attention", Wei et al., 2022). An attention layer decides *where* to look
        and then reads *what* is there. With this on, the answer of the model is
        unchanged, but when working out which way to change the photo, where it
        looks is taken as fixed: that part is the most particular to one model.
        Returns how many attention layers obey the switch.
        """
        layers = [m for m in self.modules() if hasattr(m, "quiet")]
        for m in layers:
            m.quiet = bool(on)
        return len(layers)

    def encode_image(self, x):
        raise NotImplementedError

    def decode_mask(self, enc, points, box):
        raise NotImplementedError

    def feature_maps(self, enc):
        raise NotImplementedError

    costly = True  # tells the engine to avoid extra looks at a picture
    # The "picture" aim, counted where it matters. Off: the whole inner picture is
    # compared with the made-up scene and with your photo (and the aim is dropped on
    # moved looks, which would need two more readings). On: only the cells of the
    # inner picture that lie on you count, each compared with the same cell of the
    # photo that has you painted out, and that photo is read again for every moved
    # look (one more reading, no way back through it).
    picture_on_you = False
    # How the model's inner picture is laid out. False: like the canvas (photo in the
    # top-left corner, padding to the right and below). True: the photo alone,
    # stretched to fill it (the model's own code squashes every photo to a square).
    stretched = False

    # Two published ways of working out the change to the photo so that it also
    # works on AIs that were never practised on (see `tricks`). Neither changes
    # any answer the model gives when it is only judging.
    middle_clicks = False  # also practise clicks placed the way an app places them
    ask_mix = "all"  # which ways of pointing are practised: "all" = 2 five-click sets, 2 taps, 2 boxes; "app" = what a sticker app does, "hard" = what still works on AIs that were never practised on (see _questions)
    face_questions = False  # also practise someone going for your FACE (a tap on it, a box round it); needs a parts map
    apart = None  # practice for the painter: the model's inner picture of the same look without noise (feature_maps); see drowned() (weighed by feature_weight)
    common = None  # and the average place in its inner pictures with noise so far, one for every picture
    asked = 1.0  # share of the looks in which the questions are asked as well; in the others only the inner picture counts (needs `apart`)
    centred = 0.0  # so much of the goal for the inner picture is about what tells the photo's places apart (drowned())
    tell = 1.0  # with fake patches: the weight of "the textures are to be told apart" (patched())
    scraps = False  # without fake patches: the best answer to a click is a small scrap round it, instead of anything without you, nothing included
    decoy = decoyall = 0.0  # how much it counts that a tap (decoyall: any question) gets a piece well away from you instead of nothing
    face_goal = "hide"  # what a face-aimed answer must be: "hide" = without the face; "spoil" = without the face OR half not-you (see hide_terms)
    decay = 1.0  # share of the noise's effect at an early layer that the rest of the model is shown
    skip = 1.0  # share of the pull that is passed back through each side branch
    jitter = 0.0  # "ghost networks": how far the side branches are turned up or down at random, look by look (see wobble)
    clean_look = None  # the photo without noise, edited exactly like the look being read (set by the engine)
    _early = None  # None: off. "note": reading the clean look. A tensor: the clean look at the early layer.
    _hooked = False

    def early_layer(self):
        """The layer just after the model's first blocks, or None where the decay trick is not wired in."""
        return None

    def side_branches(self):
        """The last layer of every side branch that is added back onto the model's main line."""
        return []

    def tricks(self, decay=1.0, skip=1.0):
        """Switch two carry-over tricks on (below 1) or off (1).

        decay  (ILPD, Li et al., 2023). The same look is also taken at the photo
               without noise, as far as an early layer. What the noise changed
               there is cut down to `decay` of itself before the rest of the model
               reads on. The model then answers as if the noise had barely begun to
               work, so the change it asks for is the one that matters while every
               model still behaves alike, not one that leans on this model's quirks.
               The authors use 0.1 after the first two blocks of a transformer.
        skip   (SGM, Wu et al., 2020). Models are built as a main line with side
               branches added on. Only `skip` of the pull is passed back through
               each side branch, so the change to the photo follows the main line,
               which different models share more than their branches.

        Returns (is decay in use, how many side branches obey skip).
        """
        layer, branches = self._wire()
        self.decay = float(decay) if layer is not None else 1.0
        self.skip = float(skip) if branches else 1.0
        self._seen = None
        return self.decay < 1.0, len(branches) if self.skip < 1.0 else 0

    def _wire(self):
        """The early layer and the side branches, listened to from the first call on."""
        layer = self.early_layer()
        branches = self.side_branches()
        if not self._hooked:
            if layer is not None:
                layer.register_forward_hook(self._early_hook)
            for branch in branches:
                branch.register_forward_hook(self._branch_hook)
            self._hooked = True
        return layer, branches

    def wobble(self, amount):
        """Ghost networks (Li et al., 2020): while noise is being made, every side
        branch, and every channel of it, is turned up or down by up to `amount` of
        itself, anew for each look. The noise then practises on a crowd of slightly
        different AIs instead of one, so it cannot lean on this one's quirks. A
        model that is only judging is never wobbled. Returns how many branches obey."""
        branches = self._wire()[1]
        self.jitter = float(amount) if branches else 0.0
        return len(branches) if self.jitter else 0

    def _early_hook(self, module, args, out):
        state = self._early
        if state is None:
            return None
        if isinstance(state, str):  # the clean look: keep this layer's reading and stop there
            self._early = out.detach()
            raise _Stop
        return state + self.decay * (out - state)

    def _branch_hook(self, module, args, out):
        if not (torch.is_tensor(out) and out.requires_grad):
            return None
        if self.jitter:
            # (tokens and SAM's maps carry their channels last, convolutions right after the batch)
            channel = 1 if any(isinstance(m, torch.nn.Conv2d) for m in module.modules()) else out.dim() - 1
            shape = [1] * out.dim()
            shape[channel] = out.shape[channel]
            all_of_it, each = torch.rand(1, device=out.device), torch.rand(shape, device=out.device)
            out = out * (1.0 + self.jitter * (2.0 * all_of_it - 1.0)) * (1.0 + self.jitter * (2.0 * each - 1.0))
        elif self.skip >= 1.0:
            return None
        return soften(out, self.skip) if self.skip < 1.0 else out

    def _encoded(self, x):
        """The slow part, done once per picture however many clicks follow."""
        live = torch.is_grad_enabled() and x.requires_grad
        if self._seen is None or self._seen[0] is not x or self._seen[1] != live:
            self._seen = (x, live, self._read(x, live))
        return self._seen[2]

    def _read(self, x, live):
        extent = photo_extent(x)
        twin = self.clean_look if live and self.decay < 1.0 else None
        if twin is None:
            return self._reading(x, extent)
        if twin.shape != x.shape:
            raise ValueError("the clean look must be the same size as the look it goes with")
        self._early = "note"
        try:
            with torch.no_grad():
                self._reading(twin, extent)
        except _Stop:
            pass
        except BaseException:  # anything else: do not leave the next reading cut short
            self._early = None
            raise
        if not torch.is_tensor(self._early):
            self._early = None
            raise RuntimeError(f"{self.name}: the early layer was never reached")
        try:
            return self._reading(x, extent)
        finally:
            self._early = None

    def _reading(self, x, extent):
        """From the canvas to whatever decode_mask needs; `extent` is the photo's
        (height, width) inside the canvas."""
        return self.encode_image(resize(x, self.input_size))

    def features(self, x):
        return self.feature_maps(self._encoded(x))

    @property
    def branches(self):
        # In "hide" mode one reading of the picture is asked every question at once.
        return {"all": 1.0} if self.objective == "hide" else super().branches

    def decode_every(self, enc, points, box):
        """Every candidate cut-out for one question. A lone tap has three (shirt,
        person, ...), and all of them must lose you, or the model just switches."""
        return [self.decode_mask(enc, points, box)]

    def _questions(self, scene, rng):
        """The ways someone can point at you: (clicks, box) in input pixels."""
        s = self.input_size
        if self.ask_mix == "app":
            # What a sticker app does, and little else: its own clicks (the middle of
            # you and of each quarter of you), a finger's lone tap (three anywhere on
            # you, one near your middle), and one sloppy box. Six questions, as in the
            # full mix, but four of them taps: a lone tap has several candidate
            # cut-outs and every one of them must lose you.
            middle = middle_points(scene.real, rng, jitter=0.02)
            taps = [[pick_point(scene.real, rng)] for _ in range(3)]
            taps.append(middle[:1] if middle else [pick_point(scene.real, rng)])
            clicks = middle if len(middle) >= 3 else [pick_point(scene.real, rng) for _ in range(5)]
            asks = [(points, None) for points in (clicks, *taps)] + [(None, bounding_box(scene.real, rng, 0.08))]
            return [
                (None if p is None else [(u * s, v * s) for u, v in p], None if b is None else tuple(v * s for v in b))
                for p, b in asks
            ]
        if self.ask_mix == "hard":
            # On AIs that were never practised on, a lone tap is long beaten while several
            # clicks on you and a box round you still work, so those get five of the six
            # questions: two sets of clicks anywhere on you, an app's own set, two boxes.
            middle = middle_points(scene.real, rng, jitter=0.02)
            clicks = [[pick_point(scene.real, rng) for _ in range(5)] for _ in range(2 if len(middle) >= 3 else 3)]
            clicks += [middle] if len(middle) >= 3 else []
            asks = [(points, None) for points in (*clicks, [pick_point(scene.real, rng)])]
            asks += [(None, bounding_box(scene.real, rng, slack)) for slack in (0.02, 0.08)]
            return [
                (None if p is None else [(u * s, v * s) for u, v in p], None if b is None else tuple(v * s for v in b))
                for p, b in asks
            ]
        if self.ask_mix != "all":
            raise ValueError('ask_mix is "all", "app" or "hard"')
        fives = [[pick_point(scene.real, rng) for _ in range(5)] for _ in range(2)]
        taps = [[pick_point(scene.real, rng)] for _ in range(2)]
        if self.middle_clicks:
            # An app's own clicks, and a careful finger, go for the middle of you and
            # of each quarter of you, not for random spots; practise those as well.
            middle = middle_points(scene.real, rng, jitter=0.02)
            if len(middle) >= 3:
                fives[1], taps[1] = middle, middle[:1]
        asks = [(points, None) for points in (*fives, *taps)]
        asks += [(None, bounding_box(scene.real, rng, slack)) for slack in (0.02, 0.08)]  # a careful box, a sloppy one
        return [
            (None if p is None else [(u * s, v * s) for u, v in p], None if b is None else tuple(v * s for v in b))
            for p, b in asks
        ]

    def _face_questions(self, scene, rng):
        """Someone after your face: a tap on it and a box drawn round it (a little off), in input pixels."""
        s = self.input_size
        (u, v), box = pick_point(scene.face, rng), bounding_box(scene.face, rng, 0.10)
        return [([(u * s, v * s)], None), (None, tuple(b * s for b in box))]

    def loss(self, x, scene, encoded, rng, push=1.0, branch="all"):
        """Three aims with an equal say, for the price of one pass through the model.

          pointed  five clicks on you, single taps and boxes: none may return you.
                   Each way of pointing has the same say however many candidate
                   cut-outs it has, and the way that still finds the most of you
                   gets half of the attention.
          finder   the "main thing" finder that places an app's clicks must pick
                   something that is not you
          picture  the model's inner picture of the photo must become the made-up
                   scene (you painted out). Every click and box reads that inner
                   picture, and it is the part that other AIs share most.

        The slow part of the model reads the photo once; all the questions are then
        asked of that one reading. The returned number carries a ready-made
        gradient: each aim's pull is scaled to the same size before they are added,
        so none drowns the others.
        """
        if self.objective != "hide":
            return super().loss(x, scene, encoded, rng, push, branch)
        enc = self._encoded(x)
        feats = self.feature_maps(enc)
        patch, inner = getattr(scene, "patch", None), None  # the fake patches in this look
        if self.apart is not None:
            if patch is None:
                here = [f.detach().float().mean((2, 3), keepdim=True) for f in feats]
                self.common = here if self.common is None else [0.9 * c + 0.1 * h for c, h in zip(self.common, here)]
                inner = drowned(feats, self.apart, self.common, self.centred)
            else:
                (h, w), sizes = photo_extent(x), [f.shape[-2:] for f in feats]
                shares = shares_of(patch[..., :h, :w] if self.stretched else patch, scene.kind, scene.kinds, sizes)
                self.common = average_places(feats, shares, self.common)
                inner = patched(feats, self.apart, self.common, shares, self.tell)
            if rng.random() >= self.asked:
                return self._only_inner(inner, x)
        each = []
        for points, box in self._questions(scene, rng):
            answers = self.decode_every(enc, points, box)
            if patch is not None or self.scraps:
                scrap = self._scrap(points, box, scene, rng, scene.real)
                each.append(sum(self.scrap_terms(m, *scrap, scene) for m in answers) / len(answers))
                continue
            term = sum(self.hide_terms(m, scene.fake, scene, want_other=False) for m in answers) / len(answers)
            weight = self.decoyall or (self.decoy if box is None and len(points) == 1 else 0.0)
            if weight:
                term = term + weight * sum(self.show_elsewhere(m, scene) for m in answers) / len(answers)
            each.append(term)
        each = torch.stack(each)
        pointed = 0.5 * each.mean() + 0.5 * each.max()
        facing, face_asked = x.new_zeros(()), False
        face = getattr(scene, "face", None)
        if self.face_questions and face is not None and float(face.sum()) > 16:
            face_asked = True  # (a look cropped so that the face is gone has no such questions)
            # Aimed at the face, an AI answers with the face alone. Measured against
            # all of you that would count as nearly hidden, so these answers are
            # measured against the face: none of IT may be in the cut-out. An aim of
            # its own with an equal say, so it cannot crowd out the questions about
            # all of you (and they cannot crowd it out).
            asked = []
            for points, box in self._face_questions(scene, rng):
                answers = self.decode_every(enc, points, box)
                if patch is not None or self.scraps:
                    scrap = self._scrap(points, box, scene, rng, face)
                    asked.append(sum(self.scrap_terms(m, *scrap, scene, who=face) for m in answers) / len(answers))
                    continue
                asked.append(sum(self.hide_terms(m, scene.fake, scene, want_other=False, who=face, spoil=self.face_goal == "spoil") for m in answers) / len(answers))
            asked = torch.stack(asked)
            facing = 0.5 * asked.mean() + 0.5 * asked.max()
        found = x.new_zeros(())
        if self.finder is not None:
            found = self.hide_terms(self.finder.logits(x, None), scene.fake, scene)
        picture = x.new_zeros(())
        if encoded is not None and encoded[0]:
            picture = self.you_terms(feats, encoded[0], scene, photo_extent(x)) if self.picture_on_you else self.feature_terms(feats, encoded, push)
        elif inner is not None:
            picture = inner
        value = (pointed + facing + found + self.feature_weight * picture).detach()
        # "pointed" is every pointed question, the face-aimed ones included (the
        # engine's yardsticks go by it); "face" says how much of it they are.
        self.last = {"pointed": float(pointed + facing), "finder": float(found), "picture": float(picture), "face": float(facing), "face asked": face_asked}
        if not (torch.is_grad_enabled() and x.requires_grad):
            return value

        def unit(loss_part):
            grads = torch.autograd.grad(loss_part, feats, retain_graph=True, allow_unused=True)
            grads = [torch.zeros_like(f) if g is None else g for g, f in zip(grads, feats)]
            size = torch.sqrt(sum((g * g).sum() for g in grads))
            return [g / (size + 1e-20) for g in grads]

        pull = unit(pointed)  # wanted change of the model's inner picture
        if facing.requires_grad and float(facing) > 0:
            # an equal say while the face is still cut out; it fades out over the last
            # tenth of the way (4 is about a tenth of where this aim starts), so an aim
            # that is as good as reached does not go on pulling at full strength
            say = min(1.0, float(facing) / 4.0)
            pull = [p + say * g for p, g in zip(pull, unit(facing))]
        if picture.requires_grad:
            pull = [p + self.feature_weight * g for p, g in zip(pull, unit(picture))]
        # one backward pass through the model turns that into a change of the photo
        (on_photo,) = torch.autograd.grad(sum((p * f).sum() for p, f in zip(pull, feats)), x)
        on_photo = on_photo / (on_photo.abs().mean() + 1e-20)
        if found.requires_grad:
            (direct,) = torch.autograd.grad(found, x)
            on_photo = on_photo + 0.5 * direct / (direct.abs().mean() + 1e-20)
        # The reading of this picture is finished with. Dropping it now frees a
        # couple of gigabytes per model instead of holding them until its next turn.
        self._seen = None
        carrier = (on_photo.detach() * x).sum()
        return carrier - carrier.detach() + value

    def show_elsewhere(self, logits, scene):
        """0 once a few pixels well away from you read clearly "yes": whoever asks then gets a piece that is not you, and
        has no reason to take the whole photo."""
        size = logits.shape[-2:]
        real, valid = _fit(scene.real, size), _fit(scene.valid, size)
        far = self._far_from_you(scene, real, valid, size)
        if int(far.sum()) <= 0.01 * float(valid.sum()):
            return logits.new_zeros(())
        count = min(int(far.sum()), max(1, int(0.03 * float(valid.sum()))))
        return F.relu(2.0 - torch.topk(logits[far], count).values.mean())

    def _scrap(self, points, box, scene, rng, who):
        """The best answer to a question: (what should be in it, what may be in it), each 1 x 1 x h x w. An empty answer
        is no good: the app would take the whole photo. With fake patches it is the one under a click, or one within
        the box; without them a small round scrap where the click is, far too small to show the person (or the face: `who`)."""
        patch = getattr(scene, "patch", None)
        n = scene.real.shape[-1]
        if patch is None:
            u, v = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) if box else (sum(p[i] for p in points) / len(points) for i in (0, 1))
            at = (torch.arange(n) + 0.5) * self.input_size / n
            away, size = ((at[:, None] - v) ** 2 + (at[None] - u) ** 2).sqrt()[None, None], float(who.sum()) ** 0.5 * self.input_size / n
            return (away < min(48.0, 0.15 * size)).float(), (away < min(120.0, 0.33 * size)).float()
        if points:
            u, v = points[int(rng.integers(len(points)))]
            number = int(patch[0, 0, min(n - 1, max(0, int(v * n / self.input_size))), min(n - 1, max(0, int(u * n / self.input_size)))])
        else:
            left, top, right, bottom = (min(n, max(0, int(v * n / self.input_size))) for v in box)
            inside = torch.bincount(patch[0, 0, top : bottom + 1, left : right + 1].long().flatten()).double()
            inside[0] = 0  # (no photo there)
            number = int(rng.choice(len(inside), p=(inside / inside.sum()).numpy())) if float(inside.sum()) else 0
        mine = ((patch == number) & (patch > 0)).float()
        return mine, mine

    def scrap_terms(self, logits, scrap, may, scene, who=None):
        """Score one answer: it should be the piece `scrap`, or a little more (`may`). The rest of you (or of `who`) must be
        out of it, and it must never be most of the photo."""
        size = logits.shape[-2:]
        real, valid, mine, near = (_fit(m, size) for m in (scene.real if who is None else who, scene.valid, scrap, may))
        rest, share = real * (1.0 - near), float(near.sum() / (valid.sum() + 1.0))
        hide = (F.relu(logits + self.sure_no) * rest).sum() / (rest.sum() + 1.0)
        show = (F.relu(2.0 - logits) * mine).sum() / (mine.sum() + 1.0)
        prob = torch.sigmoid(logits) * valid
        whole = F.relu(prob.sum() / (valid.sum() + 1.0) - max(0.3, share + 0.1))
        return 4.0 * hide + 2.0 * show + 4.0 * whole

    def _only_inner(self, left, x):
        """As loss(), for a look without questions: only the goal for the inner picture (drowned or patched)."""
        (way,) = torch.autograd.grad(left, x)
        self._seen = None
        carrier = (way / (way.abs().mean() + 1e-20) * x).sum()
        return carrier - carrier.detach() + 10.0 * left.detach()

    def encode(self, scene):
        """Targets for the "picture" aim; not read at all when that aim is off."""
        if not self.feature_weight:
            return [], []
        if self.picture_on_you:
            with torch.no_grad():
                painted = [f.detach() for f in self.features(scene.decoy)]
            self._seen = None
            return painted, []
        return super().encode(scene)

    def you_terms(self, feats, painted, scene, extent):
        """How unlike the model's inner picture still is, on the cells that lie on
        you (and one cell round you), to its inner picture of the photo with you
        painted out. 0 = the model reads nothing there but wall and street.

        `extent` is the (height, width) of the look inside the canvas. A model
        with several inner pictures (SAM 2) has each compared, with an equal say.
        """
        h, w = extent
        cell = max(1, max(h, w) // feats[0].shape[-1])
        on_you = grow(scene.real, 2 * cell + 1) * scene.valid
        if self.stretched:  # its inner picture covers the photo alone, not the canvas
            on_you = on_you[..., :h, :w]
        total = feats[0].new_zeros(())
        for f, target in zip(feats, painted):
            weight = _fit(on_you, f.shape[-2:])
            unlike = 1.0 - F.cosine_similarity(f, target, dim=1)[:, None]
            total = total + (unlike * weight).sum() / (weight.sum() + 1e-6)
        return total / len(feats)

    def every_logits(self, x, points, box=None):
        """Every candidate cut-out for one question, for judging: a lone tap has
        several, and an app (or a second tap) can reach the others."""
        s = self.input_size
        pts = None if points is None else [(u * s, v * s) for u, v in points]
        rect = None if box is None else tuple(v * s for v in box)
        return self.decode_every(self._encoded(x), pts, rect)

    def logits(self, x, points, box=None):
        if points is None and box is None:
            if self.finder is not None:
                return self.finder.logits(x, None)
            h, w = photo_extent(x)
            points = [(0.5 * w / x.shape[-1], 0.5 * h / x.shape[-2])]
        s = self.input_size
        pts = None if points is None else [(u * s, v * s) for u, v in points]
        rect = None if box is None else tuple(v * s for v in box)
        return self.decode_mask(self._encoded(x), pts, rect)
