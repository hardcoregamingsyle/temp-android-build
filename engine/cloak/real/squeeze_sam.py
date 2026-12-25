"""SqueezeSAM: the kind of small cut-out model Meta says runs Instagram's Cutouts.

Re-built here from its published description (the paper, arXiv 2312.06736, and
the layer list of the authors' short-lived public code release of December
2023). It is not built like the other models in this folder:

  * a plain convolutional U-shaped network, no big vision transformer;
  * the clicks and the box are *drawn into the picture* as two extra input
    channels ("early fusion"), so the whole network runs once per question;
  * the photo is squashed to 512 x 512 whatever its shape.

A stand-in built like the app's own model is what faint noise has to beat to
matter on a phone. This file only describes the network: it needs a weights
file at models/weights/squeeze_sam/squeeze_sam.pt, which this project does not
download by itself (`SqueezeSam.available()` says whether it is there).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .base import WEIGHTS, RealSam, load_state, use_code

WIDTHS = (64, 128, 128, 128, 128, 164, 256, 256)  # channels after each step down
SIZE = 512
PARAMETERS = 10_159_260  # of the released network; a re-build must hit this exactly
WEIGHTS_FILE = WEIGHTS / "squeeze_sam" / "squeeze_sam.pt"


class DoubleConv(nn.Module):
    """Two 3x3 convolutions; the unusual order (activation, then normalisation) is the original's."""

    def __init__(self, inside, out):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inside, out, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(out),
            nn.Conv2d(out, out, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(out),
        )

    def forward(self, x):
        return self.body(x)


class Up(nn.Module):
    """Double the size (a per-pixel layer and a pixel shuffle), join the same-size
    features from the way down, then two convolutions."""

    def __init__(self, inside, skip, out):
        super().__init__()
        half = inside // 2
        self.widen = nn.Linear(inside, 4 * half)
        self.norm = nn.BatchNorm2d(4 * half)
        self.conv = DoubleConv(half + skip, out)

    def forward(self, x, skip):
        x = self.widen(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = F.pixel_shuffle(self.norm(F.relu(x)), 2)
        return self.conv(torch.cat([skip, x], 1))


class SqueezeNet(nn.Module):
    """(N, 5, 512, 512) -> four cut-outs at 256 x 256 and the model's own rating of each."""

    def __init__(self):
        super().__init__()
        use_code("EfficientSAM")  # the same authors' transformer block, already in models/code
        from efficient_sam.mlp import MLPBlock
        from efficient_sam.two_way_transformer import TwoWayTransformer

        self.stem = nn.Conv2d(5, WIDTHS[0], 2, stride=2)
        self.stem_norm = nn.GroupNorm(1, WIDTHS[0])
        self.down = nn.ModuleList(DoubleConv(i, o) for i, o in zip((WIDTHS[0],) + WIDTHS[:-1], WIDTHS))
        deep = WIDTHS[-1]
        self.transformer = TwoWayTransformer(
            depth=2, embedding_dim=deep, num_heads=8, mlp_dim=deep, activation=nn.ReLU, normalize_before_activation=False
        )
        self.iou_token = nn.Embedding(1, deep)
        self.mask_tokens = nn.Embedding(4, deep)
        ups, inside = [], deep
        for skip in reversed(WIDTHS[:-1]):  # the bottom step has nothing to join
            ups.append(Up(inside, skip, skip))
            inside = skip
        self.up = nn.ModuleList(ups)
        self.hyper = nn.ModuleList(MLPBlock(deep, deep, WIDTHS[0], 2, nn.ReLU) for _ in range(4))
        self.iou_head = MLPBlock(deep, deep, 4, 2, nn.ReLU)

    def forward(self, x):
        x = self.stem_norm(self.stem(x))
        skips = []
        for i, block in enumerate(self.down):
            x = block(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        n = x.shape[0]
        # one rating token, four cut-out tokens, and an empty token where other
        # models put their clicks (here the clicks are already in the picture)
        tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight, x.new_zeros(1, x.shape[1])])
        tokens = tokens[None].expand(n, -1, -1)
        tokens, picture = self.transformer(x, torch.zeros_like(x), tokens)
        x = picture.transpose(1, 2).reshape(x.shape)
        for up, skip in zip(self.up, reversed(skips[:-1])):
            x = up(x, skip)
        weights = torch.stack([head(tokens[:, 1 + i]) for i, head in enumerate(self.hyper)], 1)
        return torch.einsum("nkc,nchw->nkhw", weights, x), self.iou_head(tokens[:, 0])


def adopt(net, state):
    """Put a saved set of numbers into this re-built network.

    The names inside someone else's file need not be the names used here. When
    they differ, the numbers are taken in file order, and every single shape has
    to agree, or nothing is loaded.
    """
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    own = net.state_dict()
    if set(own) == set(state):
        net.load_state_dict(state, strict=True)
        return "by name"
    counter = "num_batches_tracked"
    mine = [(k, v) for k, v in own.items() if not k.endswith(counter)]
    theirs = [(k, v) for k, v in state.items() if torch.is_tensor(v) and not k.endswith(counter)]
    pairs = list(zip(mine, theirs))
    wrong = [(a, tuple(x.shape), b, tuple(y.shape)) for (a, x), (b, y) in pairs if x.shape != y.shape]
    if wrong or len(mine) != len(theirs):
        first = wrong[0] if wrong else ("(count)", len(mine), "(count)", len(theirs))
        raise ValueError(
            f"the weights file does not fit the re-built network: {len(theirs)} tensors against {len(mine)}; "
            f"first difference {first}. Names in the file start with {[k for k, _ in theirs[:6]]}"
        )
    net.load_state_dict({a: y for (a, _), (_, y) in pairs}, strict=False)
    return "by position"


class SqueezeSam(RealSam):
    name = "squeezesam"
    input_size = SIZE
    radius = 5.0  # of the disc a click is drawn as, in pixels of the 512 square
    # The release shrinks the photo with plain bilinear sampling. How the app
    # itself shrinks it is not public, so practice uses both common ways.
    smooth_shrink = False

    @staticmethod
    def available():
        return WEIGHTS_FILE.is_file()

    def __init__(self, finder=None, untrained=False):
        super().__init__(finder)
        self.net = SqueezeNet()
        count = sum(p.numel() for p in self.net.parameters())
        if count != PARAMETERS:
            raise RuntimeError(f"re-built network has {count:,} numbers, the original {PARAMETERS:,}")
        self.loaded = None if untrained else adopt(self.net, load_state(WEIGHTS_FILE))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.freeze()

    # -- the photo -----------------------------------------------------------------
    def _reading(self, x, extent):
        """Only the cheap part happens here: cut the padding off, squash to 512 and
        normalise the colours. The network itself runs once per question."""
        h, w = extent
        picture = F.interpolate(
            x[..., :h, :w], size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=self.smooth_shrink
        )
        return (picture - self.mean) / self.std, (h, w), tuple(x.shape[-2:])

    def encode_image(self, x):
        raise NotImplementedError("SqueezeSam reads the photo in _encoded")

    def feature_maps(self, enc):
        # The "inner picture" every question is asked of is the squashed photo itself.
        return [enc[0]]

    def encode(self, scene):
        return [], []  # no click-free inner picture exists to aim the "picture" part at

    def _questions(self, scene, rng):
        """One fewer than the other models (each costs a whole pass here), and
        weighted to what the app does: its button places five clicks, a person taps."""
        asks = super()._questions(scene, rng)
        if self.ask_mix == "app":  # [clicks, tap, tap, tap, middle tap, box]: keep the middle tap and the only box
            return asks[:3] + asks[4:]
        return asks[:4] + [asks[4 + int(rng.integers(2))]]

    def loss(self, x, scene, encoded, rng, push=1.0, branch="all"):
        self.smooth_shrink = bool(rng.integers(2)) if x.requires_grad else False
        try:
            return super().loss(x, scene, encoded, rng, push, branch)
        finally:
            self.smooth_shrink = False

    # -- the questions -------------------------------------------------------------
    def _prompt(self, picture, points, box, scale):
        """The two extra channels: where the box is (all ones if there is none) and
        a small disc for every click."""
        sx, sy = scale
        steps = torch.arange(SIZE, device=picture.device, dtype=picture.dtype)
        cols, rows = steps.view(1, SIZE), steps.view(SIZE, 1)
        if box is None:
            inside = picture.new_ones(SIZE, SIZE)
        else:
            left, top, right, bottom = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
            inside = ((cols >= left) & (cols <= right) & (rows >= top) & (rows <= bottom)).to(picture.dtype)  # as its authors draw it
        clicks = picture.new_zeros(SIZE, SIZE)
        for px, py in points or []:
            cx, cy = min(SIZE - 1.0, max(0.0, px * sx)), min(SIZE - 1.0, max(0.0, py * sy))
            clicks = torch.maximum(clicks, ((cols - cx) ** 2 + (rows - cy) ** 2 <= self.radius**2).to(picture.dtype))
        return torch.stack([inside, clicks])[None]

    def _candidates(self, enc, points, box):
        picture, (h, w), (height, width) = enc
        # points and boxes arrive in 512ths of the padded canvas; the network sees the photo alone
        masks, rating = self.net(torch.cat([picture, self._prompt(picture, points, box, (width / w, height / h))], 1))
        masks, rating = masks[:, 1:], rating[0, 1:]  # the first cut-out is never used, as in the release
        masks = F.interpolate(masks, size=(h, w), mode="bicubic", align_corners=False)
        return F.pad(masks, (0, width - w, 0, height - h), value=-14.0), rating

    def decode_mask(self, enc, points, box):
        masks, rating = self._candidates(enc, points, box)
        best = int(rating.argmax())  # the one the model itself rates highest
        return masks[:, best : best + 1]

    def decode_every(self, enc, points, box):
        masks, _ = self._candidates(enc, points, box)
        return [masks[:, i : i + 1] for i in range(masks.shape[1])]
