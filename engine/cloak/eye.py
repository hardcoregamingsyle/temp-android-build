"""The eye as a function the noise-maker can lean on.

`visibility.colour_difference` scores a finished picture. This is the same
measure written so that it can also say, for every pixel and colour channel,
which way to move the noise to make it harder to see. The noise-maker adds that
pull to the push from the cut-out models, so noise settles where it fools the
models AND stays under what the eye notices:

* brightness changes count most, most of all the soft, broad ones;
* colour changes count less, blue ones least, fine colour detail hardly at all
  (the eye blurs colour far more than brightness);
* texture hides: every difference is divided by how much the surroundings hide.

The measure is S-CIELAB (Zhang and Wandell 1997) with the CIE94 weighting, taken
at two viewing sizes at once: the photo filling a phone screen, and a 2x zoom.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import transforms as T

_TO_XYZ = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = (0.95047, 1.0, 1.08883)
_TO_OPPONENT = torch.tensor([[0.279, 0.72, -0.107], [-0.449, 0.29, 0.077], [0.086, -0.59, 0.501]])
# (Values as in the authors' own program, cmatrix.m in wandell/SCIELAB-1996.)
# The published planes are not quite balanced: a pure grey has a red-green part
# of -0.06 times its brightness and a small blue-yellow part, so blurring the
# colour planes more than the brightness plane gives every fine grey pattern a
# slight made-up colour fringe. The eye sees none, so the grey part is taken out
# of the two colour planes first.
_GREY = _TO_OPPONENT @ torch.tensor(_WHITE)
_TO_OPPONENT[1] -= _GREY[1] / _GREY[0] * _TO_OPPONENT[0]
_TO_OPPONENT[2] -= _GREY[2] / _GREY[0] * _TO_OPPONENT[0]
# (weight, spread in degrees) per plane: brightness, red-green, blue-yellow; kernel exp(-r^2 / spread^2)
_EYE_BLUR = (
    ((0.921, 0.0283), (0.105, 0.133), (-0.108, 4.336)),
    ((0.531, 0.0392), (0.330, 0.494)),
    ((0.488, 0.0536), (0.371, 0.386)),
)
# How hard the eye pulls against the models' push. A model's push is scaled to 1
# per colour value on average over the photo. With this gain a broad brightness
# change of one 0..255 step on a plain patch (about 0.39 units of difference) is
# pulled back by 0.5 summed over the three colour values before the steeper part
# of the cost is counted (0.8 with it, at the usual wall of 0.5): the balance at
# which plain walls came out spotless in the first trials.
GAIN = 10.0 / 3.0


def _blur(x, sigma):
    """Gaussian blur of any width (very wide ones are done on a shrunken copy)."""
    h, w = x.shape[-2:]
    shrink = 2 ** int(math.log2(sigma / 2.0)) if sigma >= 4.0 else 1
    shrink = max(1, min(shrink, w // 8, h // 8))
    if shrink == 1:
        radius = min(max(1, math.ceil(3 * sigma)), h - 1, w - 1)
        return T.gaussian_blur(x, sigma, radius=radius)
    # the edge is repeated out to the next multiple of `shrink`, so no row or
    # column is dropped and nothing shifts
    more_h, more_w = (-h) % shrink, (-w) % shrink
    small = F.avg_pool2d(F.pad(x, (0, more_w, 0, more_h), mode="replicate"), shrink)
    radius = min(math.ceil(3 * sigma / shrink), small.shape[-1] - 1, small.shape[-2] - 1)
    small = T.gaussian_blur(small, sigma / shrink, radius=radius)
    return F.interpolate(small, size=(h + more_h, w + more_w), mode="bilinear", align_corners=False)[..., :h, :w]


class Eye:
    """What a viewer would see of a change to `clean` (1 x 3 x H x W, 0..1: the
    photo alone, without any padding round it).

    `hide` (1 x 1 x H x W, at least 1) says how many times more a pixel's
    surroundings hide than a plain patch does. `views` are viewing sizes in
    pixels per degree.
    """

    def __init__(self, clean, valid, hide, views=(77.0, 38.5)):
        self.valid, self.hide, self.views = valid, hide.clamp(min=1.0), tuple(views)
        self.to_opponent = (_TO_OPPONENT @ _TO_XYZ).to(clean)
        self.from_opponent = torch.linalg.inv(_TO_OPPONENT).to(clean)
        self.white = torch.tensor(_WHITE).to(clean).view(1, 3, 1, 1)
        with torch.no_grad():
            self.clean_planes = self._planes(clean)
            self.blurred = [self._as_eye_blurs(self.clean_planes, v) for v in self.views]
            self.lab = [self._lab(b) for b in self.blurred]

    def _planes(self, x):
        linear = torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)
        return torch.einsum("oc,bchw->bohw", self.to_opponent, linear)

    def _as_eye_blurs(self, planes, pixels_per_degree):
        out = []
        for i, parts in enumerate(_EYE_BLUR):
            total = sum(w for w, _ in parts)
            plane = planes[:, i : i + 1]
            # exp(-r^2 / s^2) is a Gaussian of standard deviation s / sqrt(2)
            out.append(sum((w / total) * _blur(plane, s * pixels_per_degree / math.sqrt(2.0)) for w, s in parts))
        return torch.cat(out, 1)

    def _lab(self, planes):
        xyz = torch.einsum("oc,bchw->bohw", self.from_opponent, planes).clamp(min=0.0) / self.white
        f = torch.where(xyz > 0.008856, xyz.clamp(min=0.008856) ** (1.0 / 3.0), 7.787 * xyz + 16.0 / 116.0)
        return torch.cat((116.0 * f[:, 1:2] - 16.0, 500.0 * (f[:, 0:1] - f[:, 1:2]), 200.0 * (f[:, 1:2] - f[:, 2:3])), 1)

    def seen(self, adv):
        """For each view: how visible the change is at every pixel, squared, after
        hiding (1 x 1 x H x W). 1 = just noticeable."""
        change = self._planes(adv) - self.clean_planes
        maps = []
        for view, blurred, lab in zip(self.views, self.blurred, self.lab):
            now = self._lab(blurred + self._as_eye_blurs(change, view))
            light = now[:, 0:1] - lab[:, 0:1]
            da, db = now[:, 1:2] - lab[:, 1:2], now[:, 2:3] - lab[:, 2:3]
            chroma_before = torch.sqrt(lab[:, 1:2] ** 2 + lab[:, 2:3] ** 2 + 1e-6)
            chroma = torch.sqrt(now[:, 1:2] ** 2 + now[:, 2:3] ** 2 + 1e-6) - chroma_before
            hue2 = (da * da + db * db - chroma * chroma).clamp(min=0.0)
            colour = (chroma / (1.0 + 0.045 * chroma_before)) ** 2 + hue2 / (1.0 + 0.015 * chroma_before) ** 2
            # Texture is made of brightness detail, and hides a colour change less
            # well than a brightness change: colour speckle in dark hair stands out.
            # So colour gets the square root of the hiding that brightness gets.
            maps.append(light**2 / self.hide**2 + colour / self.hide)
        return maps

    def pull(self, adv, wall):
        """The change to `adv` (same shape) that makes it harder to see, per 0..255
        step, sized to stand against the models' push (see GAIN).

        Two parts. Everything visible is pulled back in proportion to how visible
        it is, so noise stays only where a model keeps asking for it and fades
        out elsewhere (no flat-out patterns with hard borders, which the eye
        picks up as lines). And past `wall` units the pull grows much faster
        (twice at the wall, five times at twice the wall), so that places the
        models push hardest on, like a bare arm, cannot end up plain to see.
        """
        leaf = adv.detach().requires_grad_(True)
        with torch.enable_grad():
            cost = 0.0
            for square in self.seen(leaf):
                # (past five times the wall the extra growth stops: one wild pixel
                # must not swamp the optimiser's memory of ordinary steps)
                steep = square.clamp(max=25.0 * wall**2)
                cost = cost + ((0.5 * square + 0.25 * steep**2 / wall**2 + 12.5 * (square - steep)) * self.valid).sum()
            (grad,) = torch.autograd.grad(cost, leaf)
        return grad / 255.0 * GAIN / len(self.views)
