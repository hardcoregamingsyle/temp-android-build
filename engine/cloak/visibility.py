"""A rough "how much of this noise can the eye see" score.

PSNR treats every pixel alike, but the eye does not: a change of 4 steps is plain
to see on smooth skin and lost in hair or leaves, and soft blotches show far more
than fine grain of the same size. This follows the classic just-noticeable-
difference recipe (Chou and Li 1995; Yang et al. 2005): each pixel gets a
threshold from how bright its surroundings are and how much edge there is around
it, and the change is counted in units of that threshold.

It is a yardstick for comparing two noises on the SAME photo, nothing more; the
owner's eyes on a phone screen are the real test.
"""
from __future__ import annotations

import cv2
import numpy as np

_AROUND = np.array(
    [[1, 1, 1, 1, 1], [1, 2, 2, 2, 1], [1, 2, 0, 2, 1], [1, 2, 2, 2, 1], [1, 1, 1, 1, 1]], np.float32
) / 32.0


def _grey(picture: np.ndarray) -> np.ndarray:
    p = picture.astype(np.float32)
    return 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]


def threshold_map(photo: np.ndarray) -> np.ndarray:
    """Smallest brightness change (in 0..255 steps) the eye notices at each pixel."""
    grey = _grey(photo)
    around = cv2.filter2D(grey, -1, _AROUND, borderType=cv2.BORDER_REFLECT)
    dark = 17.0 * (1.0 - np.sqrt(np.clip(around, 0, 127) / 127.0)) + 3.0
    bright = 3.0 / 128.0 * (around - 127.0) + 3.0
    light = np.where(around <= 127, dark, bright)  # very dark and very bright areas hide more
    soft = cv2.GaussianBlur(grey, (0, 0), 1.0)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    edge = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 2.0) * 4.0  # how busy the neighbourhood is
    texture = 0.115 * 16.0 * edge**2.4 / (edge**2 + 26.0**2)  # busy areas hide more
    return light + texture - 0.3 * np.minimum(light, texture)


def visibility(photo: np.ndarray, picture: np.ndarray, where: np.ndarray | None = None) -> dict:
    """How visible the change from `photo` to `picture` is, in threshold units.

    1.0 = on average right at the edge of what the eye can notice. `where` (bool,
    photo-sized) limits the score to one region, for instance your skin.
    """
    limit = threshold_map(photo)
    change = _grey(picture) - _grey(photo)
    blotches = cv2.GaussianBlur(change, (0, 0), 3.0)  # the soft part of the noise, which shows most
    pick = np.ones(limit.shape, bool) if where is None else where
    if not pick.any():
        return {"mean": 0.0, "worst": 0.0, "blotches": 0.0, "over": 0.0}
    seen = np.abs(change)[pick] / limit[pick]
    return {
        "mean": float(seen.mean()),
        "worst": float(np.percentile(seen, 95)),
        "blotches": float((np.abs(blotches)[pick] / limit[pick]).mean() * 2.0),  # a blotch is seen at about half the size
        "over": float((seen > 1.0).mean()),  # share of pixels changed by more than the eye's threshold
    }


def allowed_map(photo: np.ndarray) -> np.ndarray:
    """Noise strength (standard deviation, in 0..255 steps) the eye just notices at
    each pixel, after Winkler and Susstrunk, "Visibility of noise in natural
    images" (2004): about 1.62 * s**0.74, where s is how busy the QUIETEST spot
    nearby is, and never under the 1.33 steps they found on plain grey. Taking the
    quietest spot within 6 pixels means a lone sharp edge between two smooth
    areas does not count as a hiding place, while real texture does.

    Measured for random grey noise on a monitor, not for tuned patterns on a
    phone, so it is a yardstick for comparing recipes, not a promise.

    The window sizes are in pixels of a photo about 1024 long. A photo of another
    size is measured on a copy of that size, so the same picture gets the same
    answer whatever its pixel count.
    """
    h, w = photo.shape[:2]
    scale = REFERENCE_SIDE / max(h, w)
    if abs(scale - 1.0) > 0.05:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        copy = cv2.resize(photo, size, interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        return np.maximum(1.33, cv2.resize(_allowed(copy), (w, h), interpolation=cv2.INTER_LINEAR))
    return _allowed(photo)


REFERENCE_SIDE = 1024


def _allowed(photo: np.ndarray) -> np.ndarray:
    grey = _grey(photo)
    mean = cv2.blur(grey, (9, 9), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.clip(cv2.blur(grey * grey, (9, 9), borderType=cv2.BORDER_REFLECT) - mean * mean, 0, None))
    quiet = cv2.erode(std, np.ones((13, 13), np.uint8), borderType=cv2.BORDER_REFLECT)
    quiet = cv2.GaussianBlur(quiet, (0, 0), 4.0)
    return np.maximum(1.33, 1.62 * quiet**0.74)


def masked_visibility(photo: np.ndarray, picture: np.ndarray) -> dict:
    """How far the change stands above what its surroundings hide.

    The change's local strength (root mean square over a few pixels) is divided by
    `allowed_map`. Returns the mean of that ratio, its 99th percentile (the worst
    spots: a halo, blocks on an arm), and the share of the photo where the change
    is above the threshold ("seen") and above twice the threshold ("plain").
    """
    change = _grey(picture) - _grey(photo)
    strength = np.sqrt(cv2.GaussianBlur(change * change, (0, 0), 4.0))
    ratio = strength / allowed_map(photo)
    return {
        "mean": float(ratio.mean()),
        "worst": float(np.percentile(ratio, 99)),
        "seen": float((ratio > 1.0).mean()),
        "plain": float((ratio > 2.0).mean()),
    }


# ---- brightness AND colour, the way the eye blurs each (S-CIELAB) ----
# Zhang and Wandell, "A spatial extension of CIELAB for digital color image
# reproduction" (1997): the picture is split into a brightness plane and two
# colour planes (red-green, blue-yellow), each is blurred by as much as the eye
# blurs it (colour far more than brightness, blue-yellow most), and only then are
# the two pictures compared in CIELAB units. 1 unit is about the smallest
# difference seen between two plain patches side by side.
_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]], np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)
_TO_OPPONENT = np.array([[0.279, 0.72, -0.107], [-0.449, 0.29, 0.077], [0.086, -0.59, 0.501]], np.float32)
# (Values as in the authors' own program, cmatrix.m in wandell/SCIELAB-1996.)
# The published planes are not quite balanced: a pure grey has a red-green part
# of -0.06 times its brightness and a small blue-yellow part, so blurring the
# colour planes more than the brightness plane gives every fine grey pattern a
# slight made-up colour fringe. The eye sees none, so the grey part is taken out
# of the two colour planes first.
_GREY = _TO_OPPONENT @ _WHITE
_TO_OPPONENT[1] -= _GREY[1] / _GREY[0] * _TO_OPPONENT[0]
_TO_OPPONENT[2] -= _GREY[2] / _GREY[0] * _TO_OPPONENT[0]
_FROM_OPPONENT = np.linalg.inv(_TO_OPPONENT).astype(np.float32)
# (weight, spread in degrees of visual angle) for each plane; kernel exp(-r^2 / spread^2)
_EYE_BLUR = (
    ((0.921, 0.0283), (0.105, 0.133), (-0.108, 4.336)),  # brightness
    ((0.531, 0.0392), (0.330, 0.494)),  # red-green
    ((0.488, 0.0536), (0.371, 0.386)),  # blue-yellow
)


def _blur_wide(plane: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that stays quick for very wide kernels (shrinks the plane first)."""
    if sigma <= 12.0:
        return cv2.GaussianBlur(plane, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    shrink = int(min(16, sigma // 6))
    h, w = plane.shape
    small = cv2.resize(plane, (max(1, w // shrink), max(1, h // shrink)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / shrink, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _as_eye_sees(picture: np.ndarray, pixels_per_degree: float) -> np.ndarray:
    """The picture in CIELAB after the eye's blur (H x W x 3: L, a, b)."""
    c = picture.astype(np.float32) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    planes = linear @ _TO_XYZ.T @ _TO_OPPONENT.T
    for i, parts in enumerate(_EYE_BLUR):
        total = sum(w for w, _ in parts)
        blurred = 0.0
        for weight, spread in parts:
            # exp(-r^2 / s^2) is a Gaussian of standard deviation s / sqrt(2)
            blurred = blurred + (weight / total) * _blur_wide(planes[..., i], spread * pixels_per_degree / np.sqrt(2.0))
        planes[..., i] = blurred
    xyz = np.clip(planes @ _FROM_OPPONENT.T, 0.0, None) / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack((116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])), -1)


def colour_difference(photo: np.ndarray, picture: np.ndarray, pixels_per_degree: float = 77.0, hide: np.ndarray | None = None) -> np.ndarray:
    """Per pixel: how different `picture` looks from `photo`, brightness and colour
    together, in CIELAB units (CIE94 weighting) after the eye's blur.

    About 1 = just seen on a plain patch. 77 pixels per degree is a phone held at
    reading distance showing the photo at screen size; halve it for a 2x pinch
    zoom. `hide` (photo-sized, at least 1: how many times more the surroundings
    hide than a plain patch, see `hiding`) divides the brightness part; the colour
    part is divided by its square root only, because texture hides colour less.
    """
    a, b = _as_eye_sees(photo, pixels_per_degree), _as_eye_sees(picture, pixels_per_degree)
    light = b[..., 0] - a[..., 0]
    chroma_a, chroma_b = np.hypot(a[..., 1], a[..., 2]), np.hypot(b[..., 1], b[..., 2])
    chroma = chroma_b - chroma_a
    hue2 = np.clip((b[..., 1] - a[..., 1]) ** 2 + (b[..., 2] - a[..., 2]) ** 2 - chroma**2, 0.0, None)
    colour = (chroma / (1.0 + 0.045 * chroma_a)) ** 2 + hue2 / (1.0 + 0.015 * chroma_a) ** 2
    if hide is None:
        return np.sqrt(light**2 + colour)
    return np.sqrt(light**2 / hide**2 + colour / hide)


def hiding(photo: np.ndarray) -> np.ndarray:
    """How many times more a pixel's surroundings hide than a plain patch (at least 1)."""
    return np.maximum(1.0, allowed_map(photo) / 1.33)


FILLS_SCREEN = 77.0  # pixels per degree when a photo 1024 pixels long fills a phone screen at reading distance


def seen_map(photo: np.ndarray, picture: np.ndarray) -> np.ndarray:
    """The one "how visible is the change here" map used to judge pictures: the
    colour-aware difference after hiding, the worse of two views: the photo
    filling a phone screen, and a 2x zoom into it."""
    hide = hiding(photo)
    fills = FILLS_SCREEN * max(photo.shape[:2]) / 1024.0
    return np.maximum(colour_difference(photo, picture, fills, hide), colour_difference(photo, picture, fills / 2.0, hide))


def colour_visibility(photo: np.ndarray, picture: np.ndarray, where: np.ndarray | None = None, pixels_per_degree: float = 77.0) -> dict:
    """Summary of `colour_difference` over the photo or one region of it."""
    seen = colour_difference(photo, picture, pixels_per_degree)
    seen = seen if where is None else seen[where]
    if seen.size == 0:
        return {"mean": 0.0, "worst": 0.0, "seen": 0.0, "plain": 0.0}
    return {
        "mean": float(seen.mean()),
        "worst": float(np.percentile(seen, 99)),
        "seen": float((seen > 1.0).mean()),
        "plain": float((seen > 2.0).mean()),
    }
