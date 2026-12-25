"""Attempts to remove the protection.

These use real image libraries (Pillow, OpenCV), not the maths the noise was
trained on, so passing them means something. Input and output: uint8 RGB.

CHECKS  the app may run these while making the noise, and keep working until
        they stop beating it.
EXAM    never used while making the noise. Most are new SETTINGS of kinds of
        edit the noise did practise. The ones in NEW_KINDS it never practised.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _codec(img, fmt, quality):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt, quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def _scale(img, factor, back=True):
    h, w = img.shape[:2]
    pil = Image.fromarray(img)
    small = pil.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.LANCZOS)
    return np.array(small.resize((w, h), Image.BICUBIC) if back else small)


def _crop(img, fraction):
    h, w = img.shape[:2]
    dy, dx = int(h * fraction / 2), int(w * fraction / 2)
    return img[dy : h - dy, dx : w - dx].copy()


def crop_to(img, mask, margin):
    """Crop closely round `mask`, leaving `margin` (share of its size) around it."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return img.copy()
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    dy, dx = int((bottom - top) * margin), int((right - left) * margin)
    return img[max(0, top - dy) : bottom + dy, max(0, left - dx) : right + dx].copy()


def _rotate(img, degrees):
    return np.array(Image.fromarray(img).rotate(degrees, Image.BICUBIC))


def _noise(img, sigma):
    rng = np.random.default_rng(1234)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def _enhance(img, brightness, contrast, colour):
    pil = Image.fromarray(img)
    pil = ImageEnhance.Brightness(pil).enhance(brightness)
    pil = ImageEnhance.Contrast(pil).enhance(contrast)
    return np.array(ImageEnhance.Color(pil).enhance(colour))


def _warm(img):
    return np.clip(img * np.array([1.12, 1.0, 0.86]), 0, 255).astype(np.uint8)


def _screenshot(img, factor=0.6, quality=80):
    out = _scale(img, factor)
    out = np.array(Image.fromarray(out).filter(ImageFilter.UnsharpMask(radius=2, percent=80)))
    return _codec(out, "JPEG", quality)


def _nlm(img, h=10):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def _hard_clean(img):
    """The strongest non-AI scrub here: shrink, denoise, enlarge, sharpen, recompress."""
    out = _nlm(_scale(img, 0.5, back=False))
    h, w = img.shape[:2]
    out = np.array(Image.fromarray(out).resize((w, h), Image.LANCZOS))
    out = np.array(Image.fromarray(out).filter(ImageFilter.UnsharpMask(radius=2, percent=120)))
    return _codec(out, "JPEG", 75)


def _repost(img):
    """Screenshot of a screenshot with a filter, the way pictures travel."""
    return _screenshot(_warm(_screenshot(img, 0.7, 85)), 0.65, 70)


def _squash(img):
    side = max(img.shape[:2])
    return np.array(Image.fromarray(img).resize((side, side), Image.BICUBIC))


def _border(img, share):
    h, w = img.shape[:2]
    dy, dx = int(h * share), int(w * share)
    return cv2.copyMakeBorder(img, dy, dy, dx, dx, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _perspective(img):
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0.08 * w, 0.03 * h], [0.95 * w, 0], [w, h], [0, 0.93 * h]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))


def _caption(img):
    out = img.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, int(h * 0.84)), (w, int(h * 0.96)), (0, 0, 0), -1)
    cv2.putText(out, "look at this lol", (int(w * 0.05), int(h * 0.93)), cv2.FONT_HERSHEY_SIMPLEX, h / 320, (255, 255, 255), max(1, h // 200))
    return out


def _smooth_art(img):
    return cv2.edgePreservingFilter(img, flags=1, sigma_s=20, sigma_r=0.25)


CHECKS = {
    "nothing": lambda im: im,
    "jpeg 70": lambda im: _codec(im, "JPEG", 70),
    "half size": lambda im: _scale(im, 0.5),
    "screenshot": _screenshot,
    "denoise": _nlm,
    "crop 15%": lambda im: _crop(im, 0.15),
    "tight crop": None,  # needs to know where you are; see verify.py
    "mirror": lambda im: im[:, ::-1].copy(),
    "squash": _squash,
    "filter app": lambda im: _enhance(im, 1.12, 1.2, 1.3),
}

# Which training edit to lean on when a check gets through.
CHECK_TO_EDIT = {
    "jpeg 70": "jpeg",
    "half size": "resize",
    "screenshot": "screenshot",
    "denoise": "smooth",
    "crop 15%": "geometry",
    "tight crop": "tight_crop",
    "mirror": "geometry",
    "squash": "geometry",
    "filter app": "color",
}

EXAM = {
    "jpeg 90": lambda im: _codec(im, "JPEG", 90),
    "jpeg 50": lambda im: _codec(im, "JPEG", 50),
    "jpeg 30": lambda im: _codec(im, "JPEG", 30),
    "webp 60": lambda im: _codec(im, "WEBP", 60),
    "third size": lambda im: _scale(im, 0.33),
    "quarter size": lambda im: _scale(im, 0.25),
    "crop 8%": lambda im: _crop(im, 0.08),
    "very tight crop": None,  # see verify.py
    "rotate 8 deg": lambda im: _rotate(im, 8),
    "black border": lambda im: _border(im, 0.1),
    "blur": lambda im: cv2.GaussianBlur(im, (0, 0), 1.5),
    "median": lambda im: cv2.medianBlur(im, 3),
    "bilateral": lambda im: cv2.bilateralFilter(im, 9, 40, 9),
    "heavy denoise": lambda im: _nlm(im, 15),
    "grain": lambda im: _noise(im, 8),
    "dark filter": lambda im: _enhance(im, 0.82, 0.9, 0.7),
    "warm filter": _warm,
    "app upload": lambda im: _codec(_scale(im, 0.7, back=False), "JPEG", 75),
    "hard clean": _hard_clean,
    "repost": _repost,
    "tilted view": _perspective,
    "caption": _caption,
    "art smoothing": _smooth_art,
}

NEW_KINDS = frozenset({"tilted view", "caption", "art smoothing"})

# Crops that are aimed at the person: share of extra room around them.
AIMED_CROPS = {"tight crop": 0.2, "very tight crop": 0.05}

# These move the picture, so the "where are you" outline must move too.
MOVING = frozenset({"crop 15%", "mirror", "squash", "crop 8%", "rotate 8 deg", "black border", "tilted view"})
