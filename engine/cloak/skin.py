"""Where your bare skin and other plain surfaces are: the parts of you that must
stay clean.

The cut-out AIs are fooled by faint fake edges drawn on the person. In curly hair
or on patterned cloth nobody sees them. On a cheek, a bare arm or a plain T-shirt
they are exactly what the eye picks up first, and a face is the first place
anyone looks. So those parts get a shield: next to no noise there, whatever the
AIs ask for.

No face detector is needed (and none is downloaded). Two plain tests are used:
  * skin of every shade sits in one small corner of colour space once brightness
    is set aside (the old and well-tried rule of Chai and Ngan, 1999), and skin
    is smooth, which tells it from brown or blond hair of the same colour;
  * anything very smooth is shielded whatever its colour.
Skin in shadow drops out of that corner; it is taken along where it touches sure
skin and has that skin's colour for its brightness. A black-and-white photo has
no colour to go by: there every smooth part of the person counts as skin.
The eyes, the mouth and the eyebrows are neither, but they are ringed by skin, so
the holes they leave are closed: a face is shielded whole.
"""
from __future__ import annotations

import cv2
import numpy as np

# The skin corner of the two colour planes of YCbCr (0..255), after Chai and Ngan.
CB_RANGE = (77.0, 127.0)
CR_RANGE = (133.0, 173.0)
# Skin in shadow, believed only where it touches skin that passed the test above.
# It is still on the red side of neutral (128) and not on the blue side...
SHADE_CR = 129.5
SHADE_CB = 128.5
# ...and it is the SAME skin under less light: set against its brightness, its
# colour is that of the sure skin nearby. Soft-focus brown hair, a mustard top or
# a leather jacket are warm too, but not in that proportion.
SHADE_REACH = 0.08  # how far round sure skin "nearby" is (the blur's sigma), as a share of your size
SHADE_RED = 0.6  # at least this share of the nearby skin's redness-for-its-brightness
SHADE_BLUE = (2.0, 0.3)  # its yellowness-for-its-brightness, between these multiples of the nearby skin's
SHADE_DARKEST = 0.3  # and at least this share of the nearby skin's brightness (darker than that is hair, or black)
# A strong edge (a hairline, a hem, your outline) makes the last pixels of skin
# beside it "not smooth". Skin-coloured pixels within this reach of skin are skin.
RIM = 9
# A photo whose colour planes stay this close to neutral is black-and-white.
GREY = 4.0
# Seams: the skin area must be at least this share of you, and what lies on the
# other side at least this thick (pixels of the reference size).
SEAM_SKIN = 0.01
SEAM_OTHER = 6
# ...and the photo must show an edge there: none below this slope (0..255 steps per
# pixel after a 2-pixel blur; a step of 10 gives 2), full from twice that.
SEAM_EDGE = 2.0
# How much fine detail (pattern of 2 to 8 pixels, in 0..255 steps) a patch may
# hold and still count as smooth: skin may have freckles, pores and stubble.
SKIN_SMOOTH = 6.0
PLAIN_SMOOTH = 2.5
# The tests for skin are made on a copy of the photo in which you are this large
# (the square root of your area, in pixels). A face that is small in the picture
# is all eyes and mouth at its own size and only shows its smooth cheeks when
# looked at closer, the way a viewer zooms in.
NORMAL_SIZE = 700.0
# Everything else is judged on a copy this many pixels long: what a phone shows
# when the photo fills its screen (the same size the visibility maps use).
REFERENCE_SIDE = 1024


def detail(photo: np.ndarray) -> np.ndarray:
    """Strength of the fine pattern round each pixel (0..255 steps). A smooth
    slope of light and shade counts as nothing; hair, grass and weave count."""
    grey = photo.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    band = cv2.GaussianBlur(grey, (0, 0), 1.0) - cv2.GaussianBlur(grey, (0, 0), 4.0)
    fine = np.sqrt(cv2.blur(band * band, (9, 9), borderType=cv2.BORDER_REFLECT))
    # at the very border the blurs see a mirrored picture, which turns a smooth
    # slope into a fold: the frame takes the value of its inner neighbour instead
    m = 8
    if min(fine.shape) > 4 * m:
        fine = cv2.copyMakeBorder(fine[m:-m, m:-m], m, m, m, m, cv2.BORDER_REPLICATE)
    return fine


def _ringed(skin: np.ndarray, reach: int, rays: int = 16) -> np.ndarray:
    """For every pixel, in how many of `rays` directions skin is met within `reach`
    pixels. An eye or a mouth meets skin nearly all round; hair beside a face
    meets it on one side only."""
    hits = np.zeros(skin.shape, np.uint8)
    for k in range(rays):
        angle = 2.0 * np.pi * k / rays
        line = np.zeros((2 * reach + 1, 2 * reach + 1), np.uint8)
        cv2.line(line, (reach, reach), (int(round(reach + reach * np.cos(angle))), int(round(reach + reach * np.sin(angle)))), 1, 1)
        hits += cv2.dilate(skin, line, anchor=(reach, reach), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return hits


def _skin(photo: np.ndarray, person: np.ndarray, fill: float) -> np.ndarray:
    """Bare skin and what it rings, for a photo in which the person has the normal size."""
    # colour of the neighbourhood, not of single noisy pixels
    soft = cv2.GaussianBlur(photo.astype(np.float32), (0, 0), 1.5)
    r, g, b = soft[..., 0], soft[..., 1], soft[..., 2]
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    size = float(np.sqrt(person.sum()))
    speck = max(3, int(round(0.012 * size)) | 1)

    def disc(k):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    smooth = detail(photo) < SKIN_SMOOTH
    grey = float(np.percentile(np.hypot(cr - 128.0, cb - 128.0)[person], 95)) < GREY
    if grey:
        # a black-and-white photo: colour says nothing, so every smooth part of you counts
        coloured = person.copy()
    else:
        coloured = (cb >= CB_RANGE[0]) & (cb <= CB_RANGE[1]) & (cr >= CR_RANGE[0]) & (cr <= CR_RANGE[1]) & person
    # skin-coloured AND smooth (a cheek, an arm); brown or blond hair has the
    # colour but not the smoothness, and specks of it inside hair are dropped
    skin = cv2.morphologyEx((coloured & smooth).astype(np.uint8), cv2.MORPH_OPEN, disc(speck))
    sure = skin > 0
    shaded = np.zeros_like(person)
    if sure.any() and not grey:
        # Skin in shadow (the far cheek, under the chin, the inside of an arm) loses most
        # of its colour and drops out of that corner, though it is the same skin. So the
        # sure skin spreads into what touches it, is still smooth, and has the colour of
        # the sure skin nearby once both are set against their brightness (less light
        # scales red, green and blue alike). A weaker test, only believed next to skin
        # that passed the strict one.
        luma = np.maximum(0.299 * r + 0.587 * g + 0.114 * b, 1.0)
        red, blue = (cr - 128.0) / luma, (cb - 128.0) / luma
        sigma = max(2.0, SHADE_REACH * size)
        weight = cv2.GaussianBlur(sure.astype(np.float32), (0, 0), sigma)
        share = np.maximum(weight, 1e-6)

        def nearby(v):
            return cv2.GaussianBlur(np.where(sure, v, 0.0).astype(np.float32), (0, 0), sigma) / share

        red0, blue0, luma0 = nearby(red), nearby(blue), nearby(luma)
        shaded = (
            (weight > 0.02)
            & (red >= SHADE_RED * red0)
            & (blue >= SHADE_BLUE[0] * blue0 - 0.03)
            & (blue <= SHADE_BLUE[1] * blue0 + 0.03)
            & (luma >= SHADE_DARKEST * luma0)
            & (luma <= 1.1 * luma0)
            & (cr >= SHADE_CR)
            & (cr <= CR_RANGE[1])
            & (cb >= CB_RANGE[0])
            & (cb <= SHADE_CB)
            & person
        )
        count, labels = cv2.connectedComponents(((shaded & smooth) | sure).astype(np.uint8), connectivity=8)
        if count > 1:
            keep = np.zeros(count, bool)
            keep[np.unique(labels[sure])] = True
            keep[0] = False
            skin = cv2.morphologyEx(keep[labels].astype(np.uint8), cv2.MORPH_OPEN, disc(speck))
    # Beside a strong edge (a hairline, a hem, your outline) the smoothness test cannot
    # see the last pixels of skin, so they were left out and the noise drew a rim there.
    # Within that reach of skin, the colour alone decides: the skin now ends on the edge.
    grown = cv2.dilate(skin, disc(2 * RIM + 1)) > 0
    skin = ((skin > 0) | (grown & (coloured | shaded))).astype(np.uint8)
    # eyes, mouth, eyebrows, nostrils, teeth: not skin, but skin lies nearly all round them
    # (10 of 16 directions: an eye next to dark hair has no skin on that side)
    ringed = _ringed(skin, max(4, int(round(fill * size)))) >= 10
    whole = ((skin > 0) | ringed).astype(np.uint8)
    # narrow gaps between two skin areas (the line of an eyelid, a crease, a strand of
    # hair across a cheek, a thin chain) are closed: nothing that thin hides noise
    gap = max(3, int(round(0.02 * size)) | 1)
    whole = cv2.morphologyEx(whole, cv2.MORPH_CLOSE, disc(gap))
    return (whole > 0) & person


def _at_reference(photo: np.ndarray, person: np.ndarray, fill: float):
    """(the photo at the reference size, where you are in it, your skin with what it
    rings), or None when there is nobody. Every test is made on standard-size copies."""
    if not person.any():
        return None
    photo = np.ascontiguousarray(photo)
    h, w = photo.shape[:2]
    # the copy a phone shows when the photo fills its screen
    scale = REFERENCE_SIDE / max(h, w)
    rw, rh = (max(1, round(w * scale)), max(1, round(h * scale))) if abs(scale - 1.0) > 0.05 else (w, h)
    ref = photo if (rw, rh) == (w, h) else cv2.resize(photo, (rw, rh), interpolation=cv2.INTER_AREA if rw < w else cv2.INTER_CUBIC)
    there = person if person.shape == (rh, rw) else cv2.resize(person.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    if not there.any():
        return None
    # skin is judged closer up when you are small in the picture (made straight from the photo given)
    zoom = float(np.clip(NORMAL_SIZE / np.sqrt(there.sum()), 0.5, 3.0))
    if abs(zoom - 1.0) > 0.1:
        size = (max(1, round(rw * zoom)), max(1, round(rh * zoom)))
        copy = photo if size == (w, h) else cv2.resize(photo, size, interpolation=cv2.INTER_AREA if size[0] < w else cv2.INTER_CUBIC)
        mask = cv2.resize(there.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        skin = cv2.resize(_skin(copy, mask, fill).astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA if zoom > 1.0 else cv2.INTER_LINEAR) >= 0.5
    else:
        skin = _skin(ref, there, fill)
    return ref, there, skin


def skin_seams(photo: np.ndarray, person: np.ndarray, fill: float = 0.12, width: float = 4.0, feather: float = 1.5) -> np.ndarray:
    """0..1 for every pixel of `person`: 1 in a thin band along the borders between
    your bare skin and what touches it inside you (a hairline, a neckline, a
    sleeve's hem, a waistband), 0 elsewhere.

    These seams are what a cut-out model reads "one whole person" or "just a
    blouse" from, and a change that sits right on an edge the eye already sees is
    forgiven where the same change on a cheek is not. Eyes, mouth and eyebrows are
    not seams (skin rings them, so they count as skin), and neither is your outer
    outline: the band stays 2 x `width` pixels (of the reference size) inside you.
    The band is `width` pixels wide on each side of the border. Only skin areas of
    some size count, the other side must be a part of you of some thickness, and
    the photo must show an edge there.
    """
    person = np.asarray(person, bool)
    found = _at_reference(photo, person, fill)
    if found is None:
        return np.zeros(person.shape, np.float32)
    ref, there, skin = found
    rh, rw = there.shape
    w = max(1, int(round(width)))

    def disc(k):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # only skin areas of some size have a seam: a stray skin-coloured speck in a blouse
    # has none, and neither have lips inside a beard
    size = float(np.sqrt(there.sum()))
    big = max(3, int(round(0.03 * size)) | 1)
    solid = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, disc(big))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if count > 1:
        keep = np.zeros(count, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= SEAM_SKIN * there.sum()
        solid = keep[labels].astype(np.uint8)
    # what lies on the other side must be a part of you of some thickness (hair, cloth):
    # a thin strip left over along your outer outline is not a seam
    other = cv2.morphologyEx((there & ~skin).astype(np.uint8), cv2.MORPH_OPEN, disc(2 * SEAM_OTHER + 1))
    band = cv2.dilate(solid, disc(2 * w + 1)) & cv2.dilate(other, disc(2 * w + 1))  # within w pixels of both
    inside = cv2.erode(there.astype(np.uint8), disc(4 * w + 1), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # ...and there must be an edge to see: where skin-coloured cloth merely stops passing the
    # skin test there is a border on the map and nothing in the photo
    calm = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), 2.0)
    slope = np.hypot(cv2.Sobel(calm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(calm, cv2.CV_32F, 0, 1, ksize=3)).max(axis=2) / 8.0  # steps per pixel
    seen = np.clip((cv2.dilate(slope, disc(2 * w + 1)) - SEAM_EDGE) / SEAM_EDGE, 0.0, 1.0)
    seam = (band & inside).astype(np.float32) * seen
    if feather > 0:
        seam = cv2.GaussianBlur(seam, (0, 0), feather)
    if seam.shape != person.shape:
        seam = cv2.resize(seam, (person.shape[1], person.shape[0]), interpolation=cv2.INTER_AREA if person.shape[1] < rw else cv2.INTER_LINEAR)
    return np.clip(seam, 0.0, 1.0)


def skin_shield(photo: np.ndarray, person: np.ndarray, fill: float = 0.12, feather: float = 2.0) -> np.ndarray:
    """0..1 for every pixel of `person`: 1 on your skin, on what skin rings (eyes,
    mouth, eyebrows) and on your other very plain surfaces, 0 elsewhere.

    `photo` is the picture (H x W x 3, 0..255), at any size, best the full one.
    `person` (h x w bool) is where you are; it may be smaller or larger than the
    photo, and the map comes back at ITS size. `fill` is how far skin is looked for
    round a pixel, as a share of your own size (the square root of your area).

    Every test is made on a copy of a standard size, so the map does not depend on
    how many pixels the photo happens to have. Only you are shielded, but the map
    fades out over a few pixels (`feather`), also just beyond your outline: a
    cut-out mask is never exact to the pixel, and the noise must not stop at a line.
    """
    person = np.asarray(person, bool)
    found = _at_reference(photo, person, fill)
    if found is None:
        return np.zeros(person.shape, np.float32)
    ref, there, skin = found
    rh, rw = there.shape
    # a very plain surface shows a fake edge as well as skin does, whatever its colour
    plain = detail(ref) < PLAIN_SMOOTH
    shield = ((skin | plain) & there).astype(np.float32)
    if feather > 0:
        shield = np.maximum(shield, cv2.GaussianBlur(shield, (0, 0), feather))
    if shield.shape != person.shape:
        shield = cv2.resize(shield, (person.shape[1], person.shape[0]), interpolation=cv2.INTER_AREA if person.shape[1] < rw else cv2.INTER_LINEAR)
    return np.clip(shield, 0.0, 1.0)
