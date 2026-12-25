"""Where face, bare skin, clothes and hair are in a photo.

The protection keeps its noise off face and skin (the eye forgives nothing
there) and puts it on clothes, hair and background. That needs a parts map:

    0 not you   1 face   2 bare skin   3 clothes   4 hair   5 other (bags, hats, ...)

`parts_map` makes one with a small body-parts model (the kind phones use to blur
the background in a video call): MODEL below, run with the LiteRT runtime. Neither
is part of the project until the owner has allowed the download, so `available()`
says whether both are there. The bench (tests/parts.py) makes the same kind of
map from hand-placed seed points instead.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

LABELS = {"face": 1, "skin": 2, "clothes": 3, "hair": 4, "other": 5}
MODEL = Path(__file__).resolve().parents[2] / "models" / "weights" / "selfie_multiclass_256x256.tflite"
# what the model's six outputs mean, in its order: background, hair, body skin, face skin, clothes, others
MODEL_TO_LABEL = (0, LABELS["hair"], LABELS["skin"], LABELS["face"], LABELS["clothes"], LABELS["other"])


def tidy(zone, person):
    """A cut-out is never exact: specks of one part inside another go to what
    surrounds them. A sliver of "shirt" on the chin would put noise on skin, so
    free parts are dropped up to 0.5% of the person; a small patch of skin (an
    ear, a finger) must stay skin, so skin only loses pinholes (under 0.05%)."""
    zone = zone.copy()
    for label in sorted(set(LABELS.values())):
        smallest = person * (0.0005 if label in (LABELS["face"], LABELS["skin"]) else 0.005)
        count, labels, stats, _ = cv2.connectedComponentsWithStats((zone == label).astype(np.uint8), connectivity=8)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= smallest:
                continue
            speck = labels == i
            ring = cv2.dilate(speck.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~speck
            around = zone[ring]
            around = around[(around > 0) & (around != label)]
            if around.size:
                zone[speck] = np.bincount(around).argmax()
    return zone


def grow_skin(zone, reach=3):
    """The last few pixels of clothes, hair and background where they meet the face
    or bare skin count as that part: the noise then stops a little short of the
    skin, never a little inside it.

    Round the face the margin is FACE, not bare skin: a level that leaves only the
    face untouched must keep the face's margin too. The margin also reaches outward
    past the outline of the person, which is never exact (a few pixels of an arm
    or a cheek lie outside it more often than not)."""
    zone = zone.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    shielded = (zone == LABELS["skin"]) | (zone == LABELS["face"])
    for name in ("skin", "face"):  # the face last: it wins where both are near
        near = cv2.dilate((zone == LABELS[name]).astype(np.uint8), kernel).astype(bool)
        zone[near & ~shielded] = LABELS[name]
    return zone


def available() -> bool:
    if not MODEL.exists():
        return False
    try:
        import ai_edge_litert.interpreter  # noqa: F401
    except Exception:
        return False
    return True


def _scores(rgb):
    """The model's six scores per pixel for a picture (any size), as height x width x 6."""
    from ai_edge_litert.interpreter import Interpreter

    net = Interpreter(model_path=str(MODEL), num_threads=2)
    net.allocate_tensors()
    inp, out = net.get_input_details()[0], net.get_output_details()[0]
    side_h, side_w = int(inp["shape"][1]), int(inp["shape"][2])
    small = cv2.resize(rgb, (side_w, side_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    net.set_tensor(inp["index"], small[None])
    net.invoke()
    scores = net.get_tensor(out["index"])[0]
    if scores.ndim != 3 or scores.shape[-1] != len(MODEL_TO_LABEL):
        raise RuntimeError(f"the body-parts model answered in an unexpected shape {scores.shape}")
    return cv2.resize(scores, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def parts_map(rgb, you):
    """The parts map of a photo, given where the person is (`you`, True on the person).

    The model is shown the person with a margin, not the whole photo: it was made
    for pictures a person fills, and a small figure would get too few of its 256
    pixels. Inside `you` every pixel gets the likeliest PART (the model's own
    opinion on what is background is not asked: `you` is the better outline).

    Outside `you` only face and bare skin are kept, where the model itself sees
    them: a hand the outline missed, and above all OTHER people in the photo.
    They are not protected from cut-outs (the protection works on the main
    person), but "face and skin stay untouched" must hold for them as well.
    """
    h, w = you.shape
    ys, xs = np.nonzero(you)
    if not len(ys):
        return np.zeros((h, w), np.uint8)
    pad = int(0.15 * max(ys.max() - ys.min(), xs.max() - xs.min())) + 8
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1), max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    table = np.asarray(MODEL_TO_LABEL, np.uint8)
    scores = _scores(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    zone = np.zeros((h, w), np.uint8)
    zone[y0:y1, x0:x1] = table[1 + scores[..., 1:].argmax(-1)]
    zone[~you] = 0
    # what the model itself calls face or skin (its opinion on background included):
    # near you from the close look, far from you from one more look at the whole photo
    seen = np.zeros((h, w), np.uint8)
    if (y1 - y0) * (x1 - x0) < h * w:  # there is photo outside the close look: other people may be there
        seen = table[_scores(rgb).argmax(-1)]
    seen[y0:y1, x0:x1] = table[scores.argmax(-1)]
    others = ~you & ((seen == LABELS["face"]) | (seen == LABELS["skin"]))
    zone[others] = seen[others]
    person = int(you.sum())
    # one model pixel covers this many photo pixels: the outline of a part is unsure by about that much
    coarse = max(y1 - y0, x1 - x0) / 256.0
    zone = tidy(zone, person)
    return tidy(grow_skin(zone, reach=max(3, int(round(1.5 * coarse)))), person)


def save_map(rgb, you, path):
    from PIL import Image

    Image.fromarray(parts_map(rgb, you)).save(path)
