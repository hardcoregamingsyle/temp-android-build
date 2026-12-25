"""Judge a protected photo the way a sticker app would use it, and harden it."""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .engine import Cloaker, to_canvas
from .removers import AIMED_CROPS, CHECK_TO_EDIT, CHECKS, MOVING, crop_to
from .surrogates import Segmenter

LEVELS = ("faint", "subtle", "light", "strong", "maximum", "fortress", "wall")


@torch.no_grad()
def predict(model, canvas_img, points=None, box=None):
    logits = model.logits(canvas_img, points, box)
    logits = F.interpolate(logits, size=canvas_img.shape[-2:], mode="bilinear", align_corners=False)
    return (logits[0, 0] > 0).cpu().numpy()


@torch.no_grad()
def predict_every(model, canvas_img, points=None, box=None):
    """Every candidate cut-out the model has for one question (a lone tap has
    several; `predict` gives only the one the model itself rates best)."""
    every = getattr(model, "every_logits", None)
    answers = every(canvas_img, points, box) if every else [model.logits(canvas_img, points, box)]
    size = canvas_img.shape[-2:]
    return [(F.interpolate(a, size=size, mode="bilinear", align_corners=False)[0, 0] > 0).cpu().numpy() for a in answers]


@torch.no_grad()
def predict_all(model, canvas_img, points=None, box=None):
    """(the cut-out the model itself rates best, every cut-out it offers) for one
    question, from ONE answer of the model: the same as predict() and
    predict_every(), at half the work."""
    candidates = getattr(model, "_candidates", None)
    if candidates is None or (points is None and box is None):
        return predict(model, canvas_img, points, box), predict_every(model, canvas_img, points, box)
    s = model.input_size
    pts = None if points is None else [(u * s, v * s) for u, v in points]
    rect = None if box is None else tuple(v * s for v in box)
    masks, scores = candidates(model._encoded(canvas_img), pts, rect)
    best = int(scores.reshape(-1).argmax())
    shown = (F.interpolate(masks, size=canvas_img.shape[-2:], mode="bilinear", align_corners=False)[0] > 0).cpu().numpy()
    return shown[best], [shown[i] for i in range(shown.shape[0])]


def pieces_of(mask, points=None, box=None):
    """The ways an app commonly tidies a cut-out, each of which could leave a clean
    sticker where the whole answer is spoiled by a loose blob elsewhere: the
    piece(s) under the finger (see under) and the biggest connected piece. A list
    of boolean pictures; empty when the cut-out is one piece (or nothing)."""
    import cv2

    count, pieces, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 2:
        return []
    out = [pieces == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())]
    pointed = under(mask, points, box) if points or box is not None else None
    if pointed is not None:
        out.append(pointed)
    return out


def under(mask, points=None, box=None):
    """The connected piece(s) of a cut-out (a boolean picture) that an app keeping
    only "what was pointed at" would keep: every piece under a click, for a box the
    piece with the most area inside it, and with neither the biggest piece. None
    when that is the whole cut-out anyway, or nothing. Clicks and box are shares of
    the picture, as everywhere in the judging."""
    import cv2

    count, pieces, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 2:  # empty, or one piece
        return None
    h, w = mask.shape
    if points:
        hit = {int(pieces[min(h - 1, int(v * h)), min(w - 1, int(u * w))]) for u, v in points} - {0}
    elif box is not None:
        x0, y0, x1, y1 = (int(round(c)) for c in (box[0] * w, box[1] * h, box[2] * w, box[3] * h))
        inside = np.bincount(pieces[max(0, y0):y1, max(0, x0):x1].ravel(), minlength=count)[1:]
        hit = {1 + int(inside.argmax())} if inside.size and inside.max() > 0 else set()
    else:
        hit = {1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())}
    return np.isin(pieces, list(hit)) if hit else None


def verdict(pred, real, valid, face=None):
    """What would the sticker be?

    "got you" is strict: a face-only sticker, a fair chunk of you, or a sticker
    that is mostly you all count as a failure of the protection.
    """
    pred = pred & valid
    share = pred.sum() / max(1, valid.sum())
    # In a close-up you fill most of the frame yourself, and a cut-out that big is
    # simply a sticker of you; "whole photo" is for pictures where you do not.
    if share > 0.7 and real.sum() < 0.6 * valid.sum():
        return "whole photo"
    hit = (pred & real).sum()
    you = max(1, real.sum())
    if face is not None and face.any() and (pred & face).sum() > 0.3 * face.sum():
        return "got you"
    if hit > 0.15 * you or (hit > 0.03 * you and hit > 0.5 * pred.sum()):
        return "got you"
    if share < 0.01:
        return "nothing"  # the app may fall back to the whole photo
    return "fooled"


def real_mask_full(cloaker: Cloaker) -> np.ndarray:
    """The real-subject outline at the photo's own size."""
    nh, nw = cloaker.small
    h, w = cloaker.rgb.shape[:2]
    small = cloaker.scene.real[0, 0, :nh, :nw].cpu().numpy() > 0.5
    return np.array(Image.fromarray(small).resize((w, h), Image.NEAREST), dtype=bool)


def _rgb(mask):
    return np.repeat((mask * 255).astype(np.uint8)[..., None], 3, axis=2)


def _follow(mask, name, remover, edited_hw, real_full):
    """The same outline after the edit."""
    if mask is None:
        return None
    if name in AIMED_CROPS:
        return crop_to(_rgb(mask), real_full, AIMED_CROPS[name])[..., 0] > 127
    if name in MOVING:
        return remover(_rgb(mask))[..., 0] > 127
    if edited_hw != mask.shape:
        return np.array(Image.fromarray(mask).resize(edited_hw[::-1], Image.NEAREST), dtype=bool)
    return mask


def edit(image, name, remover, real_full, face_full, canvas, device="cpu"):
    """Apply one remover. Returns (canvas tensor, real, face, valid) ready to judge.

    The picture goes to `device` (where the models are); the outlines stay numpy.
    """
    edited = crop_to(image, real_full, AIMED_CROPS[name]) if name in AIMED_CROPS else remover(image)
    real = _follow(real_full, name, remover, edited.shape[:2], real_full)
    face = _follow(face_full, name, remover, edited.shape[:2], real_full)
    x, valid_t, _ = to_canvas(edited, canvas, device)

    def shrink(mask):  # 0.5 is far above the "never exactly zero" floor of to_canvas
        return None if mask is None else to_canvas(_rgb(mask), canvas)[0][0, 0].numpy() > 0.5

    return x, shrink(real), shrink(face), valid_t[0, 0].cpu().numpy() > 0.5


def judge(model, prepared, taps=3):
    """Ask one model for stickers, the ways a person or app would. Yields (mode, verdict)."""
    x, real, face, valid = prepared
    canvas = x.shape[-1]

    def clicks(mask, count, seed):
        ys, xs = np.nonzero(mask)
        pick = np.random.default_rng(seed).choice(len(ys), size=min(count, len(ys)), replace=False)
        return [((xs[i] + 0.5) / canvas, (ys[i] + 0.5) / canvas) for i in pick]

    def say(pred):
        return verdict(pred, real, valid, face)

    found = predict(model, x)
    yield "auto", say(found)
    if not model.prompted:
        return
    # The sticker-app way: find the main blob, click it 5 times, cut that out.
    blob = found & valid
    yield "app", say(predict(model, x, clicks(blob, 5, 11))) if blob.any() else "nothing"
    if not real.any():
        return
    ys, xs = np.nonzero(real)
    box = (xs.min() / canvas, ys.min() / canvas, (xs.max() + 1) / canvas, (ys.max() + 1) / canvas)
    yield "box", say(predict(model, x, None, box))
    aim = face if face is not None and face.any() else real
    for point in clicks(aim, 1, 5) + clicks(real, taps - 1, 7):
        yield "tap", say(predict(model, x, [point]))


def exam(image, models, battery, real_full, canvas, face_full=None, device="cpu"):
    """[(remover, model name, mode, verdict), ...] for every combination."""
    rows = []
    for name, remover in battery.items():
        prepared = edit(image, name, remover, real_full, face_full, canvas, device)
        for model in models:
            for mode, result in judge(model, prepared):
                rows.append((name, model.name, mode, result))
    return rows


def harden(cloaker: Cloaker, rounds=4, steps=None, escalate=True, log=print, gate_models=(), ceiling="strong"):
    """Keep working until the practice checks stop beating the protection.

    `gate_models` are AIs the noise does not practise against. A photo only
    counts as done if they are fooled too. `ceiling` is the most visible level it
    may climb to by itself. The photo has to stay recognisably the same photo, so
    anything above "strong" must be asked for.

    Returns (best image, its check results).
    """
    models = [s for s in cloaker.surrogates if isinstance(s, Segmenter)] + list(gate_models)
    real_full = real_mask_full(cloaker)
    best, best_rows, best_score = None, [], -1.0
    for r in range(rounds):
        cloaker.run(steps)
        image = cloaker.image()
        rows = exam(image, models, CHECKS, real_full, cloaker.cfg.canvas, device=cloaker.cfg.device)
        failed = Counter(name for name, _, _, result in rows if result != "fooled")
        score = 1 - sum(failed.values()) / max(1, len(rows))
        log(f"round {r + 1}: {cloaker.strength}, {100 * score:.0f}/100 checks fooled" + (f", beaten by {sorted(failed)}" if failed else ""))
        if score > best_score:
            best, best_rows, best_score = image, rows, score
        if not failed or r + 1 == rounds:
            break
        for name in failed:
            if name in CHECK_TO_EDIT:
                cloaker.picker.boost(CHECK_TO_EDIT[name])
        # Turning it up makes it more visible, so only do that if still losing badly.
        # (a free-form strength such as "3-20" was chosen on purpose: leave it alone)
        if escalate and cloaker.strength in LEVELS and score < 0.8 and (r >= 1 or score < 0.4):
            level = LEVELS.index(cloaker.strength)
            if level < LEVELS.index(ceiling):
                cloaker.set_strength(LEVELS[level + 1])
    return best, best_rows
