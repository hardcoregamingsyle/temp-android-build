"""The models the noise practises against.

Two kinds:
  Surrogate  anything that turns a picture into features (face recognisers, the
             encoders inside image generators). Protection moves the features
             towards the made-up scene and away from your photo.
  Segmenter  a cut-out / sticker model. Protection makes it pick the fake
             subject, and return junk that is not you when clicked or boxed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _vectors(t):
    """Make the channel axis dim 1 for (N, D), (N, L, D) or (N, C, H, W)."""
    return t.transpose(1, 2) if t.dim() == 3 else t


class Surrogate(nn.Module):
    name = "base"
    # The different questions this model gets asked, and how often.
    branches = {"features": 1.0}

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        raise NotImplementedError

    def encode(self, scene):
        """Targets that do not depend on the noise, so they can be reused."""
        return self.features(scene.decoy), self.features(scene.clean)

    @staticmethod
    def feature_terms(feats, encoded, push):
        """How far the model's inner picture is from the made-up scene (and how
        close it still is to your photo). Lower is better."""
        decoy_feats, clean_feats = encoded
        total = 0.0
        for f, fd, fc in zip(feats, decoy_feats, clean_feats):
            f, fd, fc = (_vectors(t) for t in (f, fd, fc))
            toward = 1.0 - F.cosine_similarity(f, fd, dim=1).mean()
            away = F.cosine_similarity(f, fc, dim=1).mean()
            total = total + toward + push * away
        return total / len(feats)

    def feature_loss(self, x, encoded, push):
        if encoded is None or not encoded[0]:
            return 0.0
        return self.feature_terms(self.features(x), encoded, push)

    def loss(self, x, scene, encoded, rng, push=1.0, branch="features"):
        """Lower is better."""
        return self.feature_loss(x, encoded, push)


def pick_point(mask, rng):
    """A random pixel inside mask (1, 1, H, W), as (u, v) in 0..1."""
    idx = torch.nonzero(mask[0, 0] > 0.5)
    if len(idx) == 0:
        return float(rng.random()), float(rng.random())
    y, x = idx[int(rng.integers(len(idx)))].tolist()
    h, w = mask.shape[-2:]
    return (x + 0.5) / w, (y + 0.5) / h


def middle_points(mask, rng=None, jitter=0.0):
    """Where an app, or a careful finger, clicks: the point deepest inside the
    biggest blob of mask (1, 1, H, W), then the deepest point of each of its four
    quarters. Up to five (u, v) in 0..1; `jitter` (a share of the picture) moves
    each a little, staying inside the mask."""
    import cv2
    import numpy as np

    m = (mask[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if count <= 1:
        return []
    main = (labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    h, w = main.shape

    def deepest(part):
        depth = cv2.distanceTransform(part, cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(depth.argmax()), depth.shape)
        return int(x), int(y)

    ys, xs = np.nonzero(main)
    cx, cy = xs.mean(), ys.mean()
    spots = [deepest(main)]
    for right in (False, True):
        for low in (False, True):
            part = ((xs >= cx) == right) & ((ys >= cy) == low)
            if part.sum() > 20:
                quarter = np.zeros_like(main)
                quarter[ys[part], xs[part]] = 1
                spots.append(deepest(quarter))
    out = []
    for x, y in spots:
        if rng is not None and jitter:
            for _ in range(4):
                jx = int(round(x + float(rng.uniform(-jitter, jitter)) * w))
                jy = int(round(y + float(rng.uniform(-jitter, jitter)) * h))
                if 0 <= jx < w and 0 <= jy < h and main[jy, jx]:
                    x, y = jx, jy
                    break
        out.append(((x + 0.5) / w, (y + 0.5) / h))
    return out


def bounding_box(mask, rng=None, jitter=0.0):
    """(left, top, right, bottom) of mask (1, 1, H, W), in 0..1."""
    idx = torch.nonzero(mask[0, 0] > 0.5)
    if len(idx) == 0:
        return 0.0, 0.0, 1.0, 1.0
    h, w = mask.shape[-2:]
    (top, left), (bottom, right) = idx.min(0).values.tolist(), idx.max(0).values.tolist()
    box = [left / w, top / h, (right + 1) / w, (bottom + 1) / h]
    if rng is not None and jitter:
        dx, dy = (box[2] - box[0]) * jitter, (box[3] - box[1]) * jitter
        box = [v + float(rng.uniform(-d, d)) for v, d in zip(box, (dx, dy, dx, dy))]
    return tuple(min(1.0, max(0.0, v)) for v in box)


def _widest(t, k, dim):
    """The largest value within k // 2 steps along one axis (k odd).

    Window sizes are doubled (1, 2, 4, ...), so it takes about log2(k) passes
    instead of k.
    """
    pad = (k // 2, k // 2, 0, 0) if dim == -1 else (0, 0, k // 2, k // 2)
    t = F.pad(t, pad, value=float("-inf"))
    width = 1
    while 2 * width <= k:
        n = t.shape[dim] - width
        t = torch.maximum(t.narrow(dim, 0, n), t.narrow(dim, width, n))
        width *= 2
    if width < k:
        n = t.shape[dim] - (k - width)
        t = torch.maximum(t.narrow(dim, 0, n), t.narrow(dim, k - width, n))
    return t


def grow(mask, k):
    """Widen a mask by k // 2 pixels every way (k odd).

    Exactly what one k-by-k max-pool gives, for a tiny fraction of the work: on a
    1024 picture with k = 85 that pool takes most of a minute on a laptop.
    """
    return _widest(_widest(mask, k, -2), k, -1)


def _fit(t, size):
    """t at `size`; untouched when it already is."""
    if tuple(t.shape[-2:]) == tuple(size):
        return t
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False)


def junk_at(scene, point):
    """What a click or box on you should return: the piece there, with you removed."""
    h, w = scene.shards.shape[-2:]
    x, y = min(w - 1, int(point[0] * w)), min(h - 1, int(point[1] * h))
    i = int(scene.shards[0, :, y, x].argmax())
    keep_out = F.max_pool2d(scene.real, 5, stride=1, padding=2)
    junk = scene.shards[:, i : i + 1] * (1.0 - keep_out)
    if float(junk.sum()) < 0.01 * float(scene.valid.sum()):
        return scene.fake  # nothing left of that piece: hand over the fake instead
    return junk


class Segmenter(Surrogate):
    """A cut-out model.

    Sticker apps work in two steps: find the main blob, then click on it a few
    times (or box it) and cut out what is under. Both steps are attacked.
    """

    prompted = True  # False for models that only find "the main subject"
    feature_weight = 0.5
    # "fake": make the made-up subject the answer. "hide": first make YOU drop out
    # of the answer, then give it something else to hold on to.
    objective = "fake"

    @property
    def branches(self):
        if self.objective == "hide":
            # "found" = the app's finder was not fooled and clicks you five times.
            return {"auto": 0.25, "app": 0.1, "found": 0.25, "tap": 0.25, "box": 0.15}
        return {"auto": 0.3, "app": 0.2, "found": 0.1, "tap": 0.25, "box": 0.15}

    def logits(self, x, points, box=None):
        """Mask scores (1, 1, h, w) for a canvas image.

        `points` is a list of (u, v) clicks in 0..1, `box` a (left, top, right,
        bottom); both None means "find the subject".
        """
        raise NotImplementedError

    def features(self, x):
        return []

    def _own_clicks(self, x, scene, rng):
        """Five clicks on whatever the model itself now calls the main thing."""
        with torch.no_grad():
            found = F.interpolate(self.logits(x, None, None), size=x.shape[-2:], mode="bilinear", align_corners=False)
            blob = ((found > 0) & (scene.valid > 0.5)).float()
        where = blob if float(blob.sum()) > 0 else scene.fake
        return [pick_point(where, rng) for _ in range(5)]

    def hide_prompt(self, x, scene, rng, branch):
        """One way of asking: (clicks, box, what the answer should be instead)."""
        points, box, target = None, None, scene.fake
        if self.prompted:
            if branch == "app":
                points = self._own_clicks(x, scene, rng)
            elif branch == "found":
                points = [pick_point(scene.real, rng) for _ in range(5)]
                target = junk_at(scene, points[0])
            elif branch == "tap":
                points = [pick_point(scene.real, rng)]
                target = junk_at(scene, points[0])
            elif branch == "box":
                box = bounding_box(scene.real, rng, 0.08)
                target = junk_at(scene, pick_point(scene.real, rng))
        return points, box, target

    def _hide_loss(self, x, scene, encoded, rng, push, branch):
        points, box, target = self.hide_prompt(x, scene, rng, branch)
        total = self.hide_terms(self.logits(x, points, box), target, scene)
        return total + self.feature_weight * self.feature_loss(x, encoded, push)

    def _far_from_you(self, scene, real, valid, size):
        """The photo pixels well away from you. It is the same for every look at
        an unmoved picture, so the last answer is kept."""
        kept = getattr(self, "_far_kept", None)
        if kept is None or kept[0] is not scene.real or kept[1] != tuple(size):
            k = 2 * (size[0] // 24) + 1
            kept = (scene.real, tuple(size), (valid * (1.0 - grow(real, k))) > 0.5)
            self._far_kept = kept
        return kept[2]

    def hide_terms(self, logits, target, scene, want_other=True, who=None, spoil=False):
        """Score one answer: you must be out of it, and it must not be empty.

        With want_other=False an empty answer is fine: someone who taps on you
        and gets nothing has no sticker of you. `who` (a mask like scene.real)
        names a part of you that must be out of it instead of all of you: the
        face, for a question that was aimed at the face.

        `spoil` (with want_other=False) accepts a second way out: the answer
        takes in at least as much that is NOT you as it holds of you. Half wall,
        half you is no clean cut-out either, and wall next to you can carry noise
        where an untouched face cannot.
        """
        size = logits.shape[-2:]
        real, valid = _fit(scene.real if who is None else who, size), _fit(scene.valid, size)
        # Every pixel of you must read clearly "no" (below -2), however big you are.
        hide = (F.relu(logits + 2.0) * real).sum() / (real.sum() + 1.0)
        if not want_other:
            prob = torch.sigmoid(logits) * valid
            whole = 4.0 * F.relu(prob.sum() / (valid.sum() + 1.0) - 0.3)
            if not spoil:
                return 4.0 * hide + whole
            you = _fit(scene.real, size)
            outside = (valid > 0.5) & (you < 0.5)
            held = int(((logits > 0) & (you > 0.5)).sum())  # how much of you the answer holds right now
            count = min(int(outside.sum()), max(held, int(0.6 * float(real.sum()))))
            if count < 1:
                return 4.0 * hide + whole
            # that many pixels which are not you must read clearly "yes" (above +2);
            # 12 is about what this lacks on an untouched photo, so the product starts
            # near the plain hiding score and is 0 as soon as EITHER way out is reached
            lacking = F.relu(2.0 - torch.topk(logits[outside], count).values).mean()
            return 4.0 * hide * lacking / 12.0 + whole
        target = _fit(target, size)
        # Somewhere well away from you, a few pixels must read clearly "yes", so
        # the app does not come up empty and fall back to the whole photo.
        far = self._far_from_you(scene, real, valid, size)
        show = logits.new_zeros(())
        if int(far.sum()) > 0.01 * float(valid.sum()):
            count = min(int(far.sum()), max(1, int(0.03 * float(valid.sum()))))
            show = F.relu(2.0 - torch.topk(logits[far], count).values.mean())
        prob = torch.sigmoid(logits) * valid
        whole = F.relu(prob.sum() / (valid.sum() + 1.0) - 0.3)
        each = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid
        inside = (each * target).sum() / (target.sum() + 1.0)
        outside = (each * (1 - target)).sum() / (((1 - target) * valid).sum() + 1.0)
        dice = 1.0 - (2 * (prob * target).sum() + 1.0) / (prob.sum() + target.sum() + 1.0)
        return 4.0 * hide + show + 4.0 * whole + 0.25 * (inside + outside + dice)

    def loss(self, x, scene, encoded, rng, push=1.0, branch="auto"):
        if self.objective == "hide":
            return self._hide_loss(x, scene, encoded, rng, push, branch)
        points, box = None, None
        if branch == "auto" or not self.prompted:  # step 1: what is the main thing?
            target = scene.fake
        elif branch == "app":  # step 2 once step 1 is fooled: clicks land on the fake
            points = [pick_point(scene.fake, rng) for _ in range(5)]
            target = scene.fake
        elif branch == "found":  # step 2 if step 1 still found you
            points = [pick_point(scene.real, rng) for _ in range(5)]
            target = junk_at(scene, points[0])
        elif branch == "tap":  # a person taps on you
            points = [pick_point(scene.real, rng)]
            target = junk_at(scene, points[0])
        else:  # "box": a person or a detector draws a box round you
            box = bounding_box(scene.real, rng, 0.08)
            target = junk_at(scene, pick_point(scene.real, rng))

        logits = self.logits(x, points, box)
        size = logits.shape[-2:]
        target, real, valid = (
            F.interpolate(t, size=size, mode="bilinear", align_corners=False)
            for t in (target, scene.real, scene.valid)
        )
        prob = torch.sigmoid(logits) * valid
        each = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid
        inside = (each * target).sum() / (target.sum() + 1.0)
        outside = (each * (1 - target)).sum() / (((1 - target) * valid).sum() + 1.0)
        dice = 1.0 - (2 * (prob * target).sum() + 1.0) / (prob.sum() + target.sum() + 1.0)
        leak = F.relu((prob * real).sum() / (real.sum() + 1.0) - 0.05)  # any of you left
        whole = F.relu(prob.sum() / (valid.sum() + 1.0) - 0.3)  # never the whole photo
        total = inside + outside + dice + 4.0 * leak + 4.0 * whole
        return total + self.feature_weight * self.feature_loss(x, encoded, push)
