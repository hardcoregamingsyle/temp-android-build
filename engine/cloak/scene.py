"""Look at the photo, work out where the real subject is, and invent another one.

Three things are planned before any noise is made:
  real    where you actually are
  fake    a made-up "main subject" somewhere else, for automatic cut-outs
  shards  meaningless pieces, so a tap on you returns junk instead of you
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

SHARDS_ON_YOU = 12  # small pieces where you are, so no piece holds much of you
SHARDS_ELSEWHERE = 8


@dataclass
class Scene:
    clean: torch.Tensor  # (1, 3, S, S) your photo on the square canvas
    decoy: torch.Tensor  # (1, 3, S, S) the made-up scene
    real: torch.Tensor  # (1, 1, S, S)
    fake: torch.Tensor  # (1, 1, S, S)
    shards: torch.Tensor  # (1, K, S, S)
    valid: torch.Tensor  # (1, 1, S, S) photo (1) or padding (0)
    face: torch.Tensor | None = None  # (1, 1, S, S) where your face is, when a parts map says so

    def map(self, fn):
        """Apply the same movement to every part so they stay lined up."""
        moved = Scene(*(fn(t) for t in (self.clean, self.decoy, self.real, self.fake, self.shards, self.valid)))
        moved.face = None if self.face is None else fn(self.face)
        return moved


def find_subject(canvas: np.ndarray, photo_hw, model_prob: np.ndarray | None = None) -> np.ndarray:
    """Rough outline of the real subject, from pixels and (if given) model guesses.

    `canvas` is uint8 (S, S, 3); only the top-left photo_hw part is photo.
    """
    size = canvas.shape[0]
    nh, nw = photo_hw
    k = 192 / max(nh, nw)
    sh, sw = max(8, round(nh * k)), max(8, round(nw * k))
    small = cv2.resize(canvas[:nh, :nw], (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)

    # How unlike the edges of the photo is each pixel, favouring the middle?
    b = max(2, round(0.08 * min(sh, sw)))
    edge = np.concatenate(
        [lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)]
    )
    dist = np.sqrt((((lab - np.median(edge, 0)) / (edge.std(0) + 8.0)) ** 2).sum(-1))
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    centre = np.exp(-(((xx - sw / 2) / (0.35 * sw)) ** 2 + ((yy - sh / 2) / (0.35 * sh)) ** 2) / 2)
    score = cv2.GaussianBlur(dist * (0.4 + 0.6 * centre), (0, 0), 2.0)
    score = (255 * score / (score.max() + 1e-6)).astype(np.uint8)
    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros((sh, sw), bool)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        for i, area in enumerate(areas, start=1):
            if area >= 0.25 * areas.max():
                keep |= labels == i
    keep = cv2.resize(keep.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)

    if model_prob is not None:
        guess = model_prob[:nh, :nw] > 0.5
        if 0.03 <= guess.mean() <= 0.85:
            keep = guess  # a model that found something sensible beats colour rules

    if not 0.03 <= keep.mean() <= 0.85:
        ellipse = np.zeros((nh, nw), np.uint8)
        cv2.ellipse(ellipse, (nw // 2, nh // 2), (max(1, nw // 4), max(1, int(nh * 0.32))), 0, 0, 360, 1, -1)
        keep = ellipse.astype(bool)

    out = np.zeros((size, size), bool)
    out[:nh, :nw] = keep
    return out


def _blob(size, cx, cy, radius, rng):
    n = 12
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 0.4, n)
    radii = radius * rng.uniform(0.7, 1.25, n)
    pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def _spread_points(mask, count, rng):
    """`count` points well spread over mask (farthest-point sampling)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((0, 2))
    keep = rng.choice(len(ys), size=min(1500, len(ys)), replace=False)
    pts = np.stack([xs[keep], ys[keep]], 1).astype(np.float64)
    chosen = [pts[0]]
    near = ((pts - chosen[0]) ** 2).sum(1)
    while len(chosen) < count:
        chosen.append(pts[near.argmax()])
        near = np.minimum(near, ((pts - chosen[-1]) ** 2).sum(1))
    return np.array(chosen)


def plan_fake(real: np.ndarray, photo_hw, rng) -> tuple[np.ndarray, np.ndarray, bool]:
    """Choose where the fake subject goes, and cut the rest into shards.

    Returns (fake, shards, crowded). `crowded` means you fill so much of the
    photo that there is no decent room for a fake subject.
    """
    size = real.shape[0]
    nh, nw = photo_hw
    pad = max(3, size // 40) | 1
    danger = cv2.dilate(real.astype(np.uint8), np.ones((pad, pad), np.uint8)).astype(bool)
    photo = np.zeros((size, size), bool)
    photo[:nh, :nw] = True

    best, best_score = None, np.inf
    for _ in range(250):
        share = rng.uniform(0.09, 0.2)
        radius = min(np.sqrt(share * nh * nw / np.pi), 0.45 * min(nh, nw))
        cx = rng.uniform(radius, max(radius + 1, nw - radius))
        cy = rng.uniform(radius, max(radius + 1, nh - radius))
        blob = _blob(size, cx, cy, radius, rng) & photo
        if not blob.any():
            continue
        score = (blob & danger).sum() / blob.sum() - 0.3 * share
        if score < best_score:
            best, best_score = blob, score

    # The fake must never sit on you, or the app would cut out part of you.
    fake = best & ~danger if best is not None else np.zeros_like(photo)
    crowded = fake.sum() < 0.04 * nh * nw
    if crowded:
        spare = photo & ~danger
        fake = spare if spare.sum() >= 0.04 * nh * nw else (best if best is not None else spare)

    spread = _spread_points(real & photo, SHARDS_ON_YOU, rng)
    others = np.stack([rng.uniform(0, nw, SHARDS_ELSEWHERE), rng.uniform(0, nh, SHARDS_ELSEWHERE)], 1)
    seeds = np.concatenate([spread, others]) if len(spread) else others
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.stack([(xx - sx) ** 2 + (yy - sy) ** 2 for sx, sy in seeds])
    label = dist.argmin(0)
    count = SHARDS_ON_YOU + SHARDS_ELSEWHERE
    shards = np.stack([(label == i) & ~fake & photo for i in range(count)])
    return fake, shards, bool(crowded)
