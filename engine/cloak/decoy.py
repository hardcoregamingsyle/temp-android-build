"""Paint the made-up scene the models should believe they are looking at.

It has one loud fake subject (with a fake face) where `fake` says, and a patchwork
of junk pieces everywhere else. The patchwork ignores your real outline, so
nothing in it follows the shape of you.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _colour(rng):
    return tuple(int(v) for v in rng.integers(0, 256, 3))


def _texture(rng, size):
    """A striped, checked, speckled or shaded fill."""
    a, b = np.array(_colour(rng), np.float32), np.array(_colour(rng), np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    kind = rng.integers(0, 4)
    period = max(4.0, size * float(rng.uniform(0.03, 0.12)))
    angle = float(rng.uniform(0, np.pi))
    ramp = xx * np.cos(angle) + yy * np.sin(angle)
    if kind == 0:
        mix = (np.sin(ramp * 2 * np.pi / period) > 0).astype(np.float32)
    elif kind == 1:
        mix = ((xx // period + yy // period) % 2).astype(np.float32)
    elif kind == 2:
        small = rng.random((size // 8 + 1, size // 8 + 1)).astype(np.float32)
        mix = np.clip(np.asarray(Image.fromarray(small).resize((size, size), Image.BICUBIC)), 0, 1)
    else:
        mix = (ramp - ramp.min()) / (ramp.max() - ramp.min() + 1e-6)
    return a + (b - a) * mix[..., None]


def _phantom_face(rng, size):
    """A crude face, to give face finders something false to lock on to."""
    skin = tuple(int(v) for v in np.clip(np.array([200, 150, 120]) + rng.normal(0, 30, 3), 0, 255))
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.ellipse((s * 0.18, s * 0.05, s * 0.82, s * 0.95), fill=skin + (255,))
    for cx in (0.36, 0.64):
        d.ellipse((s * (cx - 0.08), s * 0.36, s * (cx + 0.08), s * 0.46), fill=(245, 245, 245, 255))
        d.ellipse((s * (cx - 0.03), s * 0.37, s * (cx + 0.03), s * 0.45), fill=(40, 30, 25, 255))
        d.line((s * (cx - 0.1), s * 0.31, s * (cx + 0.1), s * 0.30), fill=(60, 40, 30, 255), width=max(1, size // 40))
    d.line((s * 0.5, s * 0.45, s * 0.46, s * 0.62, s * 0.53, s * 0.63), fill=(120, 80, 70, 255), width=max(1, size // 60))
    d.ellipse((s * 0.37, s * 0.70, s * 0.63, s * 0.78), fill=(150, 60, 70, 255))
    return img.filter(ImageFilter.GaussianBlur(size / 150))


def _edge(mask: np.ndarray, width: int) -> np.ndarray:
    m = Image.fromarray((mask * 255).astype(np.uint8))
    width = width | 1
    grown = np.asarray(m.filter(ImageFilter.MaxFilter(width)))
    shrunk = np.asarray(m.filter(ImageFilter.MinFilter(width)))
    return grown != shrunk


def natural_decoy(canvas: np.ndarray, photo_hw, real: np.ndarray, fake: np.ndarray, painted: np.ndarray) -> np.ndarray:
    """Your own photo with you painted out, and the made-up subject pasted in.

    This is the picture the cut-out AIs should think they are looking at: the
    background simply carries on where you were. Because it is a natural photo,
    different AIs read it alike, which is what lets the noise carry over.
    """
    import cv2

    nh, nw = photo_hw
    photo = canvas[:nh, :nw]
    grow = max(5, max(nh, nw) // 60) | 1
    gone = cv2.dilate(real[:nh, :nw].astype(np.uint8), np.ones((grow, grow), np.uint8))
    half = (max(8, nw // 2), max(8, nh // 2))
    filled = cv2.inpaint(
        cv2.resize(photo, half, interpolation=cv2.INTER_AREA),
        cv2.resize(gone, half, interpolation=cv2.INTER_NEAREST),
        5,
        cv2.INPAINT_TELEA,
    )
    filled = cv2.resize(filled, (nw, nh), interpolation=cv2.INTER_CUBIC)
    out = canvas.copy()
    out[:nh, :nw] = np.where(gone[..., None] > 0, filled, photo)
    out[fake] = painted[fake]
    return out


def make_decoy(seed: int, fake: np.ndarray, shards: np.ndarray) -> np.ndarray:
    """uint8 (S, S, 3) scene. `fake` is (S, S) bool, `shards` is (K, S, S) bool."""
    rng = np.random.default_rng(seed)
    size = fake.shape[0]
    line = max(3, size // 170)
    scene = np.zeros((size, size, 3), np.float32) + np.array(_colour(rng), np.float32)

    for shard in shards:
        if not shard.any():
            continue
        flat = np.array(_colour(rng), np.float32)
        # Mostly flat, lightly patterned: quiet next to the fake subject.
        scene[shard] = (0.7 * flat + 0.3 * _texture(rng, size))[shard]
    for shard in shards:
        scene[_edge(shard, line)] = 20

    scene[fake] = _texture(rng, size)[fake]
    scene[_edge(fake, line * 2)] = 5
    img = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8))

    ys, xs = np.nonzero(fake)
    if len(ys):
        side = int(0.65 * min(ys.max() - ys.min(), xs.max() - xs.min()))
        if side >= 16:
            face = _phantom_face(rng, side).rotate(float(rng.uniform(-20, 20)))
            img.paste(face, (int(xs.mean() - side / 2), int(ys.mean() - side / 2)), face)
    return np.asarray(img, dtype=np.uint8)
