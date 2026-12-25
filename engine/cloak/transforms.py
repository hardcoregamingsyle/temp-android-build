"""Differentiable edits the noise is trained to survive.

Rules that let the same code be exported to ONNX and run on a phone:
  * every edit returns the same shape it was given (N, 3, H, W), values in [0, 1]
  * all randomness comes in through `p`, a vector of P_LEN numbers in [0, 1)
  * no Python branching on tensor values
H and W must be multiples of 16 (the JPEG step works on 16x16 blocks).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

P_LEN = 8


# ---------------------------------------------------------------- helpers
def ste_round(x):
    """Round in the forward pass, pretend it did nothing in the backward pass."""
    return x + (torch.round(x) - x).detach()


def ste_clamp(x, lo=0.0, hi=1.0):
    return x + (x.clamp(lo, hi) - x).detach()


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def gaussian_blur(x, sigma, radius=6):
    sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).clamp(min=0.05)
    c = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-(c * c) / (2 * sigma * sigma))
    k = k / k.sum()
    ch = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(ch, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(ch, 1, 1, 1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), kx, groups=ch)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), ky, groups=ch)


def box(x, r):
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="reflect"), 2 * r + 1, stride=1)


def _pixel_coords(x):
    h, w = x.shape[-2:]
    ys = torch.arange(h, dtype=x.dtype, device=x.device) + 0.5
    xs = torch.arange(w, dtype=x.dtype, device=x.device) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return gx, gy


def _sample(x, px, py, mode="bilinear"):
    """Read x at pixel positions (px, py), each of shape (H, W)."""
    h, w = x.shape[-2:]
    grid = torch.stack((px / w * 2 - 1, py / h * 2 - 1), dim=-1)
    grid = grid.unsqueeze(0).expand(x.shape[0], -1, -1, -1)
    return F.grid_sample(x, grid, mode=mode, padding_mode="reflection", align_corners=False)


# ---------------------------------------------------------------- JPEG
def _dct2_matrix():
    d = torch.tensor(
        [
            [
                (math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8))
                * math.cos(math.pi * (2 * i + 1) * k / 16)
                for i in range(8)
            ]
            for k in range(8)
        ],
        dtype=torch.float32,
    )
    return torch.kron(d, d)  # 64 x 64, row-major blocks


_Q_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]
_Q_CHROMA = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
]


def _code_plane(plane, table, dct):
    """DCT -> quantise -> inverse DCT on one (N, 1, H, W) plane in 0..255."""
    blocks = F.pixel_unshuffle(plane - 128.0, 8)
    coef = F.conv2d(blocks, dct.view(64, 64, 1, 1))
    q = table.view(1, 64, 1, 1)
    coef = ste_round(coef / q) * q
    back = F.conv2d(coef, dct.t().reshape(64, 64, 1, 1))
    return F.pixel_shuffle(back, 8) + 128.0


def jpeg_round_trip(x, quality):
    """Differentiable JPEG with 4:2:0 colour subsampling. `quality` is 1..100."""
    dct = _dct2_matrix().to(x.device, x.dtype)
    quality = torch.as_tensor(quality, dtype=x.dtype, device=x.device)
    scale = torch.where(quality < 50, 5000.0 / quality, 200.0 - 2.0 * quality)

    def table(base):
        t = torch.tensor(base, dtype=x.dtype, device=x.device)
        return torch.floor((t * scale + 50.0) / 100.0).clamp(1.0, 255.0)

    r, g, b = (x[:, i : i + 1] * 255.0 for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    cb, cr = F.avg_pool2d(cb, 2), F.avg_pool2d(cr, 2)

    y = _code_plane(y, table(_Q_LUMA), dct)
    cb = _code_plane(cb, table(_Q_CHROMA), dct)
    cr = _code_plane(cr, table(_Q_CHROMA), dct)

    size = x.shape[-2:]
    cb = F.interpolate(cb, size=size, mode="bilinear", align_corners=False) - 128.0
    cr = F.interpolate(cr, size=size, mode="bilinear", align_corners=False) - 128.0
    out = torch.cat((y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb), 1)
    return ste_clamp(out / 255.0)


# ---------------------------------------------------------------- edits
def identity(x, p):
    return x


def jpeg(x, p):
    quality = 30.0 + 65.0 * p[0]
    # Shift the 8x8 grid so the noise cannot rely on where the blocks fall.
    dx, dy = torch.floor(p[1] * 8.0), torch.floor(p[2] * 8.0)
    gx, gy = _pixel_coords(x)
    y = jpeg_round_trip(_sample(x, gx - dx, gy - dy), quality)
    return _sample(y, gx + dx, gy + dy)


def upload(x, p):
    """What a chat or photo app does before anyone else sees the picture: bring it
    to the app's own size, then save it as a JPEG at that size.

    The JPEG blocks sit on the resized picture, not on ours, and that is what
    wipes fine noise. `x` is the photo alone, of any size (see ANY_SIZE). The
    working size depends on `p`, so unlike the other edits this one cannot be
    exported with a fixed shape (it is only used on a computer).
    """
    h, w = x.shape[-2:]
    scale = 0.5 * 3.0 ** float(p[0])  # 0.5x to 1.5x, small and large equally often
    sh, sw = (max(16, round(v * scale)) for v in (h, w))
    y = ste_clamp(F.interpolate(x, size=(sh, sw), mode="bicubic", align_corners=False, antialias=True))
    # Where the 8x8 blocks fall is the app's business, so shift them at random. The
    # edge is repeated outwards, as JPEG writers do (never wrapped round: that
    # would put the far edge into the same blocks as this one), up to the next
    # multiple of 16 each way.
    dy, dx = int(float(p[2]) * 8), int(float(p[3]) * 8)
    y = F.pad(y, (dx, (-(sw + dx)) % 16, dy, (-(sh + dy)) % 16), mode="replicate")
    y = jpeg_round_trip(y, 40.0 + 55.0 * p[1])[..., dy : dy + sh, dx : dx + sw]
    return ste_clamp(F.interpolate(y, size=(h, w), mode="bicubic", align_corners=False, antialias=True))


def _down_up(x, scale):
    """Shrink by `scale` and enlarge again, keeping the tensor shape fixed."""
    soft = gaussian_blur(x, (0.5 * (1.0 / scale - 1.0)).clamp(min=0.05))
    gx, gy = _pixel_coords(x)
    cx, cy = gx * scale - 0.5, gy * scale - 0.5
    ix, iy = torch.floor(cx), torch.floor(cy)
    fx, fy = cx - ix, cy - iy
    px0, px1 = (ix + 0.5) / scale, (ix + 1.5) / scale
    py0, py1 = (iy + 0.5) / scale, (iy + 1.5) / scale
    top = _sample(soft, px0, py0) * (1 - fx) + _sample(soft, px1, py0) * fx
    bot = _sample(soft, px0, py1) * (1 - fx) + _sample(soft, px1, py1) * fx
    return top * (1 - fy) + bot * fy


def resize(x, p):
    return _down_up(x, 0.25 + 0.75 * p[0])


def _inside_photo(x, sx, sy, pw, ph):
    """Sample x at (sx, sy), painting black anything that is not photo."""
    gx, gy = _pixel_coords(x)
    keep = (sx >= 0) & (sx <= pw) & (sy >= 0) & (sy <= ph) & (gx <= pw) & (gy <= ph)
    return _sample(x, sx, sy) * keep.to(x.dtype)


def geometry(x, p, extent=(1.0, 1.0), box=None):
    """Crop, zoom out with borders, shift, rotate, squash, shear and mirror.

    Works about the middle of the photo, not of the square canvas: `extent` is
    the (width, height) share of the canvas that the photo occupies.
    """
    zoom = 0.7 + 0.6 * p[0]  # below 1 crops in, above 1 shrinks inside a border
    angle = (2.0 * p[3] - 1.0) * (math.pi / 15.0)
    aspect = torch.exp((2.0 * p[4] - 1.0) * 0.3)
    shear = (2.0 * p[5] - 1.0) * 0.05
    flip = torch.where(p[6] > 0.5, -torch.ones_like(p[6]), torch.ones_like(p[6]))
    pw, ph = extent[0] * x.shape[-1], extent[1] * x.shape[-2]
    gx, gy = _pixel_coords(x)
    u, v = gx - pw / 2.0, gy - ph / 2.0
    cos, sin = torch.cos(angle), torch.sin(angle)
    su = (cos * u - sin * v + shear * v) * zoom * aspect * flip
    sv = (sin * u + cos * v) * zoom / aspect
    slack = torch.abs(1.0 - zoom)
    tx = (2.0 * p[1] - 1.0) * slack * pw / 2.0
    ty = (2.0 * p[2] - 1.0) * slack * ph / 2.0
    return _inside_photo(x, su + pw / 2.0 + tx, sv + ph / 2.0 + ty, pw, ph)


def tight_crop(x, p, extent=(1.0, 1.0), box=None):
    """Crop closely around the person, the easiest way to throw the decoy away.

    `box` is (left, top, right, bottom) of the person as shares of the canvas.
    """
    h, w = x.shape[-2:]
    pw, ph = extent[0] * w, extent[1] * h
    left, top, right, bottom = box if box is not None else (0.0, 0.0, extent[0], extent[1])
    bw, bh = (right - left) * w, (bottom - top) * h
    scale = (max(bw / pw, bh / ph) * (1.0 + 0.35 * p[0])).clamp(0.2, 1.0)
    cx = (left + right) / 2.0 * w + (p[1] - 0.5) * 0.1 * bw
    cy = (top + bottom) / 2.0 * h + (p[2] - 0.5) * 0.1 * bh
    gx, gy = _pixel_coords(x)
    return _inside_photo(x, cx + (gx - pw / 2.0) * scale, cy + (gy - ph / 2.0) * scale, pw, ph)


def blur(x, p):
    return gaussian_blur(x, 0.3 + 2.2 * p[0])


def noise(x, p):
    sigma = 0.01 + 0.07 * p[0]
    gx, gy = _pixel_coords(x)
    ch = torch.arange(x.shape[1], dtype=x.dtype, device=x.device).view(-1, 1, 1)
    h = torch.sin(gx * 12.9898 + gy * 4.1414 + ch * 37.719 + p[1] * 917.0) * 43758.5453
    n = (h - torch.floor(h) - 0.5) * math.sqrt(12.0)
    return ste_clamp(x + sigma * n.unsqueeze(0))


def color(x, p):
    """Filters: brightness, contrast, saturation, gamma and colour cast."""
    gains = (1.0 + (2.0 * p[4:7] - 1.0) * 0.1).view(1, 3, 1, 1)
    y = x * gains
    grey = luma(y)
    y = grey + (y - grey) * (1.0 + (2.0 * p[2] - 1.0) * 0.5)
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    y = mean + (y - mean) * (1.0 + (2.0 * p[1] - 1.0) * 0.3)
    y = ste_clamp(y + (2.0 * p[0] - 1.0) * 0.15, 1e-4, 1.0)
    return y ** torch.exp((2.0 * p[3] - 1.0) * 0.35)


def quantize(x, p):
    levels = 16.0 + torch.floor(p[0] * 240.0)
    return ste_round(x * (levels - 1.0)) / (levels - 1.0)


def median(x, p):
    """3x3 median filter, a common cheap noise remover."""
    n, c, h, w = x.shape
    patches = F.unfold(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3).view(n, c, 9, h, w)
    med = torch.sort(patches, dim=2).values[:, :, 4]
    mix = 0.5 + 0.5 * p[0]
    return x + mix * (med - x)


def smooth_keep_edges(x, p):
    """Guided filter: what a good denoiser does (flattens noise, keeps edges)."""
    eps = 0.001 + 0.02 * p[0]
    mean = box(x, 4)
    var = box(x * x, 4) - mean * mean
    a = var / (var + eps)
    b = (1.0 - a) * mean
    return ste_clamp(box(a, 4) * x + box(b, 4))


def screenshot(x, p):
    y = _down_up(x, 0.5 + 0.5 * p[0])
    y = y + (0.2 + 1.0 * p[1]) * (y - gaussian_blur(y, 1.0))
    return ste_round(ste_clamp(y) * 255.0) / 255.0


def cleaner(x, p):
    """Rough stand-in for an AI 'clean-up' pass: shrink, re-grain, smooth, sharpen.

    It is only a stand-in. A real diffusion model that redraws the photo is far
    stronger than this and is NOT covered by it.
    """
    y = _down_up(x, 0.3 + 0.35 * p[0])
    y = noise(y, torch.cat((p[1:3] * 0.6, p[2:])))
    y = smooth_keep_edges(y, p[3:])
    return ste_clamp(y + 0.6 * (y - gaussian_blur(y, 1.2)))


EDITS = {
    "identity": identity,
    "jpeg": jpeg,
    "upload": upload,
    "resize": resize,
    "geometry": geometry,
    "tight_crop": tight_crop,
    "blur": blur,
    "noise": noise,
    "color": color,
    "quantize": quantize,
    "median": median,
    "smooth": smooth_keep_edges,
    "screenshot": screenshot,
    "cleaner": cleaner,
}

# ---------------------------------------------------------------- attack views
# Not edits anyone would make. They are extra ways of looking at the picture
# while the noise is made, which are known to help it carry over to other AIs.
def local_crop(x, p, extent=(1.0, 1.0), box=None):
    """A random window of half the photo or more, blown up to full size."""
    pw, ph = extent[0] * x.shape[-1], extent[1] * x.shape[-2]
    side = 0.5 + 0.5 * p[0]
    gx, gy = _pixel_coords(x)
    return _inside_photo(x, p[1] * (1.0 - side) * pw + gx * side, p[2] * (1.0 - side) * ph + gy * side, pw, ph)


def shrink_pad(x, p, extent=(1.0, 1.0), box=None):
    """The whole photo made smaller (to 60 percent or more) and set down somewhere
    inside its own frame, with an empty border round it.

    Of the cheap ways of looking at a picture, this resize-and-pad has the best
    record for making faint noise carry over to AIs it never met.
    """
    pw, ph = extent[0] * x.shape[-1], extent[1] * x.shape[-2]
    size = 0.6 + 0.4 * p[0]
    gx, gy = _pixel_coords(x)
    left, top = p[1] * (1.0 - size) * pw, p[2] * (1.0 - size) * ph
    return _inside_photo(x, (gx - left) / size, (gy - top) / size, pw, ph)


def _dct_square(n, like):
    k = torch.arange(n, dtype=like.dtype, device=like.device)
    d = torch.cos(math.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n)) * math.sqrt(2.0 / n)
    scale = torch.cat((d.new_full((1,), math.sqrt(0.5)), d.new_ones(n - 1)))
    return d * scale[:, None]


def spectrum(x, p):
    """Turn each frequency of the picture up or down a little, at random.

    Every look then resembles the photo as a slightly different AI would take it
    in, which is the cheapest known way to make noise carry over to AIs it never
    met. The swing is 5 to 30 percent: on cut-out models about 10 was measured to
    carry over best (the 50 used on photo classifiers moves outlines too much).
    """
    h, w = x.shape[-2:]
    dh, dw = _dct_square(h, x), _dct_square(w, x)
    gx, gy = _pixel_coords(x)
    hash_ = torch.sin(gx * 78.233 + gy * 12.9898 + p[0] * 613.0) * 43758.5453
    swing = 0.05 + 0.25 * p[3]
    gains = 1.0 + swing * (2.0 * (hash_ - torch.floor(hash_)) - 1.0)
    coef = dh @ (x + (noise(x, p[1:]) - x) * 0.5) @ dw.t()
    return ste_clamp(dh.t() @ (coef * gains) @ dw)


def patches(x, p):
    """Every part of the picture changed in its own way: lighter or darker, flatter or
    harder, blurred or not, with soft borders between the parts.

    The best looks for noise that carries over treat each block of a picture
    differently ("structure invariant", Wang et al. 2023). Theirs also turn and move
    the blocks; here they stay in place, because the clicks must still land on you.
    (Like `upload` it draws its sizes from `p`, so it only runs on a computer.)
    """
    h, w = x.shape[-2:]
    cells = 3 + int(float(p[0]) * 4)  # 3 to 6 parts each way
    gen = torch.Generator().manual_seed(int(float(p[1]) * 2**30))

    def field(low, high):
        rough = torch.rand(1, 1, cells, cells, generator=gen).to(x.device, x.dtype)
        return low + (high - low) * F.interpolate(rough, size=(h, w), mode="bilinear", align_corners=False)

    soft = gaussian_blur(x, 0.5 + 2.0 * p[2])
    y = x + (soft - x) * field(-0.5, 1.0).clamp(min=0.0)  # a third of the parts keep their sharpness
    local = gaussian_blur(F.interpolate(x, size=(max(8, h // 16), max(8, w // 16)), mode="bilinear", align_corners=False, antialias=True), 2.0, radius=5)
    local = F.interpolate(local, size=(h, w), mode="bilinear", align_corners=False)
    return ste_clamp(local + (y - local) * field(0.5, 1.4) + field(-0.12, 0.12))


def denoised(x, p):
    """The picture after a real noise remover (OpenCV's non-local means), gentle to strong.

    After it every cut-out AI finds you again, also those practised on. No slope runs back
    through that program, so the way back goes through a plain blur, which treats fine and
    broad noise much as it does. (Only runs on a computer, like `upload`.)
    """
    import cv2

    seen = (x[0].detach().permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
    strength = 6.0 + 12.0 * float(p[0])
    clean = torch.from_numpy(cv2.fastNlMeansDenoisingColored(seen, None, strength, strength, 7, 21))
    clean = clean.to(x.device, x.dtype).permute(2, 0, 1)[None] / 255.0
    soft = gaussian_blur(x, 0.5 + 1.5 * p[1])
    return soft + (clean - soft).detach()


VIEWS = {"local_crop": local_crop, "spectrum": spectrum, "shrink_pad": shrink_pad, "patches": patches, "denoised": denoised}

# Edits that move content around: every target must move with them.
# They take (x, p, extent, box) instead of (x, p).
GEOMETRIC = frozenset({"geometry", "tight_crop", "local_crop", "shrink_pad"})

# Edits that take a picture of any size. All the others need both sides to be
# multiples of 16.
ANY_SIZE = frozenset({"upload"})
