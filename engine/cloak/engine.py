"""The optimiser that grows the noise.

Each step it renders the noise, damages the result with random edits (mostly the
ones currently doing the most harm to the protection), asks one of the models
what it now sees, and nudges the noise so the model is more wrong.
"""
from __future__ import annotations

import copy
import math
import secrets
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import transforms as T
from .camouflage import camouflage
from .decoy import make_decoy, natural_decoy
from .perturbation import LAYER_LIMIT, budget_map, busy_map, cloud_blur, layer_cells, new_layers, organic_grids, own_detail, render
from .scene import Scene, find_subject, plan_fake
from .surrogates import Segmenter, bounding_box, grow


# What the eye notices on an ordinary patch (0..255 steps), for each yardstick the
# "soften" pull can use: "classic" is the textbook just-noticeable-difference map
# (it lets dark hair and sharp edges carry far too much for a phone screen);
# "hides" is what the surroundings really hide (visibility.allowed_map).
# (Each two thirds of the value first tried, 5.0 and 1.5: those trials were on a
# 3:2 photo while a model's push was still averaged over the square canvas,
# padding included, which made the push 1.5 times larger there. Now that the
# push is averaged over the photo alone, these keep the same balance.)
TYPICAL_THRESHOLD = {"classic": 10.0 / 3.0, "hides": 1.0}


@dataclass
class Config:
    canvas: int = 1024  # working size; must be a multiple of 64
    strength: str = "strong"
    steps: int = 200
    samples: int = 4  # damaged copies examined per step
    max_chain: int = 3  # most edits stacked on top of each other
    lr: float = 0.08
    push: float = 1.0
    coarse_share: float = 0.5
    hardness: float = 4.0  # how strongly to favour edits that are beating us
    mix: str = "split"  # "free" lets coarse or fine noise use the whole limit
    fine_colour: bool = False  # may the fine noise change colour, not just brightness?
    finest: int = 1  # finest noise grid is canvas // finest (1, 2 or 4; above 4: coarse layers only)
    chroma: float = 1.0  # share of the noise's colour that is kept (the rest becomes brightness)
    focus: float = 1.0  # share of the allowance kept far from you and from the decoy (1 = the same everywhere)
    busy_power: float = 1.0  # above 1: only really busy places get the big allowance (see budget_map)
    band_gain: float = 1.0  # times the allowance in a thin band along your outline (where it counts most)
    blotch: float = 1.0  # share of the coarse noise (soft bands) kept where the photo is smooth; busy places keep it all
    lone_edges: float = 1.0  # how busy a lone sharp edge counts (see busy_map); 0 keeps halos off plain outlines
    cap: float = 255.0  # no pixel may move more than this many steps, whatever the gains say
    dark: float = 0.0  # how much a very dark area counts as a hiding place for fine grain (see busy_map)
    soften: float = 0.0  # pull toward noise the eye cannot see (0 = off; about 0.3 to 1)
    soften_bands: float = 2.0  # extra pull on the soft, broad part of the noise, which shows most
    soften_yardstick: str = "hides"  # which visibility map the pull uses (see TYPICAL_THRESHOLD)
    soften_person: float = 1.0  # above 1: the pull is this many times stronger on you (where viewers look)
    # The eye model in the loop (cloak/eye.py): everything a viewer could see is
    # pulled back, brightness most, colour less, blue least, texture hiding it.
    eye: float = 0.0  # how hard, times the calibrated strength (0 = off)
    eye_wall: float = 0.5  # past this visibility (1 = just noticed on a plain patch) the pull grows much faster
    blue: float = 1.0  # the blue channel's allowance is this many times the others' (never above `cap`)
    lr_end: float = 0.3  # share of `lr` left at the last step: lower lets the noise settle instead of jittering
    # Tiny shifts of the photo's own detail, next to (or instead of) added noise.
    # Moving a piece of the photo by a fraction of a pixel changes nothing on a
    # plain wall or on smooth skin, changes the pixels a lot on an edge or in
    # hair while the eye sees next to nothing, and no denoiser can take it out.
    shift: float = 0.0  # the furthest any pixel is moved, in pixels of a photo 1024 long (0 = off)
    shift_lone: float = 1.0  # share of that allowed on a lone sharp edge (a door frame), where a wobble could show
    # The skin shield (cloak/skin.py): your bare skin, your face whole, and any
    # very plain surface of you get next to no noise, whatever the AIs ask for.
    # On skin the fake edges that fool an AI are exactly what a viewer sees first.
    # Texture match: every noise layer may be at most this many times as strong as
    # the photo's own detail of the same scale at that spot (see own_detail), so
    # the noise cannot draw tiles in fine hair or anything on a blurred wall.
    # 0 = off (the layers then share one allowance per pixel, as before).
    # With it (or with `base`) the settings `blotch` and `blue` do not apply.
    texture: float = 0.0
    # What every noise layer may do even on a perfectly plain surface, in 0..255
    # steps, one number per layer from the coarsest (64-pixel cells) to the finest:
    # found by showing blind viewers a pattern of one cell size at a time. Soft
    # large patches and single-pixel grain can be stronger than the mid-size
    # "maze" in between before anybody sees them. Empty = no such floor. Added to
    # the texture match; the allowance (`strength`, `cap`, `skin`) still holds on top.
    base: tuple = ()
    # Light, not paint: 1 = the noise acts the way a change of lighting does. It
    # scales with the photo's local brightness (the numbers above then hold for
    # mid-grey; near-black hair gets a tenth of them, a sunlit wall a quarter
    # more, and nothing is pushed into pure white), and it keeps the local colour
    # instead of adding grey. Added grey
    # shows as a milky haze on dark hair and as pale bands on coloured cloth,
    # which is how viewers spotted soft shading in close-ups. 0 = off.
    # With it every limit (strength, cap, skin, base) is a limit on the change of
    # BRIGHTNESS; a colour channel that is stronger than the others there (red on
    # skin) moves up to 1.8 times as far, as it does when real light changes.
    shade: float = 0.0
    # Organic cells: every noise layer is read through its own turned and softly
    # bent grid (bend = how far, in cells), so the noise cannot draw ruler lines,
    # tiles or hatching along the picture's axes. 0 = off (plain square grids).
    organic: float = 0.0
    skin: float = -1.0  # the most the noise may change shielded skin, in 0..255 steps (0 = untouched; below 0 = no shield)
    skin_shift: float = 0.3  # share of the shift allowed inside the shield (a face must not be bent either)
    zones: str = ""  # a parts map of the photo (a picture file: 1 = face, 2 = bare skin, anything else free; in the app a body-parts model makes it). When given, the shield is exactly face + bare skin instead of the colour test: `skin` is the limit for the face, `body` (if 0 or more) for the bare skin
    face: tuple | None = None  # (left, top, right, bottom) of your face, as shares of the photo's width and height (in the app a face finder gives it); only used with `body`
    # With zones: your hair (map label 4) can have limits of its own. Hair is where a
    # practised picture showed first once face and skin were clean: bricks of up to
    # 32 steps, and a pale haze where the hair is near-black (it can only get lighter).
    hair: float = -1.0  # the most the noise may change your hair, in 0..255 steps (below 0 = no limit of its own)
    # Dark hair can hide a shadow but not a light patch: lifting near-black hair is
    # what showed as pale blocks. With hair_lift the noise may LIGHTEN a hair pixel
    # by at most this share of the pixel's own brightness (0.5 = half as bright
    # again: 10 -> 15 in near-black hair, no limit to speak of on lit curls), while
    # it may still darken it by the whole allowance. Below 0 = off.
    hair_lift: float = -1.0
    # What shows on a lit hair rim is not the change of brightness (curls hide that)
    # but its TINT: pink and green tiles on brown hair. hair_chroma is the share of
    # the noise's colour kept in the hair (0 = the hair only gets lighter or darker,
    # its own colour kept); below 0 = the same share as everywhere (chroma).
    hair_chroma: float = -1.0
    hair_light: float = 0.0  # 1 = in the hair the allowance follows the photo's own brightness there (a tenth in near-black hair, all of it from mid-grey up), so dark hair stays dark; 0 = off
    body: float = -1.0  # the most the noise may change the shielded parts OUTSIDE the face box (bare arms, chest, plain cloth), in 0..255 steps; `skin` then holds for the face alone. Below 0 = one limit for the whole shield
    seam: float = 0.0  # the least allowance (0..255 steps) in a thin band along the borders between shielded skin and what touches it inside you (hairline, neckline, hems); 0 = off
    seam_width: float = 0.004  # half-width of that band, as a share of the photo's longer side (4 pixels of 1024)
    # Above 0: the noise holds no soft shape broader than this many pixels (its
    # slow part, a blur of that width, is taken out every time it is drawn).
    # Big soft shapes are what the eye joins up into outlines that are not in
    # the photo, and the cut-out AIs do not need them (band dial, 25 Dec). 0 = off.
    high_pass: float = 0.0
    # With zones: the same for the face alone. False edges on a face read as pieces of
    # paper stuck on it, from about 3 steps on; a patch shows sooner than fine grain of
    # the same strength (25 Dec, photo 2). Give the face a small limit (`skin`) as well. 0 = off.
    face_grain: float = 0.0
    cloud: float = 0.0  # grid-free noise: every layer holds twice as many values and is blurred by this many of them when drawn (1 is right; 0 = square cells), so it draws soft shapes of any outline, never tiles
    skin_texture: float = 1.0  # share of the texture match (fine noise hidden in the photo's own texture) allowed inside the shield: skin's own grain hides little once you zoom in
    band_width: float = 0.012  # half-width of that band, as a share of the canvas
    band_texture: float = 0.0  # 1 = the band's extra allowance only where the photo is busy (no halo on plain outlines)
    paint: float = 0.0  # share of the limit spent on visible camouflage (0 = none)
    jitter: float = 0.0  # wobble the practice models' insides, so no quirk is relied on
    # Practise against someone who takes part of the noise back in the smartest way:
    # every look is first pushed the way that brought you back for the AI asked just
    # before (mostly another one), by up to this share of each pixel's allowance.
    # Noise that still works then sits on what the AIs have in common, not on a
    # knife's edge of one (the idea of "reverse perturbation", Qin et al. 2022, and
    # "common weakness", Chen et al. 2023). 0 = off.
    counter: float = 0.0
    smooth_sigma: float = 1.0  # how far gradients are blurred
    objective: str = "fake"  # "hide": make you drop out first (see Segmenter)
    warmup: float = 0.0  # share of the steps spent on the unedited photo first
    plain_share: float | None = None  # after that: share of looks at the unedited photo (None: half, rounded down)
    travel: float = 0.0  # share of the edited looks that pass through an app upload
    alone: float = 0.6  # share of those uploads that come with no other edit
    views: tuple = ()  # extra attack-only views (T.VIEWS)
    view_share: float = 0.5  # share of the edited looks that get one of them
    decoy: str = "patchwork"  # "natural": your photo with you painted out
    edits: tuple = field(default_factory=lambda: tuple(T.EDITS))
    device: str = "cpu"


class EditPicker:
    """Spend more practice on whichever edit currently undoes the protection best."""

    def __init__(self, names, hardness, rng):
        self.names = [n for n in names if n != "identity"]
        self.score = np.ones(len(self.names))  # 1.0 == model unaffected
        self.hardness = hardness
        self.rng = rng

    def probabilities(self):
        z = np.exp(self.hardness * (self.score - self.score.max()))
        return 0.7 * z / z.sum() + 0.3 / len(z)

    def chain(self, max_len):
        if not self.names:
            return []
        k = int(self.rng.integers(1, min(max_len, len(self.names)) + 1))
        picked = self.rng.choice(len(self.names), size=k, replace=False, p=self.probabilities())
        return [self.names[i] for i in picked]

    def report(self, chain, relative_loss):
        for name in chain:
            if name in self.names:
                i = self.names.index(name)
                self.score[i] += 0.2 * (relative_loss - self.score[i])

    def boost(self, name):
        if name in self.names:
            i = self.names.index(name)
            self.score[i] = max(self.score.max(), 1.0) + 0.2


def to_canvas(rgb: np.ndarray, size: int, device="cpu"):
    """Longest side to `size`, padded bottom/right (the way segmenters do it)."""
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC)
    t = torch.from_numpy(np.array(small, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    canvas = torch.zeros(1, 3, size, size)
    valid = torch.zeros(1, 1, size, size)
    canvas[..., :nh, :nw] = t
    valid[..., :nh, :nw] = 1.0
    return in_frame(canvas, valid).to(device), valid.to(device), (nh, nw)


FLOOR = 1.0 / 2550  # a tenth of one brightness step: far too small to see


def in_frame(x, valid):
    """Padding exactly zero, photo never exactly zero.

    The models tell the photo from its padding by that, so a photo with a pure
    black bar along an edge must not look like padding.
    """
    return x.clamp(min=FLOOR) * valid


def _resize(t, size):
    return F.interpolate(t, size=size, mode="bicubic", align_corners=False, antialias=True)


def from_canvas(delta, shape_small, rgb: np.ndarray, limit=None, lift=None) -> np.ndarray:
    """Stretch the noise back to the photo's full size and add it.

    `limit` (the canvas-sized allowance map) keeps the stretched noise inside each
    pixel's allowance: stretching a photo-sized noise overshoots at sharp turns,
    by a quarter of the allowance or more. `lift` (see Config.hair_lift) is
    (allowance, hair map, share), the first two canvas-sized: in the hair no pixel
    of the photo is lightened by more than that share of ITS OWN brightness. The
    brightness is read from the full-size photo here, not from the smaller working
    copy, where a thin dark strand between lit curls has its neighbours' brightness.
    """
    nh, nw = shape_small
    size = tuple(rgb.shape[:2])

    def stretched(t):
        return torch.nn.functional.interpolate(t[..., :nh, :nw], size=size, mode="bilinear", align_corners=False)

    d = _resize(delta[..., :nh, :nw], size)
    if limit is not None:
        top = stretched(limit)
        d = torch.maximum(torch.minimum(d, top), -top)
    if lift is not None:
        room, hair, share = lift
        room, hair = stretched(room), stretched(hair)
        photo = torch.from_numpy(np.ascontiguousarray(rgb)).to(room.device, room.dtype).permute(2, 0, 1)[None] / 255.0
        d = torch.minimum(d, room * (1.0 - hair) + torch.minimum(room, share * T.luma(photo)) * hair)
    d = d[0].permute(1, 2, 0).cpu().numpy() * 255.0
    return np.clip(np.rint(rgb.astype(np.float32) + d), 0, 255).astype(np.uint8)


SHIFT_DIVISORS = (32, 16, 8, 4)  # the shift field is built from grids of canvas // these


def move(x, flow):
    """Resample `x` with every pixel taken from `flow` pixels away (flow: 1 x 2 x
    H x W, right and down). Smooth interpolation, the edge repeated outwards."""
    h, w = x.shape[-2:]
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=x.dtype, device=x.device), torch.arange(w, dtype=x.dtype, device=x.device), indexing="ij"
    )
    grid = torch.stack(((2.0 * (xs + flow[:, 0]) + 1.0) / w - 1.0, (2.0 * (ys + flow[:, 1]) + 1.0) / h - 1.0), -1)
    return F.grid_sample(x, grid, mode="bicubic", padding_mode="border", align_corners=False)


def _on_photo(fn, x, p, extent, any_size):
    """Run an edit on the photo alone, not on the square canvas.

    The canvas has black padding below and to the right of the photo. A blur, a
    resize or a JPEG block that reaches into it darkens the photo's last rows and
    columns, which no real app does. So the photo is cut out, its edge repeated
    outwards to the next multiple of 16 where the edit needs that, and the result
    put back on a clean canvas.
    """
    height, width = x.shape[-2:]
    w, h = min(width, max(1, round(extent[0] * width))), min(height, max(1, round(extent[1] * height)))
    if (h, w) == (height, width):
        return fn(x, p)
    photo = x[..., :h, :w]
    if not any_size:
        photo = F.pad(photo, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
    return F.pad(fn(photo, p)[..., :h, :w], (0, width - w, 0, height - h))


def _apply(chain, params, x, extent, box):
    for name, p in zip(chain, params):
        fn = T.EDITS[name] if name in T.EDITS else T.VIEWS[name]
        if name in T.GEOMETRIC:
            x = fn(x, p, extent, box)
        else:
            x = _on_photo(fn, x, p, extent, name in T.ANY_SIZE)
    return x


def _mask_tensor(mask: np.ndarray, device):
    return torch.from_numpy(mask.astype(np.float32))[None, None].to(device)


class Cloaker:
    """Protects one photo. `run` can be called again to keep strengthening it.

    `real_mask` (photo-sized bool) says where you are, if the caller knows; the
    app can get it from a tap. Otherwise it is worked out from the picture.
    """

    def __init__(self, rgb: np.ndarray, surrogates, cfg: Config | None = None, seed=None, real_mask=None):
        cfg = cfg or Config()
        if not surrogates:
            raise ValueError("No models to practise against.")
        if cfg.canvas % 64:
            raise ValueError("canvas must be a multiple of 64")
        self.cfg, self.rgb, self.surrogates = cfg, rgb, list(surrogates)
        # A secret per photo, so no two photos carry the same pattern.
        self.seed = secrets.randbits(62) if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)
        gen = torch.Generator().manual_seed(self.seed % (2**62))

        clean, valid, self.small = to_canvas(rgb, cfg.canvas, cfg.device)
        self.extent = (self.small[1] / cfg.canvas, self.small[0] / cfg.canvas)
        self.scene = self._plan(clean, valid, real_mask)
        self.box = bounding_box(self.scene.real)
        self.detail = None
        if cfg.texture > 0:
            nh, nw = self.small
            photo = (clean[0, :, :nh, :nw].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            self.detail = []
            for m in own_detail(photo, cfg.finest):
                full = torch.zeros(1, 1, cfg.canvas, cfg.canvas)
                full[0, 0, :nh, :nw] = torch.from_numpy(m)
                self.detail.append(full.to(cfg.device))
        self.keeps = None
        self.weber, self.tint = None, None
        if cfg.shade > 0:
            # every pixel's own brightness and colour: light multiplies what is there, so a
            # dark strand of hair in front of a bright wall stays dark
            light = T.luma(clean)
            weber = (light / 0.5).clamp(0.1, 1.25)
            tint = (clean / light.clamp(min=0.02)).clamp(0.4, 1.8)
            self.weber = ((1.0 - cfg.shade) + cfg.shade * weber) * valid
            self.tint = 1.0 + cfg.shade * (tint - 1.0)
            # room left below white for the strongest channel: a change that runs into
            # white loses its colour there (a salmon sleeve got blown-out white patches)
            self.room = ((1.0 - clean.amax(1, keepdim=True)).clamp(min=2.0 / 255.0) / self.tint.amax(1, keepdim=True)) * valid
        self.floors = None  # per layer: what it may do on a plain surface (cfg.base), in 0..1 units
        if cfg.base:
            cells = layer_cells(cfg.finest)
            if len(cfg.base) != len(cells):
                raise ValueError(f"base needs {len(cells)} numbers, one per layer (cells of {', '.join(str(c) for c in cells)} pixels)")
            self.floors = [float(b) / 255.0 for b in cfg.base]
        if self.detail is not None or self.floors is not None:
            if cfg.mix != "clip":
                raise ValueError('texture and base need mix="clip"')
            if cfg.blue != 1.0:
                raise ValueError("texture and base cannot be combined with blue (the blue channel would get past the per-layer limit)")
        if cfg.shade > 0 and cfg.blue != 1.0:
            raise ValueError("shade cannot be combined with blue (shade already gives every channel its own share)")
        self.shield = None
        self.face_part = None
        self.hair_part = None  # with zones and a hair limit: 1 on your hair, soft rim
        self.hair_dim = None  # with hair_light: the share of the allowance dark hair keeps
        self.up_limit = None  # with hair_lift: how far each pixel may be LIGHTENED (0..1 units; the allowance outside the hair)
        self.hair_glow = None  # with hair_lift: hair_lift x the photo's own brightness
        self.grain_part = None  # with face_grain: 1 on faces, soft rim
        if cfg.face_grain > 0 and not cfg.zones:
            raise ValueError("face_grain needs zones (the parts map says where the face is)")
        self.chroma = cfg.chroma  # a number, or with hair_chroma a per-pixel map
        if (cfg.hair >= 0 or cfg.hair_light > 0 or cfg.hair_lift >= 0 or cfg.hair_chroma >= 0) and not cfg.zones:
            raise ValueError("hair, hair_light, hair_lift and hair_chroma need zones (the parts map says where the hair is)")
        if cfg.hair_chroma > 1.0:
            raise ValueError("hair_chroma is a share, 0..1 (below 0 = off)")
        if cfg.hair_chroma >= 0 and (cfg.shade > 0 or cfg.blue != 1.0 or cfg.paint > 0):
            raise ValueError("hair_chroma cannot be combined with shade, blue or paint (each of them colours the noise after the colour share is taken)")
        if cfg.hair_lift >= 0 and (cfg.shade > 0 or cfg.blue != 1.0 or cfg.paint > 0 or cfg.seam > 0):
            raise ValueError("hair_lift cannot be combined with shade, blue, paint or seam (each of them moves the allowance on its own)")
        if cfg.hair_lift >= 0 and cfg.shift > 0:
            # the limit is each pixel's own brightness; a moved pixel would get the limit of the spot it lands on
            raise ValueError("hair_lift cannot be combined with shift")
        if not 0.0 <= cfg.hair_light <= 1.0:
            raise ValueError("hair_light is a share, 0..1")
        if cfg.hair_light > 0 and cfg.shade > 0:
            raise ValueError("hair_light cannot be combined with shade (shade already scales the allowance with brightness everywhere; together the hair would get it twice)")
        if (cfg.hair >= 0 or cfg.hair_light > 0) and cfg.seam > 0:
            raise ValueError("the hair limits cannot be combined with seam (the seam's floor along the hairline would lift the hair above its own limit)")
        if cfg.zones:
            if cfg.skin < 0:
                raise ValueError("zones needs a limit for the shielded parts (skin 0 or more)")
            if cfg.face is not None:
                raise ValueError("zones already says where the face is: leave the face box out")
            nh, nw = self.small
            parts = np.asarray(Image.open(cfg.zones).convert("L").resize((nw, nh), Image.NEAREST))
            soft = max(3, int(0.006 * cfg.canvas)) | 1  # a soft rim of a few pixels, as the colour shield has

            def laid_out(mask):
                full = torch.zeros(1, 1, cfg.canvas, cfg.canvas)
                full[0, 0, :nh, :nw] = torch.from_numpy(mask.astype(np.float32))
                blurred = F.avg_pool2d(F.pad(full, (soft // 2,) * 4, mode="replicate"), soft, stride=1)
                return torch.maximum(full, blurred).to(cfg.device)

            self.shield = laid_out((parts == 1) | (parts == 2))
            # Other people's faces in the map are shielded like yours, but a practice
            # question "aimed at the face" means YOUR face: the face parts that touch
            # your own outline.
            import cv2

            mine = np.zeros((nh, nw), bool)
            you_here = (self.scene.real[0, 0, :nh, :nw] > 0.5).cpu().numpy()
            count, pieces = cv2.connectedComponents((parts == 1).astype(np.uint8), connectivity=8)
            for i in range(1, count):
                if (you_here & (pieces == i)).any():
                    mine |= pieces == i
            face = torch.zeros(1, 1, cfg.canvas, cfg.canvas)
            face[0, 0, :nh, :nw] = torch.from_numpy(mine.astype(np.float32))
            self.scene.face = face.to(cfg.device)
            if cfg.body >= 0:
                self.face_part = torch.minimum(laid_out(parts == 1), self.shield)
            if cfg.face_grain > 0:
                self.grain_part = laid_out(parts == 1)
            if cfg.hair >= 0 or cfg.hair_light > 0 or cfg.hair_lift >= 0 or cfg.hair_chroma >= 0:
                # (the shield is applied after the hair's limits, so where the two soft rims
                # meet, at the hairline, both hold: face and skin keep theirs)
                self.hair_part = laid_out(parts == 4)
                if cfg.hair_light > 0:
                    # as Config.shade does it, but only here: a tenth in near-black hair, all of it from mid-grey up
                    dim = (T.luma(clean) / 0.5).clamp(0.1, 1.0)
                    self.hair_dim = (1.0 - cfg.hair_light) + cfg.hair_light * dim
                if cfg.hair_lift >= 0:
                    self.hair_glow = cfg.hair_lift * T.luma(clean)
                if cfg.hair_chroma >= 0:
                    # min(.., 1): a share above 1 means "all of it", as it does without hair_chroma
                    self.chroma = min(cfg.chroma, 1.0) * (1.0 - self.hair_part) + cfg.hair_chroma * self.hair_part
        elif cfg.skin >= 0 or cfg.skin_texture < 1.0:
            from .skin import skin_shield

            nh, nw = self.small
            you = self.scene.real[0, 0, :nh, :nw].cpu().numpy() > 0.5
            shield = torch.zeros(1, 1, cfg.canvas, cfg.canvas)
            # judged on the photo itself (skin_shield makes its own standard-size copies), laid out like the working copy
            shield[0, 0, :nh, :nw] = torch.from_numpy(skin_shield(np.asarray(rgb)[..., :3], you))
            self.shield = shield.to(cfg.device)
        if cfg.body >= 0 and not cfg.zones:
            if self.shield is None or cfg.skin < 0 or cfg.face is None:
                raise ValueError("body needs the skin shield (skin 0 or more) and a face box (face = left, top, right, bottom as shares of the photo)")
            left, top, right, bottom = (float(v) for v in cfg.face)
            if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
                raise ValueError("face must be left, top, right, bottom as shares of the photo, each 0..1")
            nh, nw = self.small
            box = torch.zeros(1, 1, cfg.canvas, cfg.canvas)
            box[0, 0, int(top * nh) : math.ceil(bottom * nh), int(left * nw) : math.ceil(right * nw)] = 1.0
            soft = max(3, int(0.012 * cfg.canvas)) | 1  # the two limits meet over about 1% of the photo, without a line
            box = F.avg_pool2d(F.pad(box, (soft // 2,) * 4, mode="replicate"), soft, stride=1)
            self.face_part = self.shield * box.to(cfg.device)
        self.seam = None
        if cfg.seam > 0:
            # The borders between shielded skin and what touches it inside the person: a
            # hairline, a neckline, a sleeve's hem, the edge of a strap. A cut-out model
            # reads "one whole person" or "a blouse" off such seams, and the eye forgives
            # a change that sits right on an edge it already sees. The outer outline is
            # left out (that is the band's business, and a halo shows there).
            if self.shield is None or cfg.skin < 0:
                raise ValueError("seam needs the skin shield (skin 0 or more)")
            if self.detail is not None or self.floors is not None or cfg.blue != 1.0:
                # the per-layer shares and the blue ceiling are worked out from the shield alone
                # and would take the seam's allowance away again
                raise ValueError("seam cannot be combined with texture, base or blue")
            from .skin import skin_seams

            nh, nw = self.small
            you = self.scene.real[0, 0, :nh, :nw].cpu().numpy() > 0.5
            seam = torch.zeros(1, 1, cfg.canvas, cfg.canvas)
            seam[0, 0, :nh, :nw] = torch.from_numpy(skin_seams(np.asarray(rgb)[..., :3], you, width=cfg.seam_width * 1024.0))
            self.seam = seam.to(cfg.device) * valid
        self.strength = cfg.strength
        self.set_strength(cfg.strength)
        if cfg.cloud > 0 and cfg.organic > 0:
            raise ValueError("cloud and organic are two ways to lose the square grid: use one")
        if cfg.cloud > 0 and cfg.mix != "clip":
            raise ValueError('cloud needs mix="clip" (the values of a layer must stay within its limit)')
        self.layers = new_layers(gen, cfg.canvas, cfg.device, cfg.fine_colour, cfg.finest, cfg.cloud)
        self.soft = cloud_blur(cfg.finest, cfg.cloud)
        # its own random numbers, so the layers start exactly as they do without it
        self.grids = organic_grids(self.seed + 7919, cfg.canvas, cfg.organic, cfg.finest, cfg.device) if cfg.organic > 0 else None
        self.coarse_keep = None if cfg.blotch >= 1.0 else cfg.blotch + (1.0 - cfg.blotch) * busy_map(clean, cfg.lone_edges)
        self.threshold = None
        if cfg.soften > 0:
            # the smallest change the eye notices at each pixel, in 0..255 steps
            from .visibility import allowed_map, threshold_map

            photo = (clean[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            yardstick = allowed_map if cfg.soften_yardstick == "hides" else threshold_map
            self.threshold = torch.from_numpy(yardstick(photo).astype(np.float32))[None, None].to(cfg.device).clamp(min=1.0)
            self.typical = TYPICAL_THRESHOLD[cfg.soften_yardstick]
        # viewers look at the person first: a mark on a cheek or an arm is noticed
        # long before the same mark on a hedge (applies to both pulls below)
        self.strict = 1.0 + (cfg.soften_person - 1.0) * self.scene.real
        self.eye = None
        if cfg.eye > 0:
            from .eye import Eye
            from .visibility import FILLS_SCREEN, hiding

            # the photo alone: the black padding beside it must not blur into its edge
            nh, nw = self.small
            photo = (clean[0, :, :nh, :nw].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            hide = torch.from_numpy(hiding(photo).astype(np.float32))[None, None].to(cfg.device)
            # viewing sizes for "the photo fills a phone screen" and a 2x zoom, in
            # pixels of the working size
            fills = FILLS_SCREEN * max(nh, nw) / 1024.0
            self.eye = Eye(clean[..., :nh, :nw], valid[..., :nh, :nw], hide, views=(fills, fills / 2.0))
        self.painted = self._paint() if cfg.paint > 0 else None
        self.flow_layers = []
        if cfg.shift > 0:
            self.flow_layers = [
                (torch.randn(1, 2, cfg.canvas // d, cfg.canvas // d, generator=gen) * 0.05).to(cfg.device).requires_grad_(True)
                for d in SHIFT_DIVISORS
            ]
            # how far a pixel may move, in pixels of the working size
            reach = cfg.shift * cfg.canvas / 1024.0
            self.reach = reach * (cfg.shift_lone + (1.0 - cfg.shift_lone) * busy_map(clean, 0.0)) * valid
            if self.shield is not None:
                self.reach = self.reach * (1.0 - (1.0 - cfg.skin_shift) * self.shield)
        self.opt = torch.optim.Adam(self.layers + self.flow_layers, lr=cfg.lr)
        self.picker = EditPicker(cfg.edits, cfg.hardness, self.rng)
        self.order: list[int] = []
        self.history: list[float] = []
        self.looks: list[str] = []  # what each practice look was put through
        self.against = None  # with cfg.counter: which way the last look wanted the photo pushed back

        self._set_objective()
        with torch.no_grad():
            self.encoded = [s.encode(self.scene) for s in self.surrogates]
            # Loss when nothing has been done: the yardstick for "unaffected".
            yard = np.random.default_rng(self.seed + 1)
            self.base, self.base_bare, self.base_parts = [], [], []
            for s, e in zip(self.surrogates, self.encoded):
                full, bare, parts = {}, {}, []
                for branch in s.branches:
                    values, plain = [], []
                    costly = getattr(s, "costly", False)
                    for _ in range(3):
                        values.append(float(s.loss(clean, self.scene, e, yard, cfg.push, branch)))
                        # A moved picture is scored without the "inner picture" part (see
                        # run), so it needs a yardstick without that part too. In "hide"
                        # mode big models say how much of the loss that part was.
                        part = getattr(s, "last", None) if costly and cfg.objective == "hide" else None
                        if part is not None:
                            plain.append(part["pointed"] + part["finder"])
                            parts.append(dict(part))
                        elif costly:
                            plain.append(float(s.loss(clean, self.scene, None, yard, cfg.push, branch)))
                        else:
                            plain.append(values[-1])
                    full[branch], bare[branch] = float(np.mean(values)), float(np.mean(plain))
                self.base.append(full)
                self.base_bare.append(bare)
                # where each separate aim started, to tell how far along it is
                self.base_parts.append({k: float(np.mean([p.get(k, 0.0) for p in parts])) for k in ("pointed", "finder", "face")} if parts else None)
        # How far each model still is from losing you (1 = untouched, 0 = beaten).
        self.need = [1.0] * len(self.surrogates)

    def _plan(self, clean, valid, real_mask):
        """Find the real subject, then invent the fake one."""
        cfg = self.cfg
        nh, nw = self.small
        if real_mask is None:
            canvas = np.rint(clean[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            guesses = []
            with torch.no_grad():
                for s in self.surrogates:
                    if isinstance(s, Segmenter):
                        logits = F.interpolate(s.logits(clean, None), size=clean.shape[-2:], mode="bilinear", align_corners=False)
                        guesses.append(torch.sigmoid(logits)[0, 0].cpu().numpy())
            guess = np.mean(guesses, axis=0) if guesses else None
            real = find_subject(canvas, self.small, guess)
        else:
            real = np.zeros((cfg.canvas, cfg.canvas), bool)
            real[:nh, :nw] = np.array(Image.fromarray(real_mask).resize((nw, nh), Image.NEAREST), dtype=bool)
        fake, shards, self.crowded = plan_fake(real, self.small, self.rng)
        decoy = make_decoy(self.seed, fake, shards)
        if cfg.decoy == "natural":
            canvas = np.rint(clean[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            decoy = natural_decoy(canvas, self.small, real, fake, decoy)
        decoy = torch.from_numpy(np.array(decoy, np.float32) / 255.0).permute(2, 0, 1)[None].to(cfg.device)
        return Scene(
            clean=clean,
            decoy=in_frame(decoy, valid),
            real=_mask_tensor(real, cfg.device),
            fake=_mask_tensor(fake, cfg.device),
            shards=torch.from_numpy(shards.astype(np.float32))[None].to(cfg.device),
            valid=valid,
        )

    def _paint(self):
        """The change that would turn the photo into its camouflaged version."""
        def image(t):
            return np.rint(t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        def mask(t):
            return t[0, 0].cpu().numpy() > 0.5

        scene = self.scene
        target = camouflage(image(scene.clean), mask(scene.valid), mask(scene.real), mask(scene.fake), self.rng)
        target = torch.from_numpy(np.array(target, np.float32) / 255.0).permute(2, 0, 1)[None]
        return (target.to(self.cfg.device) - scene.clean) * scene.valid

    def _render(self):
        noise = render(self.layers, self.budget, self.cfg.coarse_share, self.cfg.mix, self.chroma, self.coarse_keep, self.blue, self.keeps, self.grids, self.soft)
        if self.tint is not None:
            noise = noise * self.tint  # a change of light keeps the local colour (see Config.shade)
        if self.cfg.high_pass > 0:
            noise = self._within(self._no_broad_shapes(noise, self.cfg.high_pass, self.scene.valid))
        if self.grain_part is not None:
            noise = self._within(noise * (1.0 - self.grain_part) + self._no_broad_shapes(noise, self.cfg.face_grain, self.grain_part))
        if self.up_limit is not None:
            # one-sided: cut what lightens too far, let gradients through so nothing gets stuck
            noise = noise + (torch.minimum(noise, self.up_limit) - noise).detach()
        if self.painted is None:
            return noise
        cap = self.budget * self.cfg.paint
        total = noise + torch.maximum(torch.minimum(self.painted, cap), -cap)
        # Keep inside the limit, but let gradients through so nothing gets stuck.
        return total + (torch.maximum(torch.minimum(total, self.limit), -self.limit) - total).detach()

    @staticmethod
    def _no_broad_shapes(noise, width, where):
        """The noise in `where` (a map, 0..1) without its slow part (see Config.high_pass).
        The slow part is the mean over that place only, so what lies beside it (the
        padding round the photo, hair round a face) does not pull it off at the borders."""
        sigma = 0.1874 * width  # a pattern of that period passes the blur at half strength
        radius = max(1, math.ceil(3 * sigma))
        weight = T.gaussian_blur(where, sigma, radius=radius).clamp(min=1e-6)
        slow = T.gaussian_blur(noise * where, sigma, radius=radius) / weight
        return (noise - slow) * where

    def _within(self, noise):
        """Taking the slow part out can lift a pixel past its allowance: cut that
        off, letting gradients through so nothing gets stuck."""
        return noise + (torch.maximum(torch.minimum(noise, self.limit), -self.limit) - noise).detach()

    def _flow(self):
        """How far each pixel is moved (1 x 2 x canvas x canvas, in pixels)."""
        size = (self.cfg.canvas, self.cfg.canvas)
        total = sum(F.interpolate(t, size=size, mode="bicubic", align_corners=False) for t in self.flow_layers)
        # no pixel moves further than its reach, in any direction (the length of
        # the shift is limited, not each axis by itself); gradients pass as if unlimited
        length = total.pow(2).sum(1, keepdim=True).sqrt().clamp(min=1.0)
        return (total + (total / length - total).detach()) * self.reach

    def _moved(self):
        """The clean photo with the shifts applied (the padding beside it stays out of it)."""
        if not self.flow_layers:
            return self.scene.clean
        nh, nw = self.small
        photo = move(self.scene.clean[..., :nh, :nw], self._flow()[..., :nh, :nw])
        return F.pad(photo, (0, self.cfg.canvas - nw, 0, self.cfg.canvas - nh))

    def shift_size(self) -> dict:
        """How far the photo's detail is moved, in pixels of the working size: the
        average over the photo, over you, and the largest."""
        if not self.flow_layers:
            return {"photo": 0.0, "you": 0.0, "largest": 0.0}
        with torch.no_grad():
            length = self._flow().pow(2).sum(1, keepdim=True).sqrt()
            valid, real = self.scene.valid, self.scene.real * self.scene.valid
            return {
                "photo": float((length * valid).sum() / valid.sum()),
                "you": float((length * real).sum() / real.sum().clamp(min=1.0)),
                "largest": float(length.max()),
            }

    def shifted(self) -> np.ndarray:
        """The photo at its own size with only the shifts applied, no added noise."""
        if not self.flow_layers:
            return self.rgb
        nh, nw = self.small
        full = tuple(self.rgb.shape[:2])
        with torch.no_grad():
            # the shift field is stretched to the photo's size, and so are the shifts
            flow = F.interpolate(self._flow()[..., :nh, :nw], size=full, mode="bicubic", align_corners=False) * (full[0] / nh)
            photo = torch.from_numpy(self.rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.cfg.device)
            out = move(photo, flow)[0].permute(1, 2, 0).cpu().numpy() * 255.0
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def _focus(self):
        """Where the noise may use its whole allowance: on you, in a margin round
        you, and where the decoy is planted. Far from both, a plain wall or sky
        gains little from noise and shows it most, so it keeps only `cfg.focus`
        of the allowance."""
        cfg = self.cfg
        gain = 1.0
        if cfg.focus < 1.0:
            # the whole allowance up to about 6% of the picture beyond your outline,
            # half of the drop at 9%, the low level from about 15%
            near = grow(torch.maximum(self.scene.real, self.scene.fake), 2 * int(cfg.canvas * 0.09) + 1)
            near = T.gaussian_blur(near, cfg.canvas * 0.03, radius=int(cfg.canvas * 0.06)).clamp(0, 1)
            gain = cfg.focus + (1.0 - cfg.focus) * near
        if cfg.band_gain != 1.0:
            # A cut-out model decides along your outline. Taking the noise away from
            # that thin band undid most of its effect on models it never met, though
            # the band held a tenth of the noise; so the band may get more than the rest.
            reach = 2 * max(1, int(cfg.canvas * cfg.band_width)) + 1
            # (the padding beside the photo is not "background": a person cut off by
            # the photo's edge has no outline there)
            band = (grow(self.scene.real, reach) - (1.0 - grow((1.0 - self.scene.real) * self.scene.valid, reach))).clamp(0, 1)
            band = T.gaussian_blur(band, cfg.canvas * 0.004, radius=max(2, int(cfg.canvas * 0.008))).clamp(0, 1)
            if cfg.band_texture > 0:
                # Along a plain outline (an arm against a wall) extra strength shows
                # as a halo and as blocks on the skin; hair against leaves hides it.
                busy = busy_map(self.scene.clean, cfg.lone_edges)
                band = band * ((1.0 - cfg.band_texture) + cfg.band_texture * busy)
            gain = gain * (1.0 + (cfg.band_gain - 1.0) * band * self.scene.valid)
        return gain

    def set_strength(self, strength):
        self.strength = strength
        cfg = self.cfg
        budget = budget_map(self.scene.clean, self.scene.valid, strength, cfg.busy_power, cfg.lone_edges, cfg.dark) * self._focus()
        self.budget = budget.clamp(max=cfg.cap / 255.0)
        if self.weber is not None:  # as light does: less in the dark, more in the bright, never into white
            self.budget = torch.minimum(self.budget * self.weber, self.room)
        # inside the shield the allowance is cfg.skin steps at most, with a soft rim
        self.budget = self._shielded(self.budget)
        if self.seam is not None:
            # along the seams the allowance is at least cfg.seam steps (as light: scaled by brightness too)
            level = min(cfg.seam, cfg.cap) / 255.0 * self.seam
            if self.weber is not None:
                level = torch.minimum(level * self.weber, self.room)
            self.budget = torch.maximum(self.budget, level)
        self.blue = None
        self.limit = self.budget  # per channel: what the saved photo's noise must stay inside
        if self.hair_glow is not None:
            # lightening: the allowance outside the hair, the hair's own brightness share inside it (never more than the allowance)
            self.up_limit = self.budget * (1.0 - self.hair_part) + torch.minimum(self.budget, self.hair_glow) * self.hair_part
        if self.detail is not None or self.floors is not None:
            # one layer alone reaches LAYER_LIMIT of the allowance: its share is set so that this is
            # its floor (`base`) plus `texture` times the photo's own detail of its scale
            count = len(layer_cells(cfg.finest))
            floors = self.floors or [0.0] * count
            details = self.detail or [0.0] * count
            reach = (LAYER_LIMIT * self.budget).clamp(min=1e-9)
            scale = self.scene.valid if self.weber is None else self.weber
            match = cfg.texture if self.shield is None else cfg.texture * (1.0 - (1.0 - cfg.skin_texture) * self.shield)
            self.keeps = [((floors[i] * scale + match * details[i]) / reach).clamp(0.0, 1.0) for i in range(count)]
            # all layers together cannot pass the sum of their shares: that also holds the noise
            # in after it is stretched to the photo's full size (stretching overshoots)
            self.limit = self.budget * (LAYER_LIMIT * sum(self.keeps)).clamp(max=1.0)
        if self.tint is not None:
            self.limit = self.limit * self.tint  # per channel: the noise takes the local colour
        if cfg.blue != 1.0:
            top = (cfg.blue * self.budget).clamp(max=max(min(cfg.cap, 255.0) / 255.0, float(self.budget.max())))
            top = self._shielded(top, dim=False)  # the ceilings hold for blue too (the budget it is built from is already dimmed in dark hair)
            self.blue = torch.where(self.budget > 0, top / self.budget.clamp(min=1e-9), torch.ones_like(top))
            self.limit = torch.cat((self.budget, self.budget, self.budget * self.blue), 1)

    def _shielded(self, room, dim=True):
        """`room` (an allowance map) with the skin shield's ceilings applied: `skin`
        steps inside the shield, or `skin` on the face and `body` on the rest of the
        shield when a face box is given."""
        cfg = self.cfg
        if self.hair_part is not None:
            mine = room if cfg.hair < 0 else room.clamp(max=cfg.hair / 255.0)
            if self.hair_dim is not None and dim:
                mine = mine * self.hair_dim
            room = room * (1.0 - self.hair_part) + mine * self.hair_part
        if self.shield is None or cfg.skin < 0:
            return room
        low = room.clamp(max=cfg.skin / 255.0)
        if self.face_part is None:
            return room * (1.0 - self.shield) + low * self.shield
        rest = self.shield - self.face_part
        return room * (1.0 - self.shield) + low * self.face_part + room.clamp(max=cfg.body / 255.0) * rest

    def _as_shipped(self, delta):
        """Put the noise through the same up-then-down trip the saved photo makes."""
        nh, nw = self.small
        ratio = min(2.0, self.rgb.shape[0] / nh)
        up = (max(1, round(nh * ratio)), max(1, round(nw * ratio)))
        if up == (nh, nw):  # the photo is saved at the size it was worked on
            return delta
        part = _resize(_resize(delta[..., :nh, :nw], up), (nh, nw))
        return F.pad(part, (0, self.cfg.canvas - nw, 0, self.cfg.canvas - nh))

    def _set_objective(self):
        for s in self.surrogates:
            if isinstance(s, Segmenter):
                s.objective = self.cfg.objective

    def _turns(self):
        """Whose turn it is to look at the picture: everyone once, then as many
        turns again handed out by need, so that a model which still finds you gets
        more of the practice than one that is already beaten."""
        count = len(self.surrogates)
        turns = list(range(count))
        if self.cfg.objective == "hide" and count > 1:
            need = np.clip(np.asarray(self.need, dtype=float), 0.03, 1.0)
            turns += [int(i) for i in self.rng.choice(count, size=count, p=need / need.sum())]
        return [turns[int(j)] for j in self.rng.permutation(len(turns))]

    def _face_start(self, i, s):
        """How much of model i's starting score was the face aim, if the look just
        scored had NO face questions (a crop that cut the face off). The yardstick
        for that look must leave it out too, or an untouched model would look half
        beaten. 0 when the face was asked about, or is not practised at all."""
        part, start = getattr(s, "last", None), self.base_parts[i]
        if not part or start is None or part.get("face asked", True):
            return 0.0
        return float(start.get("face", 0.0))

    def _behind(self, i, s):
        """(pointed, finder) as shares of where they started, or None for a model
        that does not keep its aims apart."""
        part = getattr(s, "last", None) if getattr(s, "costly", False) else None
        start = self.base_parts[i]
        if part is None or start is None:
            return None
        gone = self._face_start(i, s)
        return part["pointed"] / max(start["pointed"] - gone, 1e-6), part["finder"] / max(start["finder"], 1e-6)

    def run(self, steps=None, progress=None):
        cfg, rng = self.cfg, self.rng
        steps = cfg.steps if steps is None else steps
        wobbly = [s for s in self.surrogates if hasattr(s, "jitter")]
        for s in wobbly:
            if hasattr(s, "wobble"):
                s.wobble(cfg.jitter)
            else:
                s.jitter = cfg.jitter
        self._set_objective()
        warm = int(cfg.warmup * cfg.steps)
        for step in range(steps):
            warming = len(self.history) < warm
            done = min(1.0, max(0.0, (len(self.history) - warm) / max(1, cfg.steps - warm)))
            longest = cfg.max_chain if not warm else min(cfg.max_chain, 1 + int(done * cfg.max_chain))
            for group in self.opt.param_groups:
                group["lr"] = cfg.lr * (cfg.lr_end + 0.5 * (1.0 - cfg.lr_end) * (1 + math.cos(math.pi * step / steps)))
            noise = self._as_shipped(self._render())
            adv = T.ste_clamp(self._moved() + noise)
            # what the eye is asked about: the added noise alone (a shift of a
            # fraction of a pixel is held small by its own limit, not by this)
            plain_noise = T.ste_clamp(self.scene.clean + noise)
            total_grad = torch.zeros_like(adv)
            calm = torch.zeros_like(adv)  # the pulls toward "cannot be seen"; they act on the noise only
            step_loss = 0.0
            pushed = 0.0  # how hard the models pushed this step (the sum of their votes)

            for n in range(cfg.samples):
                if not self.order:
                    self.order = self._turns()
                i = self.order.pop()
                s = self.surrogates[i]
                names = list(s.branches)
                if warming:  # first learn to fool the plain photo, the automatic way
                    names = [b for b in names if b in ("auto", "app", "features")] or names
                weights = np.array([s.branches[b] for b in names])
                branch = names[int(rng.choice(len(names), p=weights / weights.sum()))]
                # Half the looks are at the untouched photo (a sticker made straight
                # from the gallery), half at an edited one; with one look per step
                # they take turns. `plain_share` sets another split.
                if warming:
                    plain = True
                elif cfg.plain_share is not None:
                    plain = rng.random() < cfg.plain_share
                elif cfg.samples == 1:
                    plain = len(self.history) % 2 == 0
                else:
                    plain = n < cfg.samples // 2
                edits = [] if plain else self.picker.chain(longest)
                # A crop aimed at you must come before anything that moves you: it
                # is told where you are in the unmoved picture.
                edits.sort(key=lambda name: name != "tight_crop")
                if not plain and "upload" not in edits and rng.random() < cfg.travel:
                    # Other people mostly meet the picture after an app has resized and
                    # recompressed it, so most edited looks go through that as well,
                    # and most of those through nothing else.
                    # (One other edit at most, from the first step on: the slow build-up
                    # of chain length is for looks that do not travel.)
                    rest = [] if rng.random() < cfg.alone else edits[:1]
                    edits = ["upload"] + rest if rng.random() < 0.5 else rest + ["upload"]
                self.looks.append("+".join(edits) or "plain")
                chain = list(edits)
                if cfg.views and not plain and rng.random() < cfg.view_share:
                    chain.append(cfg.views[int(rng.integers(len(cfg.views)))])
                params = [
                    torch.from_numpy(rng.random(T.P_LEN).astype(np.float32)).to(cfg.device)
                    for _ in chain
                ]
                leaf = adv.detach()
                if cfg.counter > 0 and self.against is not None and not warming:
                    leaf = (leaf + cfg.counter * self.budget * self.against * self.scene.valid).clamp(0.0, 1.0)
                leaf = leaf.requires_grad_(True)
                seen = _apply(chain, params, leaf, self.extent, self.box)
                scene, encoded = self.scene, self.encoded[i]
                moves = [(c, p) for c, p in zip(chain, params) if c in T.GEOMETRIC]
                if moves:  # keep the targets lined up with the moved picture
                    with torch.no_grad():
                        moved, ps = zip(*moves)
                        scene = scene.map(lambda t: _apply(moved, ps, t, self.extent, self.box))
                        # re-reading two more pictures is too slow for big models; one more
                        # (the photo with you painted out) is read when the picture aim asks for it
                        if getattr(s, "picture_on_you", False):
                            # the look keeps its whole frame (in_frame, below), so the
                            # target must too: an exactly black bar would be read as
                            # padding and cut off, and the two would no longer match
                            encoded = s.encode(replace(scene, decoy=in_frame(scene.decoy, self.scene.valid)))
                        else:
                            encoded = None if getattr(s, "costly", False) else s.encode(scene)
                # Edits smear into the canvas padding; a real picture has none. A
                # moved picture keeps its whole frame, as a real one would: the bars
                # a shrink or a turn leaves are part of the picture, not padding.
                seen = in_frame(seen, self.scene.valid)
                twinned = getattr(s, "decay", 1.0) < 1.0
                if twinned:
                    # the decay trick compares each look with the same look at the
                    # photo without noise (see RealSam.tricks)
                    with torch.no_grad():
                        s.clean_look = in_frame(
                            _apply(chain, params, self.scene.clean, self.extent, self.box), self.scene.valid
                        )
                    same_questions = copy.deepcopy(rng)
                try:
                    loss = s.loss(seen, scene, encoded, rng, cfg.push, branch)
                    (grad,) = torch.autograd.grad(loss, leaf)
                finally:
                    if twinned:
                        s.clean_look = None
                # Every model and edit gets an equal vote, however loud its gradient.
                value = float(loss.detach())
                if twinned:
                    # That pass showed the model only a fraction of what the noise does,
                    # so its numbers say little about how the model is really doing.
                    # Whose turn it is, how much each vote counts, which edits hurt
                    # most and the progress shown all go by a plain reading instead:
                    # the same look, the same questions, no trick. One more pass
                    # through the model, without the costly way back.
                    with torch.no_grad():
                        value = float(s.loss(seen.detach(), scene, encoded, same_questions, cfg.push, branch))
                    s._seen = None
                # compare like with like: a moved picture is scored without the
                # "inner picture" part, so its yardstick must leave that out too
                yard = self.base if encoded is not None else self.base_bare
                if cfg.objective == "hide":  # but one that is already beaten gets less
                    relative = value / max(yard[i][branch] - self._face_start(i, s), 1.0)
                    behind = self._behind(i, s)
                    if behind is not None:
                        # The sum hides a pointing aim that is still losing behind a
                        # finder that is long beaten, so go by the aim furthest behind.
                        relative = max(behind)
                    self.need[i] += 0.3 * (min(1.0, relative if behind is None else behind[0]) - self.need[i])
                    vote = min(1.0, max(0.1, relative))
                else:
                    relative = value / (yard[i][branch] + 1e-12)
                    vote = 1.0
                # (the average is over the photo's own pixels: the padding beside it
                # has no gradient, and counting it would make the push, and with it
                # the balance against the pulls below, depend on the photo's shape)
                inside = self.scene.valid.sum() * grad.shape[1]
                total_grad += vote * grad / ((grad.abs() * self.scene.valid).sum() / inside + 1e-12)
                pushed += vote
                self.picker.report(edits, relative)
                step_loss += relative / cfg.samples

            # Smoothing the gradient makes the noise work on models it never saw.
            if cfg.smooth_sigma > 0:
                radius = max(2, int(2 * cfg.smooth_sigma + 1))
                total_grad = 0.5 * total_grad + 0.5 * T.gaussian_blur(total_grad, cfg.smooth_sigma, radius=radius)
            if cfg.counter > 0:  # the way back to you, as the AI just asked sees it: at most 1 per pixel
                inside = self.scene.valid.sum() * total_grad.shape[1]
                self.against = (total_grad / ((total_grad.abs() * self.scene.valid).sum() / inside + 1e-12)).clamp(-1.0, 1.0)
            if self.threshold is not None:
                # A steady pull toward "the eye cannot see it": every pixel's change
                # is measured against what the eye notices there, and pushed back in
                # proportion. Where the models' pull is strong and steady the noise
                # stays; where it is weak (most of a plain wall, most of your skin)
                # the noise fades out by itself. The pull is tied to how hard the
                # models push, so a beaten model (small vote) does not let the noise
                # melt away again.
                with torch.no_grad():
                    shown = T.luma(plain_noise - self.scene.clean) * 255.0 / self.threshold
                    bands = T.gaussian_blur(T.gaussian_blur(shown, 3.0, radius=9), 3.0, radius=9)
                    back = (shown + cfg.soften_bands * bands) * (self.typical / self.threshold)
                    calm = calm + cfg.soften * pushed * back * self.strict * self.scene.valid
            if self.eye is not None:
                # The same idea with a real model of the eye (brightness, colour,
                # pattern size, what the surroundings hide): see cloak/eye.py.
                nh, nw = self.small
                pull = self.eye.pull(plain_noise[..., :nh, :nw], cfg.eye_wall)
                calm = calm + cfg.eye * pushed * F.pad(pull, (0, cfg.canvas - nw, 0, cfg.canvas - nh)) * self.strict
            self.opt.zero_grad()
            if self.flow_layers:
                adv.backward(total_grad / cfg.samples, inputs=self.layers + self.flow_layers, retain_graph=True)
                plain_noise.backward(calm / cfg.samples, inputs=self.layers)
            else:  # no shifts: the picture is the photo plus the noise, so both go the same way
                adv.backward((total_grad + calm) / cfg.samples)
            self.opt.step()
            with torch.no_grad():
                if cfg.mix == "clip":
                    for layer in self.layers:
                        layer.clamp_(-LAYER_LIMIT, LAYER_LIMIT)
                # (always: nothing else stops a shift grid from running far past its
                # limit, after which it could not come back for many steps)
                for layer in self.flow_layers:
                    layer.clamp_(-LAYER_LIMIT, LAYER_LIMIT)
            self.history.append(step_loss)
            if progress:
                progress(step + 1, steps, step_loss)
        for s in wobbly:
            s.jitter = 0.0

    def noise(self) -> torch.Tensor:
        with torch.no_grad():
            return self._render()

    def image(self) -> np.ndarray:
        lift = None if self.up_limit is None else (self.budget, self.hair_part, self.cfg.hair_lift)
        return from_canvas(self.noise(), self.small, self.shifted(), self.limit, lift)

    def report(self):
        return {
            "steps": len(self.history),
            "strength": self.strength,
            "crowded": self.crowded,
            "relative_loss": self.history,
            "hardest_edits": dict(zip(self.picker.names, self.picker.score.round(3).tolist())),
        }


def cloak_image(rgb, surrogates, cfg: Config | None = None, seed=None, progress=None):
    """One pass. Return (protected uint8 image at full size, report dict)."""
    cloaker = Cloaker(rgb, surrogates, cfg, seed)
    cloaker.run(progress=progress)
    return cloaker.image(), cloaker.report()
