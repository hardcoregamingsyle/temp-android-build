"""Test against real, published cut-out models.

The noise practises on some of the models (--team; by default two fast ones) and
on the small "find the main thing" model that places an app's clicks. It is then
judged by all four. The ones it never practised on are the honest score; when
--team names all four there is no such score, and the summary says so.

A "try" is one way of asking one model for a sticker of you:
  button         the app's own way: the finder picks the main thing, five clicks
                 are put on it, and the cut-out model cuts. There is only one
                 finder and the noise practised on it, so this is never a clean
                 held-out score.
  clicks on you  five clicks placed on you, as if the app's finder was not fooled
                 (three different sets of clicks)
  tap            one tap on you (five different taps)
  box            a box drawn round you (the exact one and two sloppy ones)
"You" means what at least half of the four models cut out of the unprotected
photo. Only tries where the unprotected photo gave you are counted.

    .venv\\Scripts\\python.exe tests\\run_real.py --level subtle
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloak.engine import Cloaker, Config, to_canvas  # noqa: E402
from cloak.real.base import CODE  # noqa: E402
from cloak.real.efficient_sam import EfficientSam  # noqa: E402
from cloak.real.efficientvit_sam import EfficientVitSam  # noqa: E402
from cloak.real.judges import FAR, META, Sam2BasePlus, SamVitB  # noqa: E402
from cloak.real.mobile_sam import MobileSam  # noqa: E402
from cloak.real.sam2_tiny import Sam2Tiny  # noqa: E402
from cloak.real.squeeze_sam import SqueezeSam  # noqa: E402
from cloak.real.u2netp import Finder  # noqa: E402
from cloak.removers import CHECKS, EXAM  # noqa: E402
from cloak.verify import edit, predict, predict_every, verdict  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
SAMPLES = CODE / "U-2-Net" / "test_data" / "test_human_images"
PHOTOS = [
    "julia+trotti_17.jpg",
    "photo-1552374196-c4e7ffc6e126.jpeg",
    "f2dc6965e31f7ff0bb54618d53437006.jpg",
    "olympic-athletes-need-to-know-2018-winter-1.jpg",
    "480112-637286191695715805-16x9.jpg",
    "19035828_web1__12294096_web1_180615-PNR-newmayorchallenge.jpg",
    "images.jpeg",  # this one and the next are tiny (275 x 183)
    "download.jpeg",
]
# numbers 9 and up: photos no recipe was tuned on, only there for the last check of the tool (ci/get_fresh.py on GitHub)
PHOTOS += sorted(file.name for file in SAMPLES.glob("fresh_*.jpg"))
MODELS = {"mobilesam": MobileSam, "efficientvit": EfficientVitSam, "sam2": Sam2Tiny, "efficientsam": EfficientSam}
REFEREES = list(MODELS)  # where these four agree on the unprotected photo is what counts as "you"
if SqueezeSam.available():  # the Instagram-style model, only once its weights file is in models/weights
    MODELS["squeezesam"] = SqueezeSam
for _bigger in (SamVitB, Sam2BasePlus):  # two bigger relatives, only once their weights files are there
    if _bigger.available():
        MODELS[_bigger.name] = _bigger
EXTRA = {cls.name: cls for cls in (*FAR, *META) if cls.name not in MODELS}  # judges of the two panels in rejudge.py; practised on only when a run names them (with_extra)
TEAM = ["mobilesam", "efficientvit"]  # practised on (--team changes it); the rest are never touched
# How the photo travels before the sticker is made. These use real image software
# (Pillow, OpenCV), not the maths the noise practised on.
EDITS = ["nothing", "app upload", "jpeg 70", "jpeg 50", "half size", "screenshot", "webp 60", "heavy denoise", "art smoothing", "caption"]
# What the noise did NOT practise on. (It practised on app uploads, JPEG, resizing,
# screenshots, blur, grain, colour filters, crops and two simple smoothers.)
NEW_TRAVEL = {
    "webp 60": "a file format never practised",
    "heavy denoise": "a denoiser never practised",
    "art smoothing": "a smoothing filter never practised",
    "caption": "text stuck over the photo: never practised",
}
BATTERY = {**CHECKS, **EXAM}
MODES = ("button", "clicks on you", "tap", "box")
# Someone points at you. No finder is involved, so for a never-practised model
# these are scores of something the noise truly never met. "button" is not: its
# clicks are placed by the one finder there is, which the noise practised on.
POINTED = ("clicks on you", "tap", "box")
NAMED = {"button": "button (practised finder)", "clicks on you": "clicks on you", "tap": "tap", "box": "box"}
TEST_SIZE = 1024
DEVICE = "cpu"  # --device changes it: "cuda:0" / "cuda:1" on a graphics card


def kept(rows):
    """How many tries did NOT end with you (or the whole photo) as the sticker."""
    return sum(r[3] not in ("got you", "whole photo") for r in rows)


def with_extra(names):
    """Adds those of `names` to MODELS that are otherwise only judges, if their weights are here."""
    for name in names:
        if name in EXTRA and EXTRA[name].available():
            MODELS[name] = EXTRA[name]


def load_photo(path, longest=1024):
    # phone cameras store "turn me upright" as a note instead of turning the pixels
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    size, least = max(img.size), min(longest, TEST_SIZE)
    # a photo smaller than the working size is enlarged to it first, as the app does (protect_photo.ENLARGE_TO)
    scale = least / size if size < least else min(1.0, longest / size)
    return np.array(img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS))


def inner_point(mask):
    """The pixel deepest inside the mask, as a fraction of the canvas."""
    depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(depth.argmax()), depth.shape)
    return (x + 0.5) / mask.shape[1], (y + 0.5) / mask.shape[0]


def app_clicks(blob):
    """Five clicks on the biggest blob: its middle and one in each quarter."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blob.astype(np.uint8))
    if count <= 1:
        return []
    main = labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    ys, xs = np.nonzero(main)
    cx, cy = xs.mean(), ys.mean()
    clicks = [inner_point(main)]
    for right in (False, True):
        for low in (False, True):
            part = ((xs >= cx) == right) & ((ys >= cy) == low)
            if part.sum() > 20:
                quarter = np.zeros_like(main)
                quarter[ys[part], xs[part]] = True
                clicks.append(inner_point(quarter))
    return clicks


def box_of(mask):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


def cutouts(sam, finder, x, real, valid):
    """What comes out each way: {mode: mask or None}."""
    clicks = app_clicks(predict(finder, x) & valid)
    out = {"button": predict(sam, x, clicks) if clicks else None}
    if real is not None and real.any():
        out["clicks on you"] = predict(sam, x, app_clicks(real))
        out["tap"] = predict(sam, x, [inner_point(real)])
        out["box"] = predict(sam, x, None, box_of(real))
    return out


def consensus(img, sams, finder):
    """Where 'you' are: what at least half of these models cut out. None if nothing."""
    x, valid_t, (nh, nw) = to_canvas(img, TEST_SIZE, DEVICE)
    valid = valid_t[0, 0].cpu().numpy() > 0.5
    clicks = app_clicks(predict(finder, x) & valid)
    if not clicks:
        return None
    votes = sum((predict(s, x, clicks) & valid).astype(int) for s in sams)
    small = (votes * 2 >= len(sams))[:nh, :nw]
    return np.array(Image.fromarray(small).resize(img.shape[1::-1], Image.NEAREST), dtype=bool)


def parts_map_of(photo, img, you):
    """Where the parts map of sample photo N is kept (1 = face, 2 = bare skin, ...): a map that is there
    already is used, else the body-parts model makes one."""
    path = PROJECT / "results" / "real" / f"_zones_photo{photo}.png"
    if not path.exists():
        from cloak import bodyparts

        if not bodyparts.available():
            raise SystemExit(f"photo {photo} has no parts map, and the body-parts model is not here to make one")
        bodyparts.save_map(img, you, path)
    return path


def pointing(real, seed=77):
    """The ways of pointing at you that are judged: {mode: [(clicks, box), ...]}.

    The same outline and seed give the same questions, so the unprotected and the
    protected photo are asked exactly alike.
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(real)
    h, w = real.shape

    def somewhere(count):
        pick = rng.choice(len(ys), size=min(count, len(ys)), replace=False)
        return [((xs[i] + 0.5) / w, (ys[i] + 0.5) / h) for i in pick]

    exact = box_of(real)
    dx, dy = (exact[2] - exact[0]) * 0.08, (exact[3] - exact[1]) * 0.08

    def sloppy():
        return tuple(min(1.0, max(0.0, v + float(rng.uniform(-d, d)))) for v, d in zip(exact, (dx, dy, dx, dy)))

    return {
        "clicks on you": [(app_clicks(real), None)] + [(somewhere(5), None) for _ in range(2)],
        "tap": [([inner_point(real)], None)] + [(somewhere(1), None) for _ in range(4)],
        "box": [(None, exact)] + [(None, sloppy()) for _ in range(2)],
    }


def of_you(mask, real, valid):
    """Share of you that is inside this cut-out."""
    return 0.0 if mask is None else float((mask & real & valid).sum() / max(1, real.sum()))


def judge(picture, ref, sams, finder):
    """Every try on one picture: [travel, model, mode, verdict, share of you in the
    sticker, the same for the worst of the model's candidate cut-outs]."""
    rows = []
    for name in EDITS:
        x, real, _, valid = edit(picture, name, BATTERY[name], ref, None, TEST_SIZE, DEVICE)
        clicks = app_clicks(predict(finder, x) & valid)  # the finder's answer is the same for every model
        asks = pointing(real) if real.any() else {}
        for model, sam in sams.items():
            mask = predict(sam, x, clicks) if clicks else None
            left = of_you(mask, real, valid)
            worst = max((of_you(m, real, valid) for m in predict_every(sam, x, clicks)), default=left) if clicks else left
            rows.append([name, model, "button", "nothing" if mask is None else verdict(mask, real, valid), left, worst])
            for mode, questions in asks.items():
                for points, box in questions:
                    mask = predict(sam, x, points, box)
                    worst = max(of_you(m, real, valid) for m in predict_every(sam, x, points, box))
                    rows.append([name, model, mode, verdict(mask, real, valid), of_you(mask, real, valid), worst])
    return rows


def likeness(a, b):
    """How alike two pictures look: PSNR in dB (higher = closer) and SSIM (1 = identical)."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)

    def grey(im):
        t = torch.from_numpy(im.astype(np.float64)).permute(2, 0, 1)[None]
        return 0.299 * t[:, :1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:]

    x, y = grey(a), grey(b)
    mean = lambda t: F.avg_pool2d(t, 8, 4)  # noqa: E731
    mx, my = mean(x), mean(y)
    vx, vy, cov = mean(x * x) - mx**2, mean(y * y) - my**2, mean(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return float(10 * np.log10(255**2 / max(mse, 1e-9))), float(ssim.mean())


def sticker(picture, sam, finder, ref):
    """Three cut-outs of one picture: the app's button, five clicks on you, a box round you."""
    x, valid_t, (nh, nw) = to_canvas(picture, TEST_SIZE, DEVICE)
    valid = valid_t[0, 0].cpu().numpy() > 0.5
    real = to_canvas(np.repeat((ref * 255).astype(np.uint8)[..., None], 3, axis=2), TEST_SIZE)[0][0, 0].numpy() > 0.5
    made = cutouts(sam, finder, x, real, valid)
    h, w = picture.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.repeat(np.where(((yy // 24 + xx // 24) % 2)[..., None] == 0, 205, 165).astype(np.uint8), 3, axis=2)
    tiles = []
    for mode in ("button", "clicks on you", "box"):
        mask = made.get(mode)
        if mask is None:
            tiles.append(board)
            continue
        mask = np.array(Image.fromarray(mask[:nh, :nw]).resize((w, h), Image.NEAREST), dtype=bool)
        tiles.append(np.where(mask[..., None], picture, board))
    return tiles


def labelled(rows, path, height=380, header=()):
    """rows: list of rows, each a list of (title, picture). header: lines of text on top."""
    strips = []
    for row in rows:
        parts = []
        for title, tile in row:
            im = Image.fromarray(tile)
            im = im.resize((round(im.width * height / im.height), height), Image.LANCZOS)
            room = int(ImageDraw.Draw(im).textlength(title)) + 12  # a narrow photo still gets its whole title
            framed = Image.new("RGB", (max(im.width, room), height + 26), "white")
            framed.paste(im, (0, 26))
            ImageDraw.Draw(framed).text((6, 7), title, fill="black")
            parts.append(framed)
        strip = Image.new("RGB", (sum(p.width for p in parts) + 8 * (len(parts) - 1), height + 26), "white")
        at = 0
        for p in parts:
            strip.paste(p, (at, 0))
            at += p.width + 8
        strips.append(strip)
    width = max(s.width for s in strips)
    lines = [part for text in header for part in textwrap.wrap(text, max(20, width // 6 - 2))]
    top = 16 * len(lines) + (10 if lines else 0)
    sheet = Image.new("RGB", (width, top + sum(s.height for s in strips) + 8 * (len(strips) - 1)), "white")
    for n, text in enumerate(lines):
        ImageDraw.Draw(sheet).text((6, 5 + 16 * n), text, fill="black")
    at = top
    for s in strips:
        sheet.paste(s, (0, at))
        at += s.height + 8
    sheet.save(path, quality=92)


def tries(records, models, modes, edits=None):
    return [x for r in records for x in r["rows"] if x[1] in models and x[2] in modes and (edits is None or x[0] in edits)]


def tally(rows):
    """One score line: counts first, then how much of you is in the sticker."""
    if not rows:
        return "n/a (no tries)"
    count = {k: sum(x[3] == k for x in rows) for k in ("fooled", "nothing", "got you", "whole photo")}
    return (
        f"kept you out in {count['fooled'] + count['nothing']} of {len(rows)} tries "
        f"({count['fooled']} gave something else, {count['nothing']} gave nothing; {count['got you']} still got you, "
        f"{count['whole photo']} took the whole photo); of you in the sticker: {100 * np.mean([x[6] for x in rows]):.0f}% before "
        f"-> {100 * np.mean([x[4] for x in rows]):.0f}% now, worst try {100 * max(x[5] for x in rows):.0f}%"
    )


def pair(rows):
    """Share of you in the sticker, before -> now, with the number of tries."""
    if not rows:
        return "n/a"
    return f"{100 * np.mean([x[6] for x in rows]):.0f}% -> {100 * np.mean([x[4] for x in rows]):.0f}% (n={len(rows)})"


def most_of_you(rows, models):
    """The model that still returns the most of you when pointed at."""
    def left(m):
        values = [x[4] for x in rows if x[1] == m and x[2] in POINTED]
        return float(np.mean(values)) if values else -1.0

    return max(models, key=left)


def summary(records, level, say=print):
    unseen = [m for m in MODELS if m not in TEAM]
    say(f"\n=== level {level}, {len(records)} photo(s): " + ", ".join(r["file"][:24] for r in records) + " ===")
    say("  A try = one way of asking one AI for a sticker of you. Only tries where the unprotected photo gave you count.")
    say('  "still got you" = over 15% of you is in the sticker, or over 3% and the sticker is mostly you.')
    say('  "gave nothing" = no sticker to speak of came out (under 1% of the photo). That counts as kept out here, but an app may then offer the whole photo.')
    say('  "worst try" also looks at the cut-outs an AI rated second and third, which a second tap can reach.')
    say("  The sticker button's clicks are placed by the one finder there is, and the noise practised on it. So a button score is never a held-out score, whichever AI then does the cutting.")
    if any(r.get("tuned") for r in records):
        say("  NOTE: " + ", ".join(r["file"][:24] for r in records if r.get("tuned")) + " is the photo the settings were tuned on, so its scores flatter the method.")
    if not unseen:
        say("  HELD-OUT (AIs the noise never practised on): NONE in this run. Every AI here was practised on, so every score below is a practised score.")
    for label, group in (("HELD-OUT, never practised on", unseen), ("PRACTISED ON", TEAM)):
        if not group:
            continue
        say(f"  {label}: {', '.join(group)}")
        say(f"    pointed at you, all ways: {tally(tries(records, group, POINTED))}")
        for mode in POINTED:
            say(f"      {mode:14s}: {tally(tries(records, group, (mode,)))}")
        say(f"    sticker button (practised finder): {tally(tries(records, group, ('button',)))}")
    say("  Share of you in the sticker, before -> now, by how the photo travelled before the sticker was made:")
    for label, group in (("held-out", unseen), ("practised", TEAM)):
        for name in EDITS if group else ():
            cells = ", ".join(f"{NAMED[mode]} {pair(tries(records, group, (mode,), [name]))}" for mode in MODES)
            say(f"    {label:9s} after {name:13s}: {cells}" + (f"   <- {NEW_TRAVEL[name]}" if name in NEW_TRAVEL else ""))
    say("  Per AI, all travels together:")
    for m in MODELS:
        cells = ", ".join(f"{NAMED[mode]} {pair(tries(records, [m], (mode,)))}" for mode in MODES)
        say(f"    {m:13s} ({'practised' if m in TEAM else 'HELD-OUT'}): {cells}")
    say(f"  looks: PSNR {np.mean([r['psnr'] for r in records]):.1f} dB, SSIM {np.mean([r['ssim'] for r in records]):.3f}, "
        f"average change {np.mean([r['change'] for r in records]):.1f} of 255")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="subtle")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--feature-weight", type=float, default=1.0)
    ap.add_argument("--picture-on-you", action="store_true", help="the picture aim counts only the cells of the inner picture that lie on you, against the photo with you painted out, also on moved looks")
    ap.add_argument("--grey", action="store_true", help="fine noise changes brightness only, not colour")
    ap.add_argument("--tag", default="", help="extra name for the output folder")
    ap.add_argument("--team", default=",".join(TEAM), help="models to practise on; the others only judge")
    ap.add_argument("--canvas", type=int, default=512, help="size the noise is made at")
    ap.add_argument("--first", type=int, default=0, help="skip this many photos")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help='"cpu", or one graphics card: "cuda:0", "cuda:1"')
    ap.add_argument("--warmup", type=float, default=0.3, help="share of the steps spent on the unedited photo first")
    ap.add_argument("--plain-share", type=float, default=None, help="after that: share of looks at the unedited photo (default: half)")
    ap.add_argument("--travel", type=float, default=0.0, help="share of the edited looks that pass through an app upload")
    ap.add_argument("--chroma", type=float, default=1.0, help="share of the noise's colour that is kept (the rest becomes brightness)")
    ap.add_argument("--pna", action="store_true", help='"pay no attention" gradients on the practised models (a carry-over trick)')
    ap.add_argument("--focus", type=float, default=1.0, help="share of the noise allowance kept far from you and the decoy (1 = same everywhere)")
    ap.add_argument("--decay", type=float, default=1.0, help="carry-over trick ILPD: share of the noise's early effect the rest of each model is shown (0.1; 1 = off)")
    ap.add_argument("--skip", type=float, default=1.0, help="carry-over trick SGM: share of the pull passed back through side branches (0.5; 1 = off)")
    ap.add_argument("--smooth", type=float, default=1.0, help="how far (in pixels) the wanted change is blurred each step (0 = not at all)")
    ap.add_argument("--views", default="", help='extra practice-only views, e.g. "spectrum,local_crop"')
    ap.add_argument("--view-share", type=float, default=0.5, help="share of the edited looks that get one of those views")
    ap.add_argument("--busy", type=float, default=1.0, help="above 1: the big allowance only where the photo is really busy")
    ap.add_argument("--blotch", type=float, default=1.0, help="share of the allowance the coarse noise (soft bands) may use where the photo is smooth (0 = none)")
    ap.add_argument("--edges", type=float, default=1.0, help="how busy a lone sharp edge counts (0 = not at all: no halos on plain outlines)")
    ap.add_argument("--dark", type=float, default=0.0, help="how much a very dark area counts as a hiding place")
    ap.add_argument("--band", type=float, default=1.0, help="times the allowance in a thin band along your outline")
    ap.add_argument("--band-texture", type=float, default=0.0, help="1 = that extra allowance only where the photo is busy")
    ap.add_argument("--cap", type=float, default=255.0, help="no pixel moves more than this many steps")
    ap.add_argument("--soften", type=float, default=0.0, help="pull toward noise the eye cannot see (0 = off)")
    ap.add_argument("--yardstick", default="hides", choices=("hides", "classic"), help="which visibility map that pull uses")
    ap.add_argument("--person", type=float, default=1.0, help="that pull is this many times stronger on the person")
    ap.add_argument("--eye", type=float, default=0.0, help="eye model in the loop: how hard it pulls (1 = calibrated; 0 = off)")
    ap.add_argument("--wall", type=float, default=0.5, help="past this visibility (1 = just noticed) that pull grows much faster")
    ap.add_argument("--blue", type=float, default=1.0, help="the blue channel's allowance, times the others'")
    ap.add_argument("--settle", type=float, default=0.3, help="share of the step size left at the end (lower = the noise settles)")
    ap.add_argument("--shift", type=float, default=0.0, help="tiny shifts of the photo's own detail: the furthest a pixel moves, in pixels of a photo 1024 long (0 = off)")
    ap.add_argument("--lone", type=float, default=1.0, help="share of that shift allowed on a lone sharp edge")
    ap.add_argument("--skin", type=float, default=-1.0, help="skin shield: the most the noise may change your skin, in 0..255 steps (0 = untouched; below 0 = no shield)")
    ap.add_argument("--skin-shift", type=float, default=0.3, help="share of the shift allowed inside the skin shield")
    ap.add_argument("--organic", type=float, default=0.0, help="noise layers read through turned, softly bent grids: how far the bend goes, in cells (0 = square grids)")
    ap.add_argument("--base", default="", help="what each noise layer may do on a plain surface: 0..255 steps, one number per layer from coarse to fine, e.g. 5,5,5,2,2,2,5 (blotch and blue then do nothing)")
    ap.add_argument("--skin-texture", type=float, default=1.0, help="share of the texture match allowed on shielded skin (0 = no fine noise on skin at all)")
    ap.add_argument("--zones", default="", help="a parts map of the photo (tests/parts.py): the shield is then exactly face + bare skin (--skin for the face, --body for the bare skin)")
    ap.add_argument("--face", default="", help="left,top,right,bottom of the face as shares of the photo (used with --body)")
    ap.add_argument("--body", type=float, default=-1.0, help="with --face: the most the noise may change the shielded parts outside the face box, in 0..255 steps (--skin then holds for the face alone); below 0 = one limit for the whole shield")
    ap.add_argument("--seam", type=float, default=0.0, help="least allowance (0..255 steps) along the seams between shielded skin and hair or clothes (0 = off)")
    ap.add_argument("--cloud", type=float, default=0.0, help="grid-free noise layers: blur, in layer values (1 is right; 0 = square cells)")
    ap.add_argument("--shade", type=float, default=0.0, help="1 = the noise scales with the photo's local brightness and keeps its local colour, as a change of light does")
    ap.add_argument("--texture", type=float, default=0.0, help="each noise layer at most this many times the photo's own detail of its scale (0 = off)")
    ap.add_argument("--clicks", default="random", choices=("random", "app"), help="also practise clicks placed the way an app places them")
    ap.add_argument("--photos", default=None, help="folder with your own pictures instead of the samples")
    ap.add_argument("--out", default=str(PROJECT / "results" / "real"))
    args = ap.parse_args()
    global DEVICE
    DEVICE = args.device
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    t0 = time.time()

    out = Path(args.out) / (args.level + args.tag)
    out.mkdir(parents=True, exist_ok=True)
    if args.photos:
        files = sorted(p for p in Path(args.photos).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    else:
        files = [SAMPLES / n for n in PHOTOS]
    files = files[args.first : args.first + args.count]
    TEAM[:] = [n for n in args.team.split(",") if n]
    if not TEAM or any(n not in MODELS for n in TEAM):
        raise SystemExit(f"--team must name some of {list(MODELS)}")

    finder = Finder().to(DEVICE)
    sams = {name: cls(finder=finder).to(DEVICE) for name, cls in MODELS.items()}
    if args.picture_on_you and args.feature_weight <= 0:
        raise SystemExit("--picture-on-you does nothing with --feature-weight 0")
    for s in sams.values():
        s.feature_weight = args.feature_weight
        s.picture_on_you = bool(args.picture_on_you)
    team = [sams[n] for n in TEAM]
    for s in team:
        s.middle_clicks = args.clicks == "app"
    if args.pna:
        print(f"pay-no-attention gradients on {sum(s.pay_no_attention(True) for s in team)} attention layers", flush=True)
    if args.decay < 1.0 or args.skip < 1.0:
        used = {s.name: s.tricks(decay=args.decay, skip=args.skip) for s in team}
        print("carry-over tricks: " + "; ".join(
            f"{name}: early-layer decay {'%.2f' % args.decay if on else 'not wired in'}, {n} side branches at {args.skip:.2f}"
            for name, (on, n) in used.items()), flush=True)
    print(f"models loaded in {time.time() - t0:.0f}s, running on {DEVICE}", flush=True)

    records = []
    batch = f"_from_photo{args.first + 1}" if args.first else ""  # so a later batch does not replace an earlier one
    for i, path in enumerate(files):
        start = time.time()
        img = load_photo(path)
        ref = consensus(img, [sams[n] for n in REFEREES], finder)  # for judging
        # all the noise maker is allowed to know
        seen_you = ref if all(n in TEAM for n in REFEREES) else consensus(img, team, finder)
        if ref is None or not ref.any() or seen_you is None or not seen_you.any():
            print(f"photo {args.first + i + 1}: no main subject found; skipped", flush=True)
            continue
        base = judge(img, ref, sams, finder)
        cfg = Config(
            canvas=args.canvas, strength=args.level, steps=args.steps, samples=args.samples, max_chain=2,
            mix="clip", fine_colour=not args.grey, objective="hide", warmup=args.warmup, decoy="natural",
            plain_share=args.plain_share, travel=args.travel, device=DEVICE,
            views=tuple(v for v in args.views.split(",") if v), view_share=args.view_share, chroma=args.chroma, focus=args.focus,
            smooth_sigma=args.smooth, busy_power=args.busy, blotch=args.blotch, lone_edges=args.edges, dark=args.dark,
            band_gain=args.band, band_texture=args.band_texture, cap=args.cap, soften=args.soften,
            soften_yardstick=args.yardstick, soften_person=args.person, eye=args.eye, eye_wall=args.wall, blue=args.blue, lr_end=args.settle, shift=args.shift, shift_lone=args.lone, skin=args.skin, skin_shift=args.skin_shift, texture=args.texture, organic=args.organic, shade=args.shade, skin_texture=args.skin_texture, cloud=args.cloud, seam=args.seam, face=tuple(float(v) for v in args.face.split(",")) if args.face else None, body=args.body, zones=args.zones, base=tuple(float(v) for v in args.base.split(",")) if args.base else (),
            edits=("jpeg", "resize", "geometry", "blur", "noise", "color", "screenshot", "median", "smooth"),
        )
        cloaker = Cloaker(img, team, cfg, seed=900 + i, real_mask=seen_you)
        if i == 0:
            decoy = np.rint(cloaker.scene.decoy[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(decoy).save(out / "made_up_scene.png")

        print("    before any noise: " + "; ".join(f"{s.name} {b['all']:.2f}" for s, b in zip(team, cloaker.base_bare)), flush=True)

        def progress(step, total, loss, start=start):
            if step % 10 == 0:
                parts = "; ".join(f"{s.name} " + " ".join(f"{k} {v:.2f}" for k, v in s.last.items()) for s in team)
                need = " ".join(f"{v:.2f}" for v in cloaker.need)
                print(f"    step {step}/{total}, {time.time() - start:.0f}s  {parts}; still to do (1 = untouched): {need}", flush=True)

        cloaker.run(progress=progress)
        picture = cloaker.image()
        Image.fromarray(picture).save(out / f"photo{args.first + i + 1}_protected.png")
        rows = judge(picture, ref, sams, finder)
        psnr, ssim = likeness(img, picture)
        record = {
            "photo": args.first + i, "file": path.name, "change": float(np.abs(picture.astype(int) - img.astype(int)).mean()),
            "psnr": psnr, "ssim": ssim, "tuned": not args.photos and args.first + i == 0, "settings": vars(args),
            # [travel, model, mode, verdict, of you in the sticker, worst candidate, of you before protection]
            "rows": [[*r, b[4]] for r, b in zip(rows, base) if b[3] == "got you"],
        }
        records.append(record)
        (out / f"results{batch}.json").write_text(json.dumps(records))
        rows = record["rows"]
        # The pictures show the AI that still gets the most of you: one the noise
        # never practised on if there is one, and the sheet says which it is.
        fresh = [m for m in MODELS if m not in TEAM]
        shown = most_of_you(rows, fresh or TEAM)
        before, after = sticker(img, sams[shown], finder, ref), sticker(picture, sams[shown], finder, ref)
        travelled = EXAM["app upload"](picture)  # what other people get to see
        later = sticker(travelled, sams[shown], finder, ref)
        titles = ("sticker button gives", "five clicks on you give", "a box round you gives")
        labelled(
            [
                [("YOUR PHOTO", img), *zip(titles, before)],
                [("PROTECTED (what you would post)", picture), *zip(titles, after)],
                [("PROTECTED, after an app shrank and recompressed it", travelled), *zip(titles, later)],
            ],
            out / f"compare{args.first + i + 1}.jpg",
            header=(
                f"Cut-outs made by {shown}, an AI the noise {'NEVER practised on' if fresh else 'PRACTISED ON (no AI was held out in this run)'}"
                f"{'' if fresh else '; of the practised AIs it is the one that still gets the most of you'}. "
                "The sticker button's clicks are placed by the finder, which the noise practised on.",
            ),
        )
        unseen = [r for r in rows if r[1] not in TEAM and r[2] in POINTED]
        mine = [r for r in rows if r[1] in TEAM and r[2] in POINTED]
        button = [r for r in rows if r[2] == "button"]
        held = f"{kept(unseen)} of {len(unseen)}" if unseen else "n/a (none held out)"
        print(
            f"photo {args.first + i + 1} ({path.name[:20]}): pointed at you, kept out: never-practised AIs {held}, "
            f"practised {kept(mine)} of {len(mine)}; sticker button (practised finder) {kept(button)} of {len(button)}; "
            f"PSNR {psnr:.1f} dB, SSIM {ssim:.3f}; {time.time() - start:.0f}s",
            flush=True,
        )

    if records:
        lines = []

        def say(text):
            print(text, flush=True)
            lines.append(text)

        summary(records, args.level, say)
        (out / f"summary{batch}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
