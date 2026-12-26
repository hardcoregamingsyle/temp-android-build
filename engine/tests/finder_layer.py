"""The finder layer on its own: make it with the app's own code, then judge the finder.

    python finder_layer.py <photo number> <out picture.png> [base=<picture>] [steps=..] [limit=..] [plain=..]
                           [level=clean|balanced zones=<parts map>|auto] [full=1 | longest=<pixels> [enlarge=1]]
                           [threads=1] [seed=0] [judge=1]

Runs cloak/finder_pass.practise (what protect_photo.py runs after the cut-out AIs'
noise) on a sample photo, or on a picture of that photo that already carries the
cut-out AIs' noise (base=), and prints how much of the person the finder still
holds after each of the battery's 33 travels, done with real image software:
"<share of the person in the finder's answer>%/<match with the true outline>".
A travel counts as "still good" for a sticker when the match is 0.6 or more.

steps, limit and plain default to those of the app's small layer (protect_photo.SMALL_LAYER);
the arguments of the run the app's full layer was measured with are in recipe_check.py.
level= with zones=   the layer leaves the level's shielded parts alone, as the app does
                     (protect_photo.untouched_parts): clean = face and bare skin, balanced = face
                     (zones=auto: the photo's own map, made with the body-parts model when there is none yet)
facemost=1 with zones=   instead of level=: the layer may touch the face, but by this many steps at most
full=1               the photo at its own size (up to the app's longest side) instead of the
                     bench's 1024: the noise is practised at the working size and stretched,
                     as for a phone photo. A base picture made at 1024 has its noise stretched
                     onto the full-size photo the way the engine would have done it.
longest=<pixels>     the photo shrunk so that its longest side is this (a SMALL photo, for
                     example 512): the app practises on an enlarged copy and shrinks the noise back.
enlarge=1            with longest=: the small photo is enlarged to the bench's 1024 first and
                     that enlarged photo is protected and judged (what the app could do with a
                     small photo instead).
judge=0 only makes the picture; judge=2 also judges the untouched photo and the base.
reframe=1            the tougher practice: also crops, mirrors, turns, borders and other input sizes
                     (looks=2 per step, busiest=8: the limit where the person is busiest); use steps=400
team=u2netp,u2net,isnet   practise on several finders at once (cloak/real/more_finders.py); the judging
                     here stays with u2netp, finders_exam.py asks all the others
pointed=mobilesam,sam2   cut-out AIs that take part as well, asked with clicks and boxes (cloak/real/pointed.py)
cleaned=0.2          this share of the looks goes through a real noise remover first (cloak/scrubbed.py)
faceasks=1           with pointed= and zones=: they are also asked for the face alone (a tap on it, a box round it)

If a results.json lies next to the picture (a run folder), what this layer was is written into it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent))

PHOTO = int(sys.argv[1])
OUT = Path(sys.argv[2])
EXTRA = dict(a.split("=", 1) for a in sys.argv[3:])
torch.set_num_threads(int(EXTRA.get("threads", 1)))

import protect_photo  # noqa: E402
import run_real as R  # noqa: E402
from cloak import finder_pass  # noqa: E402
from cloak.real.hard import finder_team as team, plain_names  # noqa: E402
from cloak.real.pointed import Pointed  # noqa: E402
from cloak.verify import edit, predict  # noqa: E402
from finders_exam import met_finders, outline  # noqa: E402

REAL = TESTS.parent.parent / "results" / "real"
JUDGE = int(EXTRA.get("judge", 1))
FULL = EXTRA.get("full", "0") == "1"


def settings(extra):
    """(the finders to practise on, how, the cut-out AIs beside them) for these arguments; recipe_check.py reads this as well"""
    how = {k: type(v)(extra.get(k, v)) for k, v in protect_photo.SMALL_LAYER.items()}
    if extra.get("reframe", "0") == "1":
        how.update(reframe=True, busiest=float(extra.get("busiest", 8)), looks=int(extra.get("looks", 2)))
    if extra.get("even", "0") == "1":  # several finders: equal pushes, and more turns for those that still see the person
        how["even"] = True
    if float(extra.get("cleaned", 0)):
        how["cleaned"] = float(extra["cleaned"])
    return tuple(extra.get("team", "u2netp").split(",")), how, tuple(n for n in extra.get("pointed", "").split(",") if n)


def judge(finder, picture, img, you, label):
    cells, good = [], 0
    for travel in R.BATTERY:
        x, real, _, valid = edit(picture, travel, R.BATTERY[travel], you, None, R.TEST_SIZE, R.DEVICE)
        found = predict(finder, x) & valid
        held = float((found & real).sum() / max(1, real.sum()))
        match = float((found & real).sum() / max(1, (found | real).sum()))
        good += match >= 0.6
        cells.append(f"{travel} {100 * held:.0f}%/{match:.2f}")
    diff = picture.astype(np.float64) - img.astype(np.float64)
    mse = float((diff ** 2).mean())
    psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")
    print(f"{label}: {psnr:.1f} dB, average change {np.abs(diff).max(2).mean():.2f}, largest {np.abs(diff).max():.0f} | finder still good after {good} of {len(cells)} travels", flush=True)
    for i in range(0, len(cells), 4):
        print("     " + "; ".join(cells[i : i + 4]), flush=True)
    return good


def fitted(base, img, small):
    """A base picture made at the bench's size, brought to the photo's own size: its
    NOISE (base minus the photo at that size) is stretched and added, as the engine does."""
    if base.shape == img.shape:
        return base
    if base.shape != small.shape:
        raise SystemExit(f"the base picture {base.shape} fits neither the photo {img.shape} nor its bench copy {small.shape}")
    noise = torch.from_numpy(base.astype(np.float32) - small.astype(np.float32)).permute(2, 0, 1)[None]
    noise = F.interpolate(noise, size=img.shape[:2], mode="bicubic", align_corners=False, antialias=True)
    return np.clip(np.rint(img.astype(np.float32) + noise[0].permute(1, 2, 0).numpy()), 0, 255).astype(np.uint8)


def main():
    finder = R.Finder()
    path = R.SAMPLES / R.PHOTOS[PHOTO - 1]
    small = R.load_photo(path)
    img = R.load_photo(path, longest=protect_photo.LONGEST) if FULL else small
    if "longest" in EXTRA:
        img = R.load_photo(path, longest=int(EXTRA["longest"]))
        if EXTRA.get("enlarge", "0") == "1":
            scale = 1024 / max(img.shape[:2])
            img = np.array(Image.fromarray(img).resize((round(img.shape[1] * scale), round(img.shape[0] * scale)), Image.LANCZOS))
    you = outline(PHOTO, small, REAL)
    if small.shape != img.shape:
        you = np.asarray(Image.fromarray(you).resize(img.shape[1::-1], Image.NEAREST)) > 0
    base = img
    if "base" in EXTRA:
        base = fitted(np.array(Image.open(EXTRA["base"]).convert("RGB")), img, small)
    free, most, zones = None, None, EXTRA.get("zones", "")
    if zones == "auto":
        zones = str(R.parts_map_of(PHOTO, small, outline(PHOTO, small, REAL)))
    if "facemost" in EXTRA:
        if "level" in EXTRA or not zones:
            raise SystemExit("facemost= needs zones=, and no level=")
        most = np.where(protect_photo.untouched_parts("balanced", zones, img.shape) == 0, np.float32(EXTRA["facemost"]), np.float32(255))
    face = None
    if EXTRA.get("faceasks", "0") == "1":
        if not zones or not EXTRA.get("pointed"):
            raise SystemExit("faceasks=1 needs zones= and pointed=")
        face = np.asarray(Image.open(zones).convert("L").resize((img.shape[1], img.shape[0]), Image.NEAREST)) == 1
        print(f"    the face ({100 * face.mean():.0f}% of the picture) is asked for on its own as well", flush=True)
    if "level" in EXTRA:
        free = protect_photo.untouched_parts(EXTRA["level"], zones, img.shape)
        if free is None:
            raise SystemExit("level=clean or level=balanced needs zones=<parts map of this photo>")
    print(f"photo {PHOTO}: {img.shape[1]} x {img.shape[0]}, the person is {100 * you.mean():.0f}% of it" + (f", {100 * (free == 0).mean():.0f}% of the picture is shielded ({EXTRA['level']})" if free is not None else ""), flush=True)
    if JUDGE >= 2:
        judge(finder, img, img, you, f"untouched photo {PHOTO}")
        if base is not img:
            judge(finder, base, img, you, "the picture started from")
    names, how, pointed = settings(EXTRA)
    steps, limit, plain = how["steps"], how["limit"], how["plain"]
    start = time.time()

    def progress(step, total):
        if step % 25 == 0 or step == total:
            print(f"    step {step}/{total}, {time.time() - start:.0f}s", flush=True)

    eyes = finder if names == ("u2netp",) and not pointed else team(names)
    if pointed:
        R.with_extra(pointed)
        eyes += [Pointed(R.MODELS[name](), seed=i, face=face is not None) for i, name in enumerate(pointed)]
        print(f"    beside them, asked with clicks and boxes: {', '.join(pointed)}", flush=True)
    out = finder_pass.practise(img, base, you, eyes, free=free, most=most, face=face, seed=int(EXTRA.get("seed", 0)), progress=progress, **how)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(OUT)
    notes = OUT.parent / "results.json"
    if notes.exists():
        run = json.loads(notes.read_text())
        shield = {k: EXTRA[k] for k in ("level", "facemost", "faceasks") if k in EXTRA}
        run.update({"psnr": float(10 * np.log10(255.0 ** 2 / np.square(out.astype(np.float64) - img).mean())), "finder practised": True, "finders practised": plain_names([*met_finders(run), *names]),
                    "finder layer": {**how, **shield, **({"pointed": pointed} if pointed else {})}})
        if pointed:
            run["practised"] = list(dict.fromkeys([*([run["practised"]] if isinstance(run["practised"], str) else run["practised"]), *pointed]))
        notes.write_text(json.dumps(run))
    label = f"finder layer (limit {limit:g}, smooth background {plain:g}, {steps} looks)" + (" on top of the base picture" if base is not img else "")
    if free is not None:
        shielded = np.abs(out.astype(int) - base.astype(int)).max(2)[free == 0]
        print(f"    largest change inside the shielded parts: {int(shielded.max()) if shielded.size else 0}", flush=True)
    if most is not None:
        on_face = np.abs(out.astype(int) - base.astype(int)).max(2)[most < 255]
        print(f"    largest change of the layer on the face: {int(on_face.max())}" if on_face.size else "    THE PARTS MAP SHOWS NO FACE: the layer is not held back anywhere", flush=True)
    if JUDGE >= 1:
        judge(finder, out, img, you, label)
    else:
        d = np.abs(out.astype(int) - base.astype(int))
        print(f"{label}: largest change against the base {d.max()}, saved {OUT}", flush=True)
    print(f"done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
