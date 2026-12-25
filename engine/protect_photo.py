"""Protect one photo. The laptop server runs this once for every photo a phone sends.

    python protect_photo.py --in <photo> --out <path WITHOUT extension> --level clean|balanced|strong --progress <file>
                            [--zones <parts map>] [--steps 450] [--threads N] [--format jpg|png]
    python protect_photo.py --levels        prints the levels this laptop can do right now, as a JSON list

Levels (what the noise may touch):
    clean     face and all bare skin stay exactly as they are; the noise sits on
              clothes, hair and background
    balanced  the face stays exactly as it is; the rest may carry noise
    strong    everything may carry noise (marks can show on skin)

clean and balanced need to know where face, skin, clothes and hair are: a parts
map (--zones: a picture the size of the photo, 1 = face, 2 = bare skin, anything
else free), or the body-parts model when it is installed (cloak/bodyparts.py).

While it works it rewrites the progress file (JSON: progress 0..1, eta_seconds,
message). It ends with code 0 and <out>.jpg or <out>.png, or with another code
and one plain line on stderr saying why.

The work has two parts. First the cut-out AIs (the ones that cut round whatever
is tapped or boxed): three of them are practised on in turn. Then a second, very
faint layer against the "main subject" finder behind an automatic sticker button
(cloak/finder_pass.py), which the first part leaves untouched.

The recipe is the bench's (tests/screen.py, tests/finder_layer.py):
tests/recipe_check.py compares the settings one by one, so that what was measured
is what the app gets.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
LEVELS = ("clean", "balanced", "strong")
TEAM = ("mobilesam", "efficientsam", "sam2")  # three differently built cut-out AIs, practised in turn
STEPS = 450  # practice steps of the measured run (150 for each of the three)
# How each of them is practised on, the way tests/screen.py set them up for the measured runs
# (recipe_check.py compares these too): pointing at the person only, the other aims and tricks
# off. The sticker button's "main subject" finder gets its own layer afterwards.
PRACTICE = dict(finder=False, picture=0.0, picture_on_you=False, app_clicks=False, ask_mix="all", face_questions=False,
                face_goal="hide", pay_no_attention=False, decay=1.0, skip=1.0)
# The finder layer (cloak/finder_pass.py), as tests/finder_layer.py measured it: 150 looks, no
# pixel moved by more than 2 steps of 255, 1 step on smooth background.
FINDER_LAYER = dict(steps=150, limit=2.0, plain=1.0)
LONGEST = 4096  # no side of the photo longer than this
# A photo whose longest side is shorter than this is enlarged to it first. Protected at its own
# small size, much of the noise is lost: on a 512-pixel photo the sticker button's finder still
# worked after 23 of 33 edits, and after 13 of 33 when the photo was enlarged first.
ENLARGE_TO = 1024


class Refused(Exception):
    """Something the owner can understand and act on."""


def recipe(level: str, zones: str = "", steps: int = STEPS):
    """The engine settings for a level. Kept in one place so they can be checked against the bench."""
    from cloak.engine import Config

    if level not in LEVELS:
        raise Refused(f"There is no level called {level}.")
    if level != "strong" and not zones:
        raise Refused("This level needs the body-parts model, and it is not on the laptop yet.")
    shield = {
        "clean": dict(zones=zones, skin=0.0),  # face and bare skin untouched
        "balanced": dict(zones=zones, skin=0.0, body=32.0),  # face untouched, bare skin as free as the rest
        "strong": dict(),
    }[level]
    return Config(
        canvas=1024, strength="1.5-24", steps=steps, samples=1, max_chain=1, mix="clip", fine_colour=True,
        objective="hide", warmup=0.1, plain_share=0.15, travel=1.0, decoy="natural", edits=("upload",),
        views=("shrink_pad", "local_crop"), view_share=1.0, chroma=0.25, blotch=0.0, lone_edges=0.0,
        band_gain=2.0, band_texture=1.0, cap=32.0, soften=1.0, soften_yardstick="hides", **shield,
    )


def levels_now():
    """The levels this laptop can do right now: clean and balanced need the body-parts model."""
    sys.path.insert(0, str(ENGINE))
    try:
        from cloak import bodyparts

        ready = bodyparts.available()
    except Exception:
        ready = False
    return list(LEVELS) if ready else ["strong"]


class Progress:
    """Rewrites the progress file, at most every two seconds, never half-written."""

    def __init__(self, path):
        self.path, self.last, self.started = (Path(path) if path else None), 0.0, time.time()

    def __call__(self, share, message, eta=None, force=False):
        if self.path is None or (not force and time.time() - self.last < 2.0):
            return
        self.last = time.time()
        temp = self.path.with_name(self.path.name + ".tmp")
        try:
            temp.write_text(json.dumps({"progress": round(min(1.0, max(0.0, share)), 4), "eta_seconds": None if eta is None else int(eta), "message": message}), encoding="utf-8")
        except OSError:
            return  # a progress note that cannot be written must never stop hours of work
        for _ in range(50):
            try:
                os.replace(temp, self.path)
                return
            except PermissionError:  # Windows: the server is reading the file at this very moment
                time.sleep(0.02)
            except OSError:
                return


def plain_colours(img):
    """The picture as ordinary (sRGB) colour pixels.

    The result is saved without the photo's colour note (ICC profile), so a photo
    in a wider colour space (many phone cameras) is converted first; kept as it
    is, every colour would come out duller, the untouched face included. A
    see-through picture is laid on white instead of showing whatever is stored
    under its clear parts.
    """
    import io

    import numpy as np
    from PIL import Image, ImageCms

    note = img.info.get("icc_profile")
    if img.mode == "F" or img.mode.startswith("I"):
        # more than 256 levels of grey (16-bit scans): bring them to 256, or everything above 255 would turn white
        deep = np.asarray(img, dtype=np.float64)
        top = float(deep.max()) if deep.size else 0.0
        scale = 255.0 / 65535.0 if top > 255.0 else (255.0 if img.mode == "F" and top <= 1.0 else 1.0)
        img = Image.fromarray(np.clip(np.rint(deep * scale), 0, 255).astype(np.uint8), "L")
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img).convert("RGB")
    if note:
        try:
            if img.mode not in ("RGB", "CMYK", "L"):
                img = img.convert("RGB")
            img = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(note)), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except Exception:  # a broken note, or one for another kind of picture: take the numbers as they are
            pass
    return img.convert("RGB")


def load(path):
    """The photo upright, as plain colour pixels, with nothing hidden attached (no place, no camera, no date)."""
    import numpy as np
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = 60_000_000
    try:
        img = plain_colours(ImageOps.exif_transpose(Image.open(path)))
    except Exception as e:  # not a picture, or a broken one
        raise Refused("This file is not a photo I can open.") from e
    scale = min(1.0, LONGEST / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    if min(img.size) < 64:
        raise Refused("This photo is too small.")
    if max(img.size) < ENLARGE_TO:
        scale = ENLARGE_TO / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return np.array(img)


def untouched_parts(level, zones, shape):
    """Where the finder layer must leave the photo exactly as it is: 0 there, 1 elsewhere.

    The same parts the level shields from the first part's noise: the face (clean
    and balanced) and bare skin (clean), with a few pixels to spare all round.
    None when the level shields nothing.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    if level == "strong" or not zones:
        return None
    parts = np.asarray(Image.open(zones).convert("L").resize((shape[1], shape[0]), Image.NEAREST))
    kept = (parts == 1) | (parts == 2) if level == "clean" else parts == 1
    spare = max(3, int(0.006 * max(shape[:2]))) | 1
    grown = Image.fromarray(kept.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(spare))
    return 1.0 - np.asarray(grown, np.float32) / 255.0


def protect(rgb, level, zones="", steps=STEPS, threads=None, tell=None, seed=None, parts_file="parts.png", finder_steps=None):
    """The protected photo (same size as `rgb`, which load() made) and a small report.

    `zones`: a parts map of this photo; when empty and the level needs one, it is
    made with the body-parts model and written to `parts_file`.
    `finder_steps`: looks of the finder layer (None = the measured number, 0 = leave it out).
    """
    import numpy as np
    import torch

    sys.path.insert(0, str(ENGINE))
    sys.path.insert(0, str(ENGINE / "tests"))
    import run_real as R
    from cloak import finder_pass
    from cloak.engine import Cloaker

    tell = tell or (lambda *a, **k: None)
    finder_steps = FINDER_LAYER["steps"] if finder_steps is None else finder_steps
    main_share = 0.90 if finder_steps else 0.97  # of the progress bar; the finder layer is quick next to the first part
    torch.set_num_threads(threads or max(2, (os.cpu_count() or 4) // 2))
    tell(0.0, "Getting ready", force=True)
    if level != "strong" and not zones:
        from cloak import bodyparts

        if not bodyparts.available():
            raise Refused("This level needs the body-parts model, and it is not on the laptop yet.")
    finder = R.Finder()
    students = [R.MODELS[name](finder=finder) for name in TEAM]
    you = R.consensus(rgb, students, finder)
    if you is None or you.mean() < 0.01:
        # (the finder looks for the main thing in a photo, whatever it is: this is not a person check)
        raise Refused("I could not find a person, or any clear main subject, in this photo.")
    if level != "strong" and not zones:
        zones = str(parts_file)
        bodyparts.save_map(rgb, you, zones)
    cfg = recipe(level, zones, steps)
    for student in students:  # as tests/screen.py sets them up
        if not PRACTICE["finder"]:
            student.finder = None
        student.feature_weight = PRACTICE["picture"]
        student.picture_on_you = PRACTICE["picture_on_you"]
        student.middle_clicks = PRACTICE["app_clicks"]
        student.ask_mix = PRACTICE["ask_mix"]
        student.face_questions = PRACTICE["face_questions"]
        student.face_goal = PRACTICE["face_goal"]
        student.pay_no_attention(PRACTICE["pay_no_attention"])
        student.tricks(decay=PRACTICE["decay"], skip=PRACTICE["skip"])
    seed = int.from_bytes(os.urandom(4), "little") if seed is None else seed  # nobody can guess, and so subtract, the pattern
    cloaker = Cloaker(rgb, students, cfg, seed=seed, real_mask=you)
    start = time.time()

    def progress(step, total, loss):
        left = (time.time() - start) / max(1, step) * (total - step)
        tell(0.02 + main_share * step / total, f"Working: step {step} of {total}", eta=left * (1.1 if finder_steps else 1.0))

    tell(0.02, "Working", force=True)
    cloaker.run(progress=progress)
    out = cloaker.image()
    layer = "left out"
    if finder_steps:
        second = time.time()

        def finishing(step, total):
            left = (time.time() - second) / max(1, step) * (total - step)
            tell(0.02 + main_share + (0.97 - main_share) * step / total, f"Finishing: step {step} of {total}", eta=left)

        tell(0.02 + main_share, "Finishing", force=True)
        try:
            out = finder_pass.practise(rgb, out, you, finder, steps=finder_steps, limit=FINDER_LAYER["limit"], plain=FINDER_LAYER["plain"],
                                       free=untouched_parts(level, zones, rgb.shape), seed=seed, progress=finishing)
            layer = "added"
        except Exception:  # hours of work are in `out`: a failure here must not throw them away
            import traceback

            traceback.print_exc()
            layer = "failed"
    tell(0.99, "Saving", eta=2, force=True)
    return out, {"person": float(you.mean()), "change": float(np.abs(out.astype(int) - rgb.astype(int)).mean()), "seconds": time.time() - start,
                 "finder_layer": layer}


def main():
    if "--levels" in sys.argv[1:]:
        print(json.dumps(levels_now()), flush=True)
        return
    ap = argparse.ArgumentParser(description="Protect one photo.")
    ap.add_argument("--in", dest="source", required=True)
    ap.add_argument("--out", required=True, help="where to write the result, WITHOUT extension")
    ap.add_argument("--level", default="clean", choices=LEVELS)
    ap.add_argument("--progress", default="")
    ap.add_argument("--zones", default="", help="a parts map of this photo (1 = face, 2 = bare skin)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--finder-steps", type=int, default=None, help="looks of the finder layer (default: the measured number; 0 leaves it out)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--format", default="jpg", choices=("jpg", "png"))
    args = ap.parse_args()
    tell = Progress(args.progress)
    try:
        rgb = load(args.source)
        parts_file = Path(args.out).with_name(Path(args.out).name + "_parts.png")
        out, report = protect(rgb, args.level, args.zones, args.steps, args.threads or None, tell, parts_file=parts_file, finder_steps=args.finder_steps)
        from PIL import Image

        picture = Image.fromarray(out)
        if args.format == "png":
            picture.save(args.out + ".png")
        else:  # full colour detail kept (no 4:2:0), high quality: the noise must survive the save
            picture.save(args.out + ".jpg", quality=95, subsampling=0, optimize=True)
        tell(1.0, "Done", eta=0, force=True)
        print(json.dumps(report), flush=True)
    except Refused as e:
        print(str(e), file=sys.stderr, flush=True)
        raise SystemExit(2)
    except Exception as e:  # the reason shown on the phone must be plain; the details stay in the laptop's log
        import traceback

        traceback.print_exc()
        print("Something went wrong on the laptop while protecting this photo.", file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
