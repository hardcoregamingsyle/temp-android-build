"""Protect one photo. The laptop server runs this once for every photo a phone sends.

    python protect_photo.py --in <photo> --out <path WITHOUT extension> --level clean|balanced|strong --progress <file>
                            [--zones <parts map>] [--steps 225] [--threads N] [--format jpg|png]
    python protect_photo.py --levels        prints the levels this laptop can do right now, as a JSON list

Levels (what the noise may touch):
    clean     face and all bare skin stay exactly as they are; the noise sits on
              clothes, hair and background
    balanced  a natural face: only the faint last layer may touch it, by at most 3 steps of
              255 (faint lines, if you look closely); the rest may carry noise
    strong    everything may carry noise (marks can show on skin)

clean and balanced need to know where face, skin, clothes and hair are: a parts
map (--zones: a picture the size of the photo, 1 = face, 2 = bare skin, anything
else free), or the body-parts model when it is installed (cloak/bodyparts.py).

While it works it rewrites the progress file (JSON: progress 0..1, eta_seconds,
message). It ends with code 0 and <out>.jpg or <out>.png, or with another code
and one plain line on stderr saying why.

The work has two parts. First the cut-out AIs (the ones that cut round whatever
is tapped or boxed): three of them are practised on in turn. Then a second, faint
layer (cloak/finder_pass.py) against those and one more, and against the "main
subject" finders behind automatic sticker buttons, which the first part leaves
untouched. How good that layer is against the finders depends on how many of their
files are on the laptop (LAYERS below).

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
from typing import NamedTuple

ENGINE = Path(__file__).resolve().parent
LEVELS = ("clean", "balanced", "strong")
TEAM = ("mobilesam", "efficientsam", "sam2")  # three differently built cut-out AIs, practised in turn
STEPS = 225  # practice steps of the measured run (75 for each of the three)
# How each of them is practised on, the way tests/screen.py set them up for the measured runs
# (recipe_check.py compares these too): pointing at the person only, the other aims and tricks
# off. The questions are the hard ones: three sets of five clicks, an app's own among them, two boxes and
# one tap, and every pixel must answer a clear "not you" (6 on the AIs' scale, where 0 is undecided). The
# sticker button's "main subject" finder gets its own layer afterwards.
PRACTICE = dict(finder=False, picture=0.0, picture_on_you=False, app_clicks=False, ask_mix="hard", margin=6.0, face_questions=False,
                face_goal="hide", pay_no_attention=False, decay=1.0, skip=1.0)


class Layer(NamedTuple):
    finders: tuple  # the finders it is practised on
    how: dict  # its settings
    time: float  # how long it takes, as a share of the first part's time (both at their full steps on the same machine)
    pointed: tuple = ()  # cut-out AIs that take part as well (cloak/real/pointed.py), so the layer cannot undo the first part's work
    memory: float = 0.0  # GB that must be free for it (0: no more than the first part needed)
    with_face: tuple = ()  # (steps, time) when the cut-out AIs are asked for the face alone as well (level "balanced"): more questions, more looks


# The finder layer (cloak/finder_pass.py), as tests/finder_layer.py measured it: no pixel moved by more than
# `limit` steps of 255 (up to `busiest` where the person is busiest and hides it), `plain` on smooth background.
# A finder is only fooled when it, or a near copy, was practised on, so the best layer meets many kinds.
# The best first. The first one this laptop has all the files and the free memory for is used; should it break
# down, the next.
# LOUDER: a little stronger than the finders alone need; only with the cut-out AIs beside them, or it stirs up the
# first part's work. `cleaned`: the share of looks that go through a real noise remover first, which otherwise undid most of it.
LOUDER = dict(limit=3.0, plain=1.0, reframe=True, busiest=10.0, looks=2)
FOUR = (*TEAM, "efficientvit")  # the cut-out AIs that take part in it: those practised on before, and one more kind
NINE = ("u2netp", "g_selfie", "g_deeplab", "lraspp", "deeplab_mobile", "g_parts", "g_touch", "modnet", "pphumanseg")  # the small files, 115 MB
FIFTEEN = ("g_selfie", "g_deeplab", "lraspp", "deeplab_mobile", "ormbg", "u2netp", "u2net", "isnet", "eomt", "tracer", "inspyrenet",
           "g_parts", "g_touch", "modnet", "pphumanseg")
LAYERS = (
    Layer(FIFTEEN, dict(steps=428, even=True, cleaned=0.2, **LOUDER), 1.55, pointed=FOUR, memory=5.0, with_face=(560, 2.3)),
    Layer(NINE, dict(steps=293, even=True, cleaned=0.2, **LOUDER), 0.95, pointed=FOUR, with_face=(400, 1.5)),
    Layer(("u2netp",), dict(steps=200, even=True, cleaned=0.4, **LOUDER), 1.4, pointed=FOUR, with_face=(300, 2.4)),  # needs no file beyond the usual ones
    Layer(("u2netp",), dict(steps=150, limit=2.0, plain=1.0), 0.1),
)
SMALL_LAYER = LAYERS[-1].how
FACE_MOST = 3.0  # balanced: the most steps of 255 the finder layer may change your face by (1 without the cut-out AIs' questions about it, and for other people's faces)
LONGEST = 4096  # no side of the photo longer than this
# A photo whose longest side is shorter than this is enlarged to it first. Protected at its own
# small size, much of the noise is lost: on a 512-pixel photo the sticker button's finder still
# worked after 23 of 33 edits, and after 13 of 33 when the photo was enlarged first.
ENLARGE_TO = 1024


class Refused(Exception):
    """Something the owner can understand and act on."""


def for_level(layer, level):
    """The layer as this level runs it: "balanced" also asks for the face alone, and takes more looks for that."""
    if level != "balanced" or not layer.with_face:
        return layer
    steps, share = layer.with_face
    return layer._replace(how={**layer.how, "steps": steps}, time=share)


def recipe(level: str, zones: str = "", steps: int = STEPS):
    """The engine settings for a level. Kept in one place so they can be checked against the bench."""
    from cloak.engine import Config

    if level not in LEVELS:
        raise Refused(f"There is no level called {level}.")
    if level != "strong" and not zones:
        raise Refused("This level needs the body-parts model, and it is not on the laptop yet.")
    # Hair next to an untouched face draws the eye: there the noise lightens a hair pixel by a quarter of
    # its own brightness at most and leaves its colour alone (no pale, purple or green patches).
    hair = dict(hair_lift=0.25, hair_chroma=0.0)
    shield = {
        "clean": dict(zones=zones, skin=0.0, **hair),  # face and bare skin untouched
        "balanced": dict(zones=zones, skin=0.0, body=32.0, **hair),  # face untouched, bare skin as free as the rest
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


def layers_now():
    """Those of LAYERS this laptop has every file for, the best first."""
    for folder in (ENGINE / "tests", ENGINE):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import run_real as R
    from cloak.real.hard import FINDERS

    def here(name):
        kind = R.MODELS.get(name) or R.EXTRA.get(name)
        return kind is not None and kind.available()

    return [layer for layer in LAYERS if all(FINDERS[name].ready() for name in layer.finders) and all(map(here, layer.pointed))] or [LAYERS[-1]]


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


def with_rim(part):
    """`part` (bool, H x W) with a few pixels to spare all round."""
    import numpy as np
    from PIL import Image, ImageFilter

    spare = max(3, int(0.006 * max(part.shape))) | 1
    return np.asarray(Image.fromarray(part.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(spare))) > 0


def untouched_parts(level, zones, shape):
    """Where the finder layer must leave the photo exactly as it is: 0 there, 1 elsewhere.

    The same parts the level shields from the first part's noise: the face (clean
    and balanced) and bare skin (clean), with a few pixels to spare all round.
    (balanced: see face_ceiling, a few steps are allowed there.)
    None when the level shields nothing.
    """
    import numpy as np
    from PIL import Image

    if level == "strong" or not zones:
        return None
    parts = np.asarray(Image.open(zones).convert("L").resize((shape[1], shape[0]), Image.NEAREST))
    kept = (parts == 1) | (parts == 2) if level == "clean" else parts == 1
    return 1.0 - with_rim(kept).astype(np.float32)


def face_ceiling(level, zones, shape, asked=None):
    """The most steps of 255 the finder layer may change each pixel by, for the level that shields the face only; else None.
    `asked`: the face the layer's cut-out AIs are asked about (face_alone); other faces in the photo stay at one step."""
    import numpy as np

    kept = untouched_parts(level, zones, shape) if level == "balanced" else None
    if kept is None:
        return None
    most = np.where(kept == 0, np.float32(1), np.float32(255))
    if asked is not None:
        most[with_rim(asked)] = FACE_MOST
    return most


def face_alone(level, zones, you):
    """Where YOUR face is (bool), for the level that keeps it natural: there the layer's cut-out AIs are also
    asked for the face alone, or anybody could still make a sticker of just that. Else, or when the parts map
    shows no face that touches your outline (somebody else's does not count), None."""
    import cv2
    import numpy as np
    from PIL import Image

    if level != "balanced" or not zones:
        return None
    faces = np.asarray(Image.open(zones).convert("L").resize((you.shape[1], you.shape[0]), Image.NEAREST)) == 1
    _, pieces = cv2.connectedComponents(faces.astype(np.uint8), connectivity=8)
    face = faces & np.isin(pieces, np.unique(pieces[you & faces]))
    return face if face.any() else None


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
    from cloak.memory import free as free_memory, give_back
    from cloak.real.hard import finder_team
    from cloak.real.pointed import Pointed

    tell = tell or (lambda *a, **k: None)
    layers = [for_level(way, level) for way in layers_now()]
    best = layers[0]
    finder_steps = best.how["steps"] if finder_steps is None else finder_steps
    # the layer's time in steps of the first part, and what is left of the progress bar for that first part
    layer_as_steps = best.time * STEPS * finder_steps / best.how["steps"]
    main_share = 0.95 * steps / (steps + layer_as_steps) if finder_steps else 0.97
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
        student.sure_no = PRACTICE["margin"]
        student.face_questions = PRACTICE["face_questions"]
        student.face_goal = PRACTICE["face_goal"]
        student.pay_no_attention(PRACTICE["pay_no_attention"])
        student.tricks(decay=PRACTICE["decay"], skip=PRACTICE["skip"])
    seed = int.from_bytes(os.urandom(4), "little") if seed is None else seed  # nobody can guess, and so subtract, the pattern
    cloaker = Cloaker(rgb, students, cfg, seed=seed, real_mask=you)
    start = time.time()

    def progress(step, total, loss):
        left = (time.time() - start) / max(1, step) * (total - step + layer_as_steps)
        tell(0.02 + main_share * step / total, f"Working: step {step} of {total}", eta=left)

    tell(0.02, "Working", force=True)
    cloaker.run(progress=progress)
    out = cloaker.image()
    cloaker = students = student = None  # the first part's AIs are done: their memory is for the finders now
    give_back()
    layer = "left out"
    if finder_steps:
        second, reached = time.time(), 0.02 + main_share

        def finishing(step, total):
            nonlocal reached
            left = (time.time() - second) / max(1, step) * (total - step)
            reached = max(reached, 0.02 + main_share + (0.97 - main_share) * step / total)  # (a second try starts over; the bar stays where it was)
            tell(reached, f"Finishing: step {step} of {total}", eta=left)

        tell(0.02 + main_share, "Finishing", force=True)
        free = untouched_parts(level, zones, rgb.shape) if level == "clean" else None
        face = face_alone(level, zones, you)
        # should the best layer fail (too little memory, a broken file), a smaller one still can
        for way in [best._replace(how={**best.how, "steps": finder_steps}), *layers[1:]]:
            room = free_memory()
            if room is not None and room < way.memory:
                print(f"a layer that needs {way.memory:.0f} GB of memory is passed over: {room:.1f} GB are free", file=sys.stderr, flush=True)
                continue
            second = time.time()
            try:
                eyes = finder if way.finders == LAYERS[-1].finders and not way.pointed else finder_team(way.finders)
                if way.pointed:
                    R.with_extra(way.pointed)
                    eyes += [Pointed(R.MODELS[name](), margin=PRACTICE["margin"], seed=seed + i, face=face is not None) for i, name in enumerate(way.pointed)]
                asked = face if way.pointed else None
                most = face_ceiling(level, zones, rgb.shape, asked)
                out = finder_pass.practise(rgb, out, you, eyes, **way.how, free=free, most=most, face=asked, seed=seed, progress=finishing)
                layer = f"added, practised on {', '.join(way.finders + way.pointed)}"
                break
            except Exception:  # hours of work are in `out`: a failure here must not throw them away
                import traceback

                traceback.print_exc()
                layer = "failed"
            eyes = None
            give_back()  # (not inside the except: there the error itself still holds on to all the layer had loaded)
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
