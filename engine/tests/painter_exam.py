"""How well does the painter protect photos it never saw? Many photos, asked like a sticker app asks.

    python painter_exam.py <photos folder> <out folder> painters=<name>:<file>,... [photos=12] [skip=0] [more=1.0]
                           [travels=a_b,c] [cutters=a,b] [finders=a,b|none] [met=a,b] [camera=4000] [threads=4]

Several painters are asked about the same photos in one go; each gets its <out folder>/<name>.json.
<name>:given=<picture>;ais=mobilesam asks about one copy made elsewhere (by the app on a virtual phone), of the first photo.
Instead of a file a recipe for noise worked out on the spot can be given: <name>:ais=mobilesam;looks=16 (painter_spot.py), or
<name>:c=../libspot.so;in=../looks;ais=mobilesam;looks=16 for the phone's own way to do it (spot_c.py).
The folder holds photos with a map of their people (painter_masks.py). Each photo is treated as on
the phone: at a camera's size (camera=, the longer side; these photos have to be enlarged for it)
the noise is drawn and the copy saved as a JPEG of quality 95. Then photo and protected picture
go the same ways ("nothing", "app upload", ...) and the same AIs are asked the same questions
about both:

    pointed    clicks on the person, taps and boxes, to every cut-out AI
    by itself  every finder says where the people are, with nobody pointing

An answer counts as a good sticker when it matches the true outline to 0.6 or more. Only
questions the AI got right on the untouched photo count, so an AI that is bad anyway does not
make the noise look good. "met": AIs the painter practised on; "related": never practised on, but
from the same makers or grown out of the same AI as one that was; "never met": neither.
"""
from __future__ import annotations

import zlib

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import painter_train as P  # noqa: E402
import run_real as R  # noqa: E402
from painter_spot import Spot  # noqa: E402
from spot_c import Engine  # noqa: E402
from cloak import painter  # noqa: E402
from cloak.real.judges import PHONE_FINDERS, judge  # noqa: E402
from cloak.real.makers import standing  # noqa: E402
from cloak.verify import edit, predict_all  # noqa: E402

GOOD = 0.6
TRAVELS = "nothing,app upload,jpeg 50,half size,heavy denoise"
CUTTERS = "mobilesam,efficientsam,sam2,efficientvit,sam2_base"
FINDERS = "g_selfie,u2netp,isnet,g_parts,modnet,silueta,u2net_human,birefnet"
MODES = ("clicks on you", "tap", "box")
STANDINGS = ("met", "related", "never met")


def known(name, practised):
    """How an AI stands to those the painter practised on. (All cut-out AIs here grew out of Meta's: strangers among them are relatives.)"""
    return ("met" if name in practised else "related") if name in R.MODELS or name in R.EXTRA else standing(name, practised)


def on_the_phone(net, rgb, more, longest, seed):
    """(the photo, its protected copy, the noise in dB): drawn at a camera's size and saved as the app saves, then looked at in this size again"""
    h, w = rgb.shape[:2]
    scale = longest / max(h, w)
    big = np.asarray(Image.fromarray(rgb).resize((round(w * scale), round(h * scale)), Image.LANCZOS)) if scale > 1 else rgb
    done, both = net.paint(big, more, seed) if hasattr(net, "met") else painter.paint(net, big, more, seed), []
    for picture, saved in ((big, False), (done, getattr(net, "saved", False))):
        if not saved:  # (a copy made elsewhere is the saved file already: saving it once more would wear the noise down)
            data = io.BytesIO()
            Image.fromarray(picture).save(data, "JPEG", quality=95, subsampling=2)
            picture = np.asarray(Image.open(data).convert("RGB"))
        both.append(np.array(Image.fromarray(picture).resize((w, h), Image.BICUBIC)))
    return (*both, float(10 * np.log10(255.0**2 / np.square(done.astype(np.float32) - big).mean())))


class Given:
    """A protected copy that was made elsewhere."""

    saved = True  # it was saved where it was made

    def __init__(self, words):
        self.file, ais = (w.split("=", 1)[1] for w in words.split(";"))
        self.met = ais.split("+")
        # a folder instead of a file: the copies are named like their photos, and the seed tells which photo is asked for
        self.named = {zlib.crc32(p.stem.encode()): p for p in Path(self.file).glob("*.jpg")} if Path(self.file).is_dir() else None

    def paint(self, rgb, more, seed):
        done = np.asarray(Image.open(self.file if self.named is None else self.named[seed]).convert("RGB"))
        assert done.shape == rgb.shape, (done.shape, rgb.shape)
        return done


def match(mask, real):
    return float((mask & real).sum() / max(1, (mask | real).sum()))


def answer(mask, real, valid):
    """(match, what an app would do with it): "you" is a good sticker; "nothing" and "whole photo" both end with the whole
    photo as the sticker, because that is what an app falls back to; "scrap" is anything else."""
    fits, share, you = match(mask, real), mask.sum() / max(1, valid.sum()), float(real.sum() / max(1, valid.sum()))
    if fits >= GOOD or share < 0.01 and you >= GOOD:  # (of somebody who fills most of the photo, the whole photo is as good as a cut-out)
        return max(fits, you if share < 0.01 else 0.0), "you"
    if share < 0.01:
        return fits, "nothing"
    return fits, "whole photo" if share > 0.7 else "scrap"


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    how = {"painters": "", "photos": "12", "skip": "0", "more": "1.0", "travels": TRAVELS, "cutters": CUTTERS, "finders": FINDERS, "met": "", "camera": "4000", "threads": "4"}
    given = dict(a.split("=", 1) for a in sys.argv[3:])
    if set(given) - set(how):
        raise SystemExit(__doc__)
    how.update(given)
    torch.set_num_threads(int(how["threads"]))
    nets = {}
    for name, file in (word.split(":", 1) for word in how["painters"].split(",")):
        if "ais=" in file:
            net = Given(file) if file.startswith("given=") else Engine(file, int(how["threads"])) if file.startswith("c=") else Spot(file)
            nets[name] = net, {"practised": net.met, "spot": file}
        else:
            nets[name] = painter.load(file)
    practised = {name: how["met"].split(",") if how["met"] else P.met(notes) for name, (_, notes) in nets.items()}
    names = sorted(n for f in folder.glob("kept_*.json") for n in json.loads(f.read_text()))[int(how["skip"]) :][: int(how["photos"])]
    travels, cutters = how["travels"].replace("_", " ").split(","), how["cutters"].split(",")
    if set(travels) - set(R.BATTERY):
        raise SystemExit(f"unknown travels: {set(travels) - set(R.BATTERY)}")
    finders = [] if how["finders"] == "none" else how["finders"].split(",")
    R.with_extra(cutters)
    missing = [c for c in cutters if c not in R.MODELS]
    if missing:
        raise SystemExit(f"not here: {', '.join(missing)}")
    sams, began = {n: R.MODELS[n]() for n in cutters}, time.time()
    rows, sizes, shares = {n: [] for n in nets}, {n: [] for n in nets}, []
    threads = torch.get_num_threads()
    eyes = {n: judge(n, None, None, threads) for n in finders if n not in PHONE_FINDERS}  # (Google's are set up anew on every photo)
    for number, name in enumerate(names, 1):
        rgb = R.load_photo(folder / f"{name}.jpg")
        who = np.asarray(Image.open(folder / f"{name}.png").convert("L")) & P.PEOPLE
        untouched, pictures = None, []
        shares.append(round(float((who > 0).mean()), 3))
        for n, (net, _) in nets.items():
            untouched, done, size = on_the_phone(net, rgb, float(how["more"]), int(how["camera"]), zlib.crc32(name.encode()))  # (the untouched one is the same every time)
            pictures.append(done)
            sizes[n].append(size)
        for travel in travels:
            sent = [edit(p, travel, R.BATTERY[travel], who == 1, who > 0, R.TEST_SIZE, R.DEVICE) for p in (untouched, *pictures)]
            real, everybody, valid = sent[0][1:]
            if not real.any():
                continue
            asks = [(mode, points, box) for mode, questions in R.pointing(real).items() for points, box in questions]
            for kind, sam in sams.items():
                before, *after = [[answer(predict_all(sam, x, points, box)[0] & valid, real, valid) for _, points, box in asks] for x, *_ in sent]
                for n, answers in zip(nets, after):
                    rows[n] += [[name, travel, kind, mode, old, *new] for (mode, _, _), (old, _), new in zip(asks, before, answers)]
            for kind in finders:
                eye, found = eyes.get(kind) or judge(kind, sent[0][0], everybody, threads), []
                for x, *_ in sent:
                    sure = np.where(valid, eye.answer(x), 0.0)
                    low, high = float(sure[valid].min()), float(sure[valid].max())
                    fits = match(valid & ((sure - low) / max(high - low, 1e-6) > 0.5), everybody)  # (an app may take whatever it finds most likely, ...)
                    found.append((fits, "you" if fits >= GOOD else answer(valid & (sure > 0.5), everybody, valid)[1]))  # (... or only what is more likely than not)
                for n, after in zip(nets, found[1:]):
                    rows[n].append([name, travel, kind, "by itself", found[0][0], *after])
                if kind not in eyes:
                    eye.close()
        print(f"photo {number} of {len(names)}, {', '.join(f'{n} {s[-1]:.1f}' for n, s in sizes.items())} dB, {time.time() - began:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for n, (_, notes) in nets.items():
        exam = {"painter": notes, "more": float(how["more"]), "met": practised[n], "camera": int(how["camera"]), "db": sizes[n], "photos": names, "share": shares, "rows": rows[n]}
        (out / f"{n}.json").write_text(json.dumps(exam))
        if getattr(nets[n][0], "took", None):
            print(f"\n{n}: {np.mean(nets[n][0].took):.0f} s a photo on this machine")
        print(f"\n{n}: ", end="")
        table(exam)


def left(rows):
    """'good stickers left / those the untouched photo gave'"""
    asked = [r for r in rows if r[4] >= GOOD]
    still = sum(r[5] >= GOOD for r in asked)
    return f"{100 * still / len(asked):.0f} in 100 ({still}/{len(asked)})" if asked else "-"


def ends(rows):
    """What the answers to the questions that worked untouched have become, in 100."""
    asked = [r[6] for r in rows if r[4] >= GOOD and len(r) > 6]
    return ", ".join(f"{what} {100 * asked.count(what) / len(asked):.0f}" for what in ("you", "nothing", "whole photo", "scrap")) if asked else "-"


def table(exam):
    rows, stands = exam["rows"], {n: known(n, set(exam["met"])) for n in {r[2] for r in exam["rows"]}}
    print(f"{len(exam['photos'])} unseen photos, noise {np.mean(exam['db']):.1f} dB. Good stickers left:")
    for title, pointed in (("somebody points at the person", True), ("the AI finds the person by itself", False)):
        those = [r for r in rows if (r[3] in MODES) == pointed]
        if not those:
            continue
        print(f"  {title}: " + ", ".join(f"{s} {left([r for r in those if stands[r[2]] == s])}" for s in STANDINGS))
        print(f"      what the app gets: {ends(those)}")
        for kind in dict.fromkeys(r[2] for r in those):
            print(f"      {kind}{'' if stands[kind] == 'met' else f' ({stands[kind]})'}: {left([r for r in those if r[2] == kind])}")
        for travel in dict.fromkeys(r[1] for r in those):
            print(f"      after {travel}: {left([r for r in those if r[1] == travel])}")


if __name__ == "__main__":
    main()
