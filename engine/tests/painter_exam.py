"""How well does the painter protect photos it never saw? Many photos, asked like a sticker app asks.

    python painter_exam.py <photos folder> <out.json> painter=<file> [photos=12] [skip=0] [more=1.0]
                           [travels=a,b] [cutters=a,b] [finders=a,b|none] [met=a,b] [threads=4]

The folder holds photos with a map of their people (painter_masks.py). Each photo is protected,
then photo and protected picture go the same ways ("nothing", "app upload", ...) and the same AIs
are asked the same questions about both:

    pointed    clicks on the person, taps and boxes, to every cut-out AI
    by itself  every finder says where the people are, with nobody pointing

An answer counts as a good sticker when it matches the true outline to 0.6 or more. Only
questions the AI got right on the untouched photo count, so an AI that is bad anyway does not
make the noise look good. "met": AIs the painter practised on; the others are strangers to it.
"""
from __future__ import annotations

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
from cloak import painter  # noqa: E402
from cloak.real.judges import PHONE_FINDERS, judge  # noqa: E402
from cloak.verify import edit, predict_all  # noqa: E402

GOOD = 0.6
TRAVELS = "nothing,app upload,jpeg 50,half size,heavy denoise"
CUTTERS = "mobilesam,efficientsam,sam2,efficientvit,sam2_base"
FINDERS = "g_selfie,u2netp,isnet,g_parts,modnet,silueta,u2net_human,birefnet"
MODES = ("clicks on you", "tap", "box")


def match(mask, real):
    return float((mask & real).sum() / max(1, (mask | real).sum()))


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    how = {"painter": "", "photos": "12", "skip": "0", "more": "1.0", "travels": TRAVELS, "cutters": CUTTERS, "finders": FINDERS, "met": f"{P.CUTTERS},{P.FINDERS}", "threads": "4"}
    given = dict(a.split("=", 1) for a in sys.argv[3:])
    if set(given) - set(how):
        raise SystemExit(__doc__)
    how.update(given)
    torch.set_num_threads(int(how["threads"]))
    net, notes = painter.load(how["painter"])
    names = sorted(n for f in folder.glob("kept_*.json") for n in json.loads(f.read_text()))[int(how["skip"]) :][: int(how["photos"])]
    travels, cutters = how["travels"].split(","), how["cutters"].split(",")
    finders = [] if how["finders"] == "none" else how["finders"].split(",")
    R.with_extra(cutters)
    missing = [c for c in cutters if c not in R.MODELS]
    if missing:
        raise SystemExit(f"not here: {', '.join(missing)}")
    sams, rows, sizes, began = {n: R.MODELS[n]() for n in cutters}, [], [], time.time()
    threads = torch.get_num_threads()
    eyes = {n: judge(n, None, None, threads) for n in finders if n not in PHONE_FINDERS}  # (Google's are set up anew on every photo)
    for number, name in enumerate(names, 1):
        rgb = R.load_photo(folder / f"{name}.jpg")
        who = np.asarray(Image.open(folder / f"{name}.png").convert("L")) & P.PEOPLE
        done = painter.paint(net, rgb, float(how["more"]))
        sizes.append(float(10 * np.log10(255.0**2 / np.square(done.astype(np.float64) - rgb).mean())))
        for travel in travels:
            both = [edit(p, travel, R.BATTERY[travel], who == 1, who > 0, R.TEST_SIZE, R.DEVICE) for p in (rgb, done)]
            real, everybody, valid = both[0][1:]
            if not real.any():
                continue
            asks = [(mode, points, box) for mode, questions in R.pointing(real).items() for points, box in questions]
            for kind, sam in sams.items():
                answers = [[match(predict_all(sam, x, points, box)[0] & valid, real) for _, points, box in asks] for x, *_ in both]
                rows += [[name, travel, kind, mode, *pair] for (mode, _, _), *pair in zip(asks, *answers)]
            for kind in finders:
                eye = eyes.get(kind) or judge(kind, both[0][0], everybody, threads)
                pair = []
                for x, *_ in both:
                    sure = np.where(valid, eye.answer(x), 0.0)
                    low, high = float(sure[valid].min()), float(sure[valid].max())
                    pair.append(match(valid & ((sure - low) / max(high - low, 1e-6) > 0.5), everybody))
                rows.append([name, travel, kind, "by itself", *pair])
                if kind not in eyes:
                    eye.close()
        print(f"photo {number} of {len(names)}, {sizes[-1]:.1f} dB, {time.time() - began:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"painter": notes, "more": float(how["more"]), "met": how["met"].split(","), "db": sizes, "photos": names, "rows": rows}))
    table(json.loads(out.read_text()))


def left(rows):
    """'good stickers left / those the untouched photo gave'"""
    asked = [r for r in rows if r[4] >= GOOD]
    still = sum(r[5] >= GOOD for r in asked)
    return f"{100 * still / len(asked):.0f} in 100 ({still}/{len(asked)})" if asked else "-"


def table(exam):
    rows, met = exam["rows"], set(exam["met"])
    print(f"{len(exam['photos'])} unseen photos, noise {np.mean(exam['db']):.1f} dB. Good stickers left:")
    for title, pointed in (("somebody points at the person", True), ("the AI finds the person by itself", False)):
        those = [r for r in rows if (r[3] in MODES) == pointed]
        if not those:
            continue
        print(f"  {title}: met {left([r for r in those if r[2] in met])}, strangers {left([r for r in those if r[2] not in met])}")
        for kind in dict.fromkeys(r[2] for r in those):
            print(f"      {kind}{'' if kind in met else ' (stranger)'}: {left([r for r in those if r[2] == kind])}")
        for travel in dict.fromkeys(r[1] for r in those):
            print(f"      after {travel}: {left([r for r in those if r[1] == travel])}")


if __name__ == "__main__":
    main()
