"""Judge saved protected photos again, with every question the full test asks.

A screening run makes one protected picture and asks each AI three questions.
That is too few to trust a few points of difference. This asks many more of the
SAME saved picture, with no new practice (minutes, not hours):

  per AI and per travel   3 sets of five clicks, 5 single taps, 3 boxes, the
                          sticker button, each with the AI's best-rated cut-out
                          and the worst of all its candidate cut-outs
  the finder alone        the "main subject" model's own outline used as the
                          sticker (how some phone features cut)
  more travels            the ten of the full test plus crops and tiny sizes

Every answer is stored with two scores: the share of you inside the cut-out, and
how well the cut-out matches your outline overall (1 = a perfect sticker of you,
so background taken along and holes both lower it).

The match is stored three ways (compare_judged.py shows the first and the last):
  rated   the cut-out the AI itself rates best (what a one-button app shows)
  any     the best match among ALL the cut-outs the AI offers for that question
          (a second tap, or an app that lets you choose, reaches the others)
  strict  the same, and each offer is also read the two ways an app commonly
          tidies a cut-out: only the connected piece under the finger (for a box
          the piece mostly inside it), and only its biggest piece. A loose blob of
          wall elsewhere must not make a clean sticker of you count as ruined.
Files written before the biggest piece was read ("reading" below 2) are judged again.

    python rejudge.py <run folder> [...] [threads=2] [travels=nothing,app upload,...]

panel=far asks the far panel instead (cloak/real/judges.py: three AIs nothing is ever
practised on, unless a run names one of them) and writes judged_far.json. panel=meta asks
SAM 2.1 in all four sizes, the AI Meta names for the cut-outs of its Edits app, and writes
judged_meta.json.
travels= judges only those travels (a quick look; the unprotected photo is always
judged on all of them, so any subset can be compared).

    python rejudge.py <run folder> [<run folder> ...] [threads=2]

Each run folder holds photoN_protected.png and results.json (made by screen.py).
Writes judged.json into each folder; the unprotected photo is judged once and
kept next to the run folders.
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

import run_real as R  # noqa: E402
from cloak.real.judges import FAR, META  # noqa: E402
from cloak.verify import edit, pieces_of, predict, predict_all, verdict  # noqa: E402

TRAVELS = list(R.EDITS) + ["crop 15%", "tight crop", "very tight crop", "third size", "jpeg 30", "repost"]
FINDER = "finder alone"
PANELS = {"far": FAR, "meta": META}
READING = 2  # how the stored matches are read (2: strict also reads each offer's biggest piece)


def overlap(mask, real, valid):
    """How well the cut-out matches your outline: 1 = exactly you, 0 = none of you."""
    if mask is None:
        return 0.0
    mask = mask & valid
    return float((mask & real).sum() / max(1, (mask | real).sum()))


def matches(rated, offers, real, valid, points=None, box=None):
    """[match of the AI's own choice, best match of any offer, the same with each offer also read as the piece under the finger]"""
    first = overlap(rated, real, valid)
    whole = [overlap(m, real, valid) for m in offers]
    pieces = [overlap(p, real, valid) for m in offers for p in pieces_of(m & valid, points, box)]
    return [first, max([first, *whole]), max([first, *whole, *pieces])]


def judge(picture, ref, sams, finder, travels=TRAVELS):
    """[travel, model, mode, verdict, share of you, worst candidate's share, match with your outline (rated, any, strict)]"""
    rows = []
    for name in travels:
        x, real, _, valid = edit(picture, name, R.BATTERY[name], ref, None, R.TEST_SIZE, R.DEVICE)
        if not real.any():
            continue
        found = predict(finder, x) & valid
        rows.append([name, finder.name, FINDER, verdict(found, real, valid) if found.any() else "nothing",
                     R.of_you(found, real, valid), R.of_you(found, real, valid), *matches(found, [found], real, valid)])
        clicks = R.app_clicks(found)
        asks = R.pointing(real)
        for model, sam in sams.items():
            mask, offers = predict_all(sam, x, clicks) if clicks else (None, [])
            left = R.of_you(mask, real, valid)
            worst = max((R.of_you(m, real, valid) for m in offers), default=left)
            rows.append([name, model, "button", "nothing" if mask is None else verdict(mask, real, valid), left, worst,
                         *(matches(mask, offers, real, valid, clicks) if clicks else [0.0, 0.0, 0.0])])
            for mode, questions in asks.items():
                for points, box in questions:
                    mask, offers = predict_all(sam, x, points, box)
                    worst = max(R.of_you(m, real, valid) for m in offers)
                    rows.append([name, model, mode, verdict(mask, real, valid), R.of_you(mask, real, valid), worst, *matches(mask, offers, real, valid, points, box)])
    return rows


def untouched(kept, img, ref, sams, finder):
    """The answers about the untouched photo: those in the kept file, and what it lacks (an AI that was not there
    when it was made) asked now and added. Without that, such an AI would silently drop out of every table."""
    rows = json.loads(kept.read_text())["rows"] if kept.exists() else []
    been = [t for t in TRAVELS if any(r[0] == t for r in rows)]
    have = {(r[0], r[1]) for r in rows}
    late = {name: sam for name, sam in sams.items() if any((t, name) not in have for t in been)}
    rest = [t for t in TRAVELS if t not in been]  # never asked, or nothing of the person is left after it
    new = [r for r in judge(img, ref, late, finder, been) if r[2] != FINDER] if late and been else []
    more = judge(img, ref, sams, finder, rest) if rest else []
    if new or more:
        kept.write_text(json.dumps({"reading": READING, "rows": [r for r in rows if r[1] not in late] + new + more}))
    return sorted(sams if more else late), len(new) + len(more)


def main():
    runs = [Path(a) for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not runs:
        raise SystemExit(__doc__)
    if set(extra) - {"threads", "travels", "panel"} or extra.get("panel", "far") not in PANELS:
        raise SystemExit(__doc__)
    panel = PANELS.get(extra.get("panel"))
    if panel and not all(cls.file.is_file() for cls in panel):
        raise SystemExit(f"the {extra['panel']} panel's weights are not all here")
    travels = [t.strip() for t in extra["travels"].split(",")] if "travels" in extra else TRAVELS
    if set(travels) - set(TRAVELS):
        raise SystemExit("travels are: " + ", ".join(TRAVELS))
    torch.set_num_threads(int(extra.get("threads", 2)))
    torch.manual_seed(0)
    t0 = time.time()
    finder = R.Finder()
    sams = {name: cls(finder=finder) for name, cls in R.MODELS.items() if not panel or name in R.REFEREES}
    judges = {cls.name: sams.get(cls.name) or cls(finder=finder) for cls in panel} if panel else sams
    mark, refs, complete = f"_{extra['panel']}" if panel else "", {}, set()
    for run in runs:
        done = json.loads((run / "results.json").read_text())
        photo = int(done.get("photo", 1))
        if photo not in refs:
            img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
            refs[photo] = (img, R.consensus(img, [sams[n] for n in R.REFEREES], finder))
        img, ref = refs[photo]
        kept = run.parent / f"_judged{mark}_unprotected_photo{photo}.json"  # one per results folder and photo
        if kept.exists():
            old = json.loads(kept.read_text())
            if not isinstance(old, dict) or old.get("reading", 0) < READING:
                # judged under an older reading: keep the old file aside, judge again
                aside = 1 + sum(1 for _ in kept.parent.glob(kept.stem + "_v*.json"))
                kept.replace(kept.with_name(f"{kept.stem}_v{aside}.json"))
        if kept not in complete:
            complete.add(kept)
            asked, count = untouched(kept, img, ref, judges, finder)
            if count:
                print(f"unprotected photo {photo}: {count} answers of {', '.join(asked)} judged, {time.time() - t0:.0f}s", flush=True)
        picture = np.array(Image.open(run / f"photo{photo}_protected.png").convert("RGB"))
        if picture.shape != img.shape:
            raise SystemExit(f"{run}: protected picture {picture.shape} does not fit the photo {img.shape}")
        rows = judge(picture, ref, judges, finder, travels)
        (run / f"judged{mark}.json").write_text(json.dumps({
            "reading": READING, "travels": travels, "photo": photo, "practised": done["practised"], "level": done.get("level"), "psnr": done.get("psnr"),
            "finder practised": bool(done.get("finder practised", False)), "rows": rows,
        }))
        print(f"{run.name}: {len(rows)} answers judged, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
