"""Can somebody still cut out your FACE?

    python facecut.py <run folder or picture> [...] [photo=1] [threads=1] [practised=mobilesam,efficientsam | practised=none]
                      [travels=nothing,app upload,jpeg 70,half size] [models=mobilesam,efficientvit,sam2,efficientsam]

A run folder says itself which AIs its noise practised on. A bare picture cannot,
so practised= must be given with it (practised=none for a picture no AI practised on).

The full exam counts stickers of the whole person. A protection that leaves the
face untouched could pass it and still hand out a clean sticker of the face, so
this asks what someone after the face would ask, on each AI and after each travel:

    tap on face     the middle of the face and two other spots; the AI offers
                    several cut-outs for a lone tap, and the BEST of them counts
                    (a second tap reaches the others)
    box round face  drawn tight, and a little loose
    clicks on face  three clicks on the face

An answer is a FACE STICKER when it holds at least 80% of the face and is clean:
at least 70% of the cut-out is you, and it is not the whole photo. It may be the
face alone, the head, or all of you. Reported: of the tries that gave a face
sticker on the unprotected photo, how many still do, for the AIs the noise
practised on and for the ones it never met. A second count takes only the
stickers of the face or head ON ITS OWN (the cut-out holds less than 60% of
you): of the tries where the AI offered one unprotected, how many still offer
one. The questions depend only on the outlines, so both pictures are asked
exactly alike. Forward passes only.

Each cut-out is read three ways, and the worst for you counts: the whole answer,
only the connected piece under the finger (for a box: the piece with the most
area inside it), and only its biggest piece. Apps commonly tidy a cut-out one of
those ways, so an answer that is your clean face plus a loose blob of wall
somewhere else must not pass as "spoiled".

Needs the photo's parts map (results/real/_zones_photoN.png: tests/parts.py, or the body-parts model when it is here).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "tests"))

import run_real as R  # noqa: E402
from cloak.verify import edit, pieces_of, predict_every  # noqa: E402

HOLDS, CLEAN = 0.8, 0.7
ALONE = 0.6  # a face sticker that holds less than this share of you is the face or head on its own
KNOWN = {"photo", "threads", "practised", "travels", "models"}


def face_asks(face, seed=177):
    """{mode: [(clicks, box), ...]} aimed at the face; coordinates as shares of the canvas."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(face)
    h, w = face.shape

    def spots(count):
        pick = rng.choice(len(ys), size=min(count, len(ys)), replace=False)
        return [((xs[i] + 0.5) / w, (ys[i] + 0.5) / h) for i in pick]

    x0, y0, x1, y1 = xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h
    dx, dy = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
    loose = (max(0.0, x0 - dx), max(0.0, y0 - dy), min(1.0, x1 + dx), min(1.0, y1 + dy))
    return {
        "tap on face": [([R.inner_point(face)], None)] + [([p], None) for p in spots(2)],
        "box round face": [(None, (x0, y0, x1, y1)), (None, loose)],
        "clicks on face": [(spots(3), None)],
    }


def face_sticker(mask, face, real, valid):
    """(is it a face sticker, share of the face it holds, share of it that is you, share of you it holds)"""
    mask = mask & valid
    size = int(mask.sum())
    if not size:
        return False, 0.0, 0.0, 0.0
    holds = float((mask & face).sum() / max(1, face.sum()))
    clean = float((mask & real).sum() / size)
    of_you = float((mask & real).sum() / max(1, real.sum()))
    whole = size > 0.7 * valid.sum() and real.sum() < 0.6 * valid.sum()
    return holds >= HOLDS and clean >= CLEAN and not whole, holds, clean, of_you


def best_of(offers):
    """One question's result from all the cut-outs the AI offers for it:
    (a face sticker among them?, share of the face in the best offer, share of that offer that is you,
     a sticker of the face or head on its own among them?)"""
    best = max(offers, key=lambda o: (o[0], min(o[1], o[2])))
    return best[0], best[1], best[2], any(o[0] and o[3] < ALONE for o in offers)


def main():
    items = [Path(a) for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not items:
        raise SystemExit(__doc__)
    if set(extra) - KNOWN:
        raise SystemExit(f"unknown setting(s): {', '.join(sorted(set(extra) - KNOWN))}")
    given = [n.strip() for n in extra.get("practised", "").split(",") if n.strip()]
    if any(not item.is_dir() for item in items) and not given:
        raise SystemExit("a bare picture does not say which AIs its noise practised on: add practised=<names> (or practised=none)")
    given = [] if given == ["none"] else given
    if any(n not in R.MODELS for n in given):
        raise SystemExit(f"practised= names an AI I do not have: {', '.join(n for n in given if n not in R.MODELS)} (have {', '.join(R.MODELS)})")
    torch.set_num_threads(int(extra.get("threads", 1)))
    torch.manual_seed(0)
    photo = int(extra.get("photo", 1))
    travels = [t.strip() for t in extra.get("travels", "nothing,app upload,jpeg 70,half size").split(",")]
    names = [n.strip() for n in extra.get("models", ",".join(R.MODELS)).split(",")]
    if any(n not in R.MODELS for n in names):
        raise SystemExit(f"models= names an AI I do not have (have {', '.join(R.MODELS)})")
    out = R.PROJECT / "results" / "real"
    img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
    you = np.asarray(Image.open(out / f"_person_photo{photo}.png").convert("L")) > 0
    face = np.asarray(Image.open(R.parts_map_of(photo, img, you)).convert("L")) == 1
    if not face.any():
        raise SystemExit(f"the parts map of photo {photo} has no face")
    finder = R.Finder()
    sams = {name: R.MODELS[name](finder=finder) for name in names}
    t0 = time.time()

    def ask(picture):
        """{(travel, model, mode): [(sticker?, holds, clean), ...]}: the best cut-out the AI offers for each question"""
        got = {}
        for travel in travels:
            x, real, face_t, valid = edit(picture, travel, R.BATTERY[travel], you, face, R.TEST_SIZE, R.DEVICE)
            if face_t is None or not face_t.any():
                continue
            for model, sam in sams.items():
                for mode, questions in face_asks(face_t).items():
                    rows = []
                    for points, box in questions:
                        offers = []
                        for m in predict_every(sam, x, points, box):
                            m = m & valid
                            offers.append(face_sticker(m, face_t, real, valid))
                            offers += [face_sticker(piece, face_t, real, valid) for piece in pieces_of(m, points, box)]
                        rows.append(best_of(offers))
                    got[(travel, model, mode)] = rows
        return got

    before = ask(img)
    was = sum(r[0] for rows in before.values() for r in rows)
    alone = sum(r[3] for rows in before.values() for r in rows)
    print(f"photo {photo}, unprotected: {was} of {sum(len(v) for v in before.values())} face-aimed tries gave a face sticker; in {alone} the AI offered the face or head on its own ({time.time() - t0:.0f}s)", flush=True)
    report = {}
    for item in items:
        if item.is_dir():
            done = json.loads((item / "results.json").read_text())
            done = done[0] if isinstance(done, list) else done
            team = done["practised"] if "practised" in done else done["settings"]["team"].split(",")
            team = team if isinstance(team, list) else [team]
            picture, label = item / f"photo{photo}_protected.png", item.name
            control = bool(done.get("random"))
        else:
            team, picture, label, control = list(given), item, f"{item.parent.name}/{item.stem}", False
        while label in report:  # two inputs of the same name must not overwrite each other
            label += " (again)"
        prot = np.array(Image.open(picture).convert("RGB"))
        if prot.shape != img.shape:
            raise SystemExit(f"{picture}: {prot.shape} does not fit photo {photo} {img.shape}")
        after = ask(prot)
        on_face = float(np.abs(prot.astype(int) - img.astype(int)).max(2)[face].mean())
        how = "CONTROL: random noise, practised on nothing; the AIs are grouped as in the run it belongs to" if control else f"practised on {', '.join(team) or 'nothing'}"
        print(f"{label} ({how}; change on the face {on_face:.2f} of 255):", flush=True)
        report[label] = {"practised": team, "random control": control, "change on face": on_face, "rows": {}}
        for who in ("never-met", "practised"):
            models = [m for m in sams if (m in team) == (who == "practised")]
            if not models:
                continue
            cells, lone = [], []
            for mode in ("tap on face", "box round face", "clicks on face"):
                had = kept = had_alone = kept_alone = 0
                holds = []
                for (travel, model, m), rows in after.items():
                    if m == mode and model in models:
                        for b, a in zip(before[(travel, model, m)], rows):
                            if b[0]:
                                had += 1
                                kept += a[0]
                                holds.append(a[1])
                            if b[3]:
                                had_alone += 1
                                kept_alone += a[3]
                report[label]["rows"][f"{who} {mode}"] = [kept, had]
                report[label]["rows"][f"{who} {mode}, face or head on its own"] = [kept_alone, had_alone]
                cells.append(f"{mode} {kept}/{had}" + (f" (face in the best cut-out now {100 * np.mean(holds):.0f}%)" if holds else ""))
                lone.append(f"{mode} {kept_alone}/{had_alone}")
            print(f"   {who:9s} ({', '.join(models)}): face stickers still there: " + "; ".join(cells), flush=True)
            print(f"   {'':9s}  of them the face or head on its own: " + "; ".join(lone), flush=True)
        per = []
        for model in sams:
            had = sum(b[0] for (t, m, _), rows in before.items() if m == model for b in rows)
            kept = sum(a[0] for (t, m, mode), rows in after.items() if m == model for b, a in zip(before[(t, m, mode)], rows) if b[0])
            per.append(f"{model} {kept}/{had}")
        by_travel = []
        for travel in travels:
            had = sum(b[0] for (t, _, _), rows in before.items() if t == travel for b in rows)
            kept = sum(a[0] for (t, m, mode), rows in after.items() if t == travel for b, a in zip(before[(t, m, mode)], rows) if b[0])
            by_travel.append(f"{travel} {kept}/{had}")
        print(f"   per AI: {'; '.join(per)} | per travel: {'; '.join(by_travel)}  ({time.time() - t0:.0f}s)", flush=True)
    # earlier pictures stay in the file; a picture judged again replaces its own entry
    path = out / "looks" / f"facecut_photo{photo}.json"
    path.parent.mkdir(exist_ok=True)
    try:
        kept = json.loads(path.read_text())
    except (OSError, ValueError):
        kept = {}
    kept.update(report)
    path.write_text(json.dumps(kept, indent=1))


if __name__ == "__main__":
    main()
