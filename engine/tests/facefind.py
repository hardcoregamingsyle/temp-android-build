"""Does a face finder still find your face? (The first step of every face-swap tool.)

    python facefind.py <run folder> [...] [threads=4] [finders=yoloface,yunet] [out=<folder>]

Each run folder holds photoN_protected.png and results.json. Every face finder that is here
(cloak/real/face_finders.py) looks at the untouched photo and at the protected picture after each
of the battery's 33 travels, first at the size face-swap tools usually look at, then at its other
sizes (somebody who does not give up at once). Written down for each look:

    how sure it is of YOUR face at its usual size, and at best at any of its sizes (0: not found)
    how far its five points (eyes, nose, mouth) are off, in eye distances, from where it saw them
        in the untouched photo after the same travel: points that are off spoil a swap as well
    how many other things it calls a face

Your face is where most of the finders see the biggest one in the untouched photo.
Writes facefind.json into each run folder and prints, for every finder, after how many travels it
still finds you, out of those where it did in the untouched photo.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak.real.face_finders import KINDS, here, overlap  # noqa: E402
from cloak.verify import edit  # noqa: E402

OFF = 0.2  # points further off than this (in eye distances) count as "found, but in the wrong place"


def same_face(rows, box):
    """Which rows are about the face in `box`: about as big, and about in the same place (finders draw
    their boxes differently: with or without forehead and chin)."""
    middle, side = np.array([box[0] + box[2], box[1] + box[3]]) / 2, np.sqrt((box[2] - box[0]) * (box[3] - box[1]))
    there = np.stack([rows[:, 0] + rows[:, 2], rows[:, 1] + rows[:, 3]], 1) / 2
    size = np.sqrt(np.maximum(rows[:, 2] - rows[:, 0], 0) * np.maximum(rows[:, 3] - rows[:, 1], 0))
    return (np.hypot(*(there - middle).T) < 0.4 * side) & (size > 0.5 * side) & (size < 2.0 * side)


def your_face(rgb, finders):
    """The box most finders agree on: each finder's biggest face it is sure of, then the middle of those boxes."""
    boxes = []
    for finder in finders:
        rows = finder.faces(rgb)
        rows = rows[rows[:, 4] >= finder.sure]
        if len(rows):
            boxes.append(max(rows, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))[:4])
    if len(boxes) <= len(finders) / 2:
        raise SystemExit(f"only {len(boxes)} of {len(finders)} finders see a face in the untouched photo")
    boxes = np.array(boxes)
    backing = [int(same_face(boxes, box).sum()) for box in boxes]
    return np.median(boxes[same_face(boxes, boxes[int(np.argmax(backing))])], 0)


def agreement(rgb, finders, box):
    """One line per finder about the untouched photo: do its box and points lie where the others see them?
    (A finder that is read wrongly here would stand out.)"""
    seen = {}
    for finder in finders:
        rows = finder.faces(rgb)
        yours = same_face(rows, box) if len(rows) else np.zeros(0, bool)
        if yours.any():
            seen[finder.name] = rows[yours][int(np.argmax(rows[yours, 4]))]
    middle = np.nanmedian([r[5:15] for r in seen.values()], 0).reshape(5, 2)
    for finder in finders:
        row = seen.get(finder.name)
        off = None if row is None else off_by(row[5:15].reshape(5, 2), middle)
        print(f"    {finder.name:10s} " + ("does not see it" if row is None else f"sure {row[4]:.2f}, its box shares {overlap(box, row[None])[0]:.2f} with the usual one, "
              + ("gives no points" if off is None else f"points {off:.2f} eye distances from the usual ones")), flush=True)


def look(finder, rgb, box):
    """[how sure it is of your face at its usual size, at best at any size, its five points at the usual size, other faces]"""
    usual = best = 0.0
    points, others = None, 0
    for size in finder.sizes:
        rows = finder.faces(rgb, size)
        yours = same_face(rows, box) if len(rows) else np.zeros(0, bool)
        top = rows[yours][int(np.argmax(rows[yours, 4]))] if yours.any() else None
        if size == finder.sizes[0]:
            usual = float(top[4]) if top is not None else 0.0
            points = top[5:15].reshape(5, 2) if top is not None else None
            others = int((rows[~yours, 4] >= finder.sure).sum()) if len(rows) else 0
        best = max(best, float(top[4]) if top is not None else 0.0)
    return usual, best, points, others


def off_by(points, before):
    """Average distance of the points from where they were, in eye distances (None: no points)."""
    if points is None or before is None:
        return None
    eyes = np.hypot(*(before[0] - before[1]))
    away = np.hypot(*(points - before).T)
    away = away[np.isfinite(away)]
    return float(away.mean() / max(eyes, 1.0)) if len(away) and np.isfinite(eyes) else None


def travelled(picture, face):
    """[(travel, the picture, the face's box in it)]"""
    out = []
    for travel, remover in R.BATTERY.items():
        x, there, _, valid = edit(picture, travel, remover, face, None, R.TEST_SIZE, R.DEVICE)
        if not there.any():
            continue
        h, w = int(valid.any(1).sum()), int(valid.any(0).sum())
        ys, xs = np.nonzero(there)
        rgb = np.rint(x[0, :, :h, :w].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        out.append((travel, rgb, np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float64)))
    return out


def tally(rows, sure):
    """{finder: counts}: rows are [travel, finder, usual before, best before, usual, best, off, others before, others]"""
    out = {}
    for travel, name, was, was_best, now, best, off, others_was, others in rows:
        c = out.setdefault(name, dict(usual=[0, 0], any=[0, 0], good=[0, 0], sure=[], off=[], others=0, others_before=0, gone=[], **{"no points": 0}))
        if was >= sure[name]:
            c["usual"][1] += 1
            c["usual"][0] += now >= sure[name]
            c["good"][1] += 1
            c["good"][0] += now >= sure[name] and off is not None and off < OFF
            c["no points"] += now >= sure[name] and off is None
            c["sure"].append(now)
            if off is not None and now >= sure[name]:
                c["off"].append(off)
            if now < sure[name]:
                c["gone"].append(travel)
        if was_best >= sure[name]:
            c["any"][1] += 1
            c["any"][0] += best >= sure[name]
        c["others"] += others
        c["others_before"] += others_was
    return out


def main():
    runs = [Path(a) for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not runs or set(extra) - {"threads", "finders", "out"}:
        raise SystemExit(__doc__)
    threads = int(extra.get("threads", 4))
    torch.set_num_threads(threads)
    names, trouble, finders = extra["finders"].split(",") if "finders" in extra else here(), [], []
    if set(names) - set(KINDS):
        raise SystemExit("finders are: " + ", ".join(KINDS))
    missing = [n for n in KINDS if n not in names]
    start = time.time()
    for name in names:
        try:
            finders.append(KINDS[name](threads=threads))
        except Exception:  # noqa: BLE001  the others can still be asked
            trouble.append(name)
            traceback.print_exc(limit=4, file=sys.stdout)
    print(f"face finders: {', '.join(f.name for f in finders)}" + (f"; NOT HERE: {', '.join(missing)}" if missing else ""), flush=True)
    before = {}
    for run in runs:
        photo = int(json.loads((run / "results.json").read_text()).get("photo", 1))
        img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
        if photo not in before:
            box = your_face(img, finders)
            left, top, right, bottom = (int(round(v)) for v in box)
            face = np.zeros(img.shape[:2], bool)
            face[max(0, top) : bottom, max(0, left) : right] = True
            print(f"photo {photo}: the face is {right - left} x {bottom - top} pixels of {img.shape[1]} x {img.shape[0]}", flush=True)
            agreement(img, finders, box)
            looks = travelled(img, face)
            before[photo] = face, {(t, f.name): look(f, rgb, there) for t, rgb, there in looks for f in finders}
        face, was = before[photo]
        picture = np.array(Image.open(run / f"photo{photo}_protected.png").convert("RGB"))
        if picture.shape != img.shape:
            raise SystemExit(f"{run}: protected picture {picture.shape} does not fit the photo {img.shape}")
        rows = []
        for travel, rgb, there in travelled(picture, face):
            for finder in finders:
                old, new = was[(travel, finder.name)], look(finder, rgb, there)
                rows.append([travel, finder.name, old[0], old[1], new[0], new[1], off_by(new[2], old[2]), old[3], new[3]])
        sure = {f.name: f.sure for f in finders}
        into = Path(extra["out"]) / run.name if "out" in extra else run
        into.mkdir(parents=True, exist_ok=True)
        (into / "facefind.json").write_text(json.dumps({"photo": photo, "sure": sure, "rows": rows}))
        print(f"\n{run.name} (photo {photo}), {time.time() - start:.0f}s. After how many travels your face is still found:", flush=True)
        for name, c in tally(rows, sure).items():
            print(f"    {name:10s} usual size {c['usual'][0]:2d} of {c['usual'][1]:2d}, any size {c['any'][0]:2d} of {c['any'][1]:2d}, "
                  + ("gives no points" if c["no points"] else f"with the points in the right place {c['good'][0]:2d} of {c['good'][1]:2d}, off by {np.mean(c['off'] or [np.nan]):.2f}")
                  + f"; how sure on average {np.mean(c['sure'] or [0]):.2f}; other \"faces\" {c['others_before']} before, {c['others']} now"
                  f"{'; lost after: ' + ', '.join(c['gone']) if c['gone'] else ''}", flush=True)
    for finder in finders:
        finder.close()
    if trouble:
        raise SystemExit(f"did not run: {', '.join(trouble)}")


if __name__ == "__main__":
    main()
