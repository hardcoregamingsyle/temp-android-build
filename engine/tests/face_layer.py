"""Does noise on the face make AIs read somebody else's face?

    python face_layer.py out=<folder> name=<run name> photos=1,2,3 practise=sphere36,mobile3l,facenet_vgg
                         [steps=300 limit=10 plain=5 tint=8 fine=1 looks=1 goal=-1 quiet=0 grain=8 seed=0 threads=4] [on=<folder with photoN_protected.png>]

For every photo: practises the face layer (cloak/face_pass.py) on the named recognisers, then
asks EVERY recogniser (cloak/real/faces.py), after each of the battery's 33 travels, how alike
the face code is to the one of the untouched photo.

Every recogniser reads each picture in all its ways (the face shrunk by picking single pixels or
by averaging, FaceNet also from a plain box), once at the points found anew in the edited
protected picture, as a real tool does, and once at the points of the untouched photo after the
same edit (so that noise which merely pushes the points aside earns nothing, and neither does a
face that is not found). THE READING THAT IS WORST FOR YOU COUNTS: the highest likeness.

    practised   the noise practised on it
    relative    not practised on, but by the same maker as a practised one
    stranger    another maker altogether: the only fair test of "unseen"

The code is compared with the very same photo, the hardest case for the noise. `strangers`
is how alike the codes of DIFFERENT people in the sample photos are.

Writes <out>/<name>_photo<N>/: photoN_protected.png, results.json, before_after.png and faces.json
([travel, recogniser, way, points ("found" or "same"), likeness, likeness of the untouched photo
after the same travel]). practise=none judges the picture from `on=` (or the untouched photo) as it is.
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
from cloak import face_pass  # noqa: E402
from cloak.real import faces  # noqa: E402
from cloak.removers import AIMED_CROPS, crop_to  # noqa: E402
from cloak.visibility import seen_map  # noqa: E402

NUMBERS = dict(steps=300, limit=10.0, plain=5.0, tint=8.0, fine=1.0, looks=1, goal=-1.0, quiet=0.0, grain=8.0, seed=0)


def edited(picture, travel, you):
    return crop_to(picture, you, AIMED_CROPS[travel]) if travel in AIMED_CROPS else R.BATTERY[travel](picture)


def middle(row):
    return row[0] + row[2] / 2, row[1] + row[3] / 2


class Panel:
    """Every recogniser, asked the same question in all its ways."""

    def __init__(self):
        self.spot = faces.FaceSpotter()
        self.readers = faces.readers([n for n in faces.FILES if n != "sface"])
        self.sface = faces.SFace()
        self.same = {r.name: r.same for r in [*self.readers, self.sface]}

    def codes(self, rgb, row):
        """{(recogniser, way): code}"""
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        with torch.no_grad():
            out = {(r.name, way): r.code(x, row, way)[0].numpy() for r in self.readers for way in r.ways}
        out["sface", "its own"] = self.sface.code_of(rgb, row)
        return out


def exam(panel, img, row, picture, you):
    real, out, lost = panel.codes(img, row), [], []
    for travel in R.BATTERY:
        plain, prot = edited(img, travel, you), edited(picture, travel, you)
        there = panel.spot(plain)
        if there is None:
            lost.append(travel)
            continue
        before, found = panel.codes(plain, there), panel.spot(prot, near=middle(there))
        for points, where in (("found", found), ("same", there)):
            if where is not None:
                out += [[travel, *key, points, float(code @ real[key]), float(before[key] @ real[key])] for key, code in panel.codes(prot, where).items()]
    return out, lost


def tally(rows, same, practised):
    """One line per recogniser: after how many travels it still says "same person" in ANY of its readings, of
    those where it does so for the untouched photo; and the same for its readings at the found points only."""
    lines, families = [], {faces.family(n) for n in practised}
    for name in same:
        kind = "practised" if name in practised else "relative" if faces.family(name) in families else "stranger"
        now, was, seen = {}, {}, {}
        for travel, reader, _, points, after, before in rows:
            if reader == name:
                now[travel] = max(now.get(travel, -1.0), after)
                was[travel] = max(was.get(travel, -1.0), before)
                if points == "found":
                    seen[travel] = max(seen.get(travel, -1.0), after)
        good = [t for t in now if was[t] >= same[name]]
        if not good:
            lines.append(f"    {name:14s} {kind:9s}  does not know you even in the untouched photo")
            continue
        lines.append(f"    {name:14s} {kind:9s}  still you after {sum(now[t] >= same[name] for t in good):2d} / {len(good):2d}  "
                     f"(at the points it finds itself {sum(seen.get(t, -1.0) >= same[name] for t in good):2d})  "
                     f"likeness {np.mean([now[t] for t in good]):+.2f}, untouched {np.mean([was[t] for t in good]):+.2f}, bar {same[name]:.2f}")
    return lines


def main():
    extra = dict(a.split("=", 1) for a in sys.argv[1:])
    if not {"out", "name", "photos", "practise"} <= set(extra) or set(extra) - {"out", "name", "photos", "practise", "on", "threads", *NUMBERS}:
        raise SystemExit(__doc__)
    torch.set_num_threads(int(extra.get("threads", 4)))
    torch.manual_seed(0)
    settings = {k: type(v)(float(extra.get(k, v))) for k, v in NUMBERS.items()}
    names = [] if extra["practise"] == "none" else extra["practise"].split(",")
    out, begin = Path(extra["out"]), time.time()
    panel = Panel()
    team = [r for r in panel.readers if r.name in names]
    if len(team) != len(names):
        raise SystemExit(f"unknown recogniser in {names}")
    pictures = {n: R.load_photo(R.SAMPLES / R.PHOTOS[n - 1]) for n in range(1, len(R.PHOTOS) + 1)}
    rows = {n: panel.spot(img) for n, img in pictures.items()}
    codes = {n: panel.codes(pictures[n], row) for n, row in rows.items() if row is not None}
    pairs = [(a, b) for a in codes for b in codes if a < b]
    strangers = {k: [max(float(codes[a][key] @ codes[b][key]) for key in codes[a] if key[0] == k) for a, b in pairs] for k in panel.same}
    print(f"faces found in photos {list(codes)} | likeness of different people, highest of {len(pairs)} pairs:", {k: round(max(v), 2) for k, v in strangers.items()}, flush=True)
    for photo in (int(n) for n in extra["photos"].split(",")):
        img, row = pictures[photo], rows[photo]
        if row is None:
            print(f"photo {photo}: no face found, skipped", flush=True)
            continue
        base = img if "on" not in extra else np.array(Image.open(Path(extra["on"]) / f"photo{photo}_protected.png").convert("RGB"))
        start = time.time()

        def progress(step, steps, likeness):
            if step in (1, 10, 50) or step % 100 == 0:
                print(f"  photo {photo} step {step}/{steps}: likeness {[round(v, 2) for v in likeness]}, {time.time() - start:.0f}s", flush=True)

        protected = face_pass.practise(img, base, row, team, progress=progress, **settings) if team else base
        drawn = face_pass.redrawn(base, protected, row)
        if drawn > face_pass.REDRAWN:
            print(f"photo {photo}: THROWN AWAY, the layer redrew the face (broad changes of up to {drawn:.1f} steps, {face_pass.REDRAWN:g} allowed)", flush=True)
            continue
        folder = out / f"{extra['name']}_photo{photo}"
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(protected).save(folder / f"photo{photo}_protected.png")
        face_pass.side_by_side(img, protected, row).save(folder / "before_after.png")
        person = R.PROJECT / "results" / "real" / f"_person_photo{photo}.png"
        if person.exists():
            you = np.asarray(Image.open(person).convert("L")) > 0
        else:  # the aimed crops need to know where the person is: three faces wide, down to the picture's end
            you = np.zeros(img.shape[:2], bool)
            x, y, w, h = (int(v) for v in row[:4])
            you[max(0, y - h // 3) :, max(0, x - w) : x + 2 * w] = True
        judged, lost = exam(panel, img, row, protected, you)
        db, average = face_pass.change(img, protected, row)
        spot = face_pass._share(faces.points_of(row), img.shape[:2]) > 0.5
        seen = seen_map(img, protected)[spot]
        visible = {"half of the face": float(np.median(seen)), "one in twenty": float(np.percentile(seen, 95))}
        missed = {r[0] for r in judged} - {r[0] for r in judged if r[3] == "found"}
        notes = {"photo": photo, "practised": names, "settings": settings, "face width": float(row[2]), "photo size": list(img.shape[:2]), "psnr on the face": db, "broad change left (steps of 255)": drawn,
                 "average change on the face": average, "how visible (1 = just noticeable)": visible, "strangers": strangers, "bars": panel.same, "no face even untouched": lost, "face not found": sorted(missed)}
        (folder / "results.json").write_text(json.dumps(notes, indent=1))
        (folder / "faces.json").write_text(json.dumps(judged))
        print(f"{folder.name}: face {row[2]:.0f} px wide, {db:.1f} dB on it, average change {average:.2f}, visibility {visible['half of the face']:.2f} (one in twenty pixels above {visible['one in twenty']:.2f}), broad change {drawn:.1f} steps; judged after {len(R.BATTERY) - len(lost)} of {len(R.BATTERY)} travels, "
              f"face not found after {len(missed)}; {time.time() - begin:.0f}s", flush=True)
        print("\n".join(tally(judged, panel.same, names)), flush=True)


if __name__ == "__main__":
    main()
