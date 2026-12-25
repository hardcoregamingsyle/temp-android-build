"""Does noise on the face make AIs read somebody else's face?

    python face_layer.py out=<folder> name=<run name> photos=1,2,3 practise=sphere36,mobile3l,facenet_vgg
                         [steps=300 limit=10 plain=5 tint=8 fine=1 looks=1 goal=-1 seed=0 threads=4] [on=<folder with photoN_protected.png>]

For every photo: practises the face layer (cloak/face_pass.py) on the named recognisers, then
asks EVERY recogniser (cloak/real/faces.py), after each of the battery's 33 travels, how alike
the face code is to the one of the untouched photo. The face is searched anew in every edited
picture, as a real tool does; where none is found the points of the untouched photo after the
same edit are used, so "not found" never counts as a success. A recogniser that was not
practised on is "never-met".

This is the hardest case for the noise: the code is compared with the very same photo.
`strangers` is how alike the codes of DIFFERENT people's faces in the sample photos are.

Writes <out>/<name>_photo<N>/: photoN_protected.png, results.json, faces.json
([travel, recogniser, likeness, likeness of the untouched photo after the same travel, face found?])
and before_after.png. practise=none judges the picture from `on=` (or the untouched photo) as it is.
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

NUMBERS = dict(steps=300, limit=10.0, plain=5.0, tint=8.0, fine=1.0, looks=1, goal=-1.0, seed=0)


def edited(picture, travel, you):
    return crop_to(picture, you, AIMED_CROPS[travel]) if travel in AIMED_CROPS else R.BATTERY[travel](picture)


def middle(row):
    return row[0] + row[2] / 2, row[1] + row[3] / 2


class Panel:
    """Every recogniser, asked the same question."""

    def __init__(self):
        self.spot = faces.FaceSpotter()
        self.readers = faces.readers([n for n in faces.FILES if n != "sface"])
        self.sface = faces.SFace()
        self.same = {r.name: r.same for r in [*self.readers, self.sface]}

    def codes(self, rgb, row):
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        with torch.no_grad():
            out = {r.name: r.code(x, faces.points_of(row), smooth=False)[0].numpy() for r in self.readers}
        out["sface"] = self.sface.code_of(rgb, row)
        return out


def exam(panel, img, picture, you):
    row = panel.spot(img)
    real = panel.codes(img, row)
    out = []
    for travel in R.BATTERY:
        plain, prot = edited(img, travel, you), edited(picture, travel, you)
        there = panel.spot(plain)
        if there is None:
            continue
        found = panel.spot(prot, near=middle(there))
        before, after = panel.codes(plain, there), panel.codes(prot, there if found is None else found)
        out += [[travel, n, float(after[n] @ real[n]), float(before[n] @ real[n]), found is not None] for n in panel.same]
    return out


def tally(rows, same, practised):
    """One line per recogniser: after how many travels it still says "same person", of those where it does for the untouched photo."""
    lines = []
    for name in same:
        mine = [r for r in rows if r[1] == name and r[3] >= same[name]]
        if mine:
            still = sum(r[2] >= same[name] for r in mine)
            lines.append(f"    {name:14s} {'practised' if name in practised else 'never-met'}  still you after {still:2d} / {len(mine):2d}   "
                         f"likeness {np.mean([r[2] for r in mine]):+.2f} (untouched {np.mean([r[3] for r in mine]):+.2f}, bar {same[name]:.2f})")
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
    strangers = {k: [float(codes[a][k] @ codes[b][k]) for a in codes for b in codes if a < b] for k in panel.same}
    print("faces found in photos", list(codes), "| strangers' likeness, highest:", {k: round(max(v), 2) for k, v in strangers.items()}, flush=True)
    for photo in (int(n) for n in extra["photos"].split(",")):
        img, row = pictures[photo], rows[photo]
        if row is None:
            print(f"photo {photo}: no face found, skipped", flush=True)
            continue
        base = img if "on" not in extra else np.array(Image.open(Path(extra["on"]) / f"photo{photo}_protected.png").convert("RGB"))
        points, start = faces.points_of(row), time.time()

        def progress(step, steps, likeness):
            if step in (1, 10, 50) or step % 100 == 0:
                print(f"  photo {photo} step {step}/{steps}: likeness {[round(v, 2) for v in likeness]}, {time.time() - start:.0f}s", flush=True)

        protected = face_pass.practise(img, base, points, team, progress=progress, **settings) if team else base
        folder = out / f"{extra['name']}_photo{photo}"
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(protected).save(folder / f"photo{photo}_protected.png")
        face_pass.side_by_side(img, protected, points).save(folder / "before_after.png")
        person = R.PROJECT / "results" / "real" / f"_person_photo{photo}.png"
        if person.exists():
            you = np.asarray(Image.open(person).convert("L")) > 0
        else:  # the aimed crops need to know where the person is: three faces wide, down to the picture's end
            you = np.zeros(img.shape[:2], bool)
            x, y, w, h = (int(v) for v in row[:4])
            you[max(0, y - h // 3) :, max(0, x - w) : x + 2 * w] = True
        judged = exam(panel, img, protected, you)
        top, bottom, left, right = face_pass._square(points, img.shape[:2])
        off = protected[top:bottom, left:right].astype(float) - img[top:bottom, left:right]
        notes = {"photo": photo, "practised": names, "settings": settings, "face width": float(row[2]), "photo size": list(img.shape[:2]),
                 "psnr on the face": float(10 * np.log10(255.0**2 / max(np.mean(off**2), 1e-9))), "average change on the face": float(np.abs(off).mean()),
                 "strangers": strangers, "bars": panel.same}
        (folder / "results.json").write_text(json.dumps(notes, indent=1))
        (folder / "faces.json").write_text(json.dumps(judged))
        print(f"{folder.name}: face {row[2]:.0f} px wide, {notes['psnr on the face']:.1f} dB there, average change {notes['average change on the face']:.2f}, "
              f"face not found after {len({r[0] for r in judged if not r[4]})} travels, {time.time() - begin:.0f}s", flush=True)
        print("\n".join(tally(judged, panel.same, names)), flush=True)


if __name__ == "__main__":
    main()
