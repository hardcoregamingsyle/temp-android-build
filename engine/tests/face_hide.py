"""Can faint noise hide a face from the AIs that look for one, and how strong does it have to be?

    python face_hide.py <out folder> photo=2 [on=<run folder>] [team=retina_mv2,retina_r34,s3fd | team=all] [limit=4]
                        [steps=600] [busiest=<limit>] [bands=1] [rim=0.15] [seed=0] [threads=4] [name=hide]

A layer like the finder layer (cloak/finder_pass.py), on the face only, practised on face finders
(cloak/real/face_finders.py): brightness, at most `limit` steps of 255. It goes on the untouched
photo, or with on= on a picture that already carries other noise. `rim`: how far round the face box
it reaches, as a share of the box. `busiest`: the limit where the face is busiest (eyes, brows, lips), where
grain shows least. bands=1: every finder practises at small, usual and large sizes as three separate views, and
those that still find the face come up more often. Every look is moved, uploaded or shrunk another way, as the layer
against the "main subject" finders does. Then facefind.py says who still finds the face.

Before it starts, every practice view is asked about the untouched photo next to the finder's usual
program: if the two do not say the same, the practice would be worth nothing, and it stops.

Nothing in the face is redrawn: the change is a grain of a few steps, and how large it is gets printed.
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
from cloak import finder_pass  # noqa: E402
from cloak.real.face_finders import KINDS, eyes, here, shrunk  # noqa: E402
from facefind import same_face, your_face  # noqa: E402

LOOSE = {"blaze": 0.15, "mtcnn": 0.3}  # the practice view shrinks (blaze) or crops (mtcnn) a little differently; the others must fit


def both_say(eye, rgb, box):
    """How sure of your face: the finder's usual program, and the practice view of the same small picture"""
    finder, (small, across, down) = eye.finder, shrunk(rgb)
    box = np.asarray(box) / [across, down, across, down]
    rows = np.asarray(finder.rows(small), np.float64).reshape(-1, 15)
    yours = same_face(rows, box) if len(rows) else np.zeros(0, bool)
    usual = float(rows[yours, 4].max()) if yours.any() else 0.0
    left, top, right, bottom = (int(round(v)) for v in box)
    eye.outline = torch.zeros(1, 1, *small.shape[:2])
    eye.outline[..., max(0, top) : bottom, max(0, left) : right] = 1.0
    x = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)[None].float() / 255.0
    surest = []
    with torch.no_grad():
        for stage in (0, 1, 2) if finder.name == "mtcnn" else (None,):  # all three of its nets have to say yes
            if stage is None:
                surest.append(float(eye.on_face(eye.score_at(x))[0]))
            else:
                surest.append(float(finder.maps(x, eye.outline, eye.rng, stage)[0][0][1].max()))
    return usual, float(1 / (1 + np.exp(-min(surest))))


def main():
    places = [a for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if len(places) != 1 or set(extra) - {"photo", "on", "team", "limit", "steps", "busiest", "bands", "rim", "seed", "threads", "name"}:
        raise SystemExit(__doc__)
    photo, limit, steps = int(extra.get("photo", 2)), float(extra.get("limit", 4)), int(extra.get("steps", 600))
    team, threads, rim = extra.get("team", "retina_mv2,retina_r34,s3fd").split(","), int(extra.get("threads", 4)), float(extra.get("rim", 0.15))
    team = here() if team == ["all"] else team
    into = Path(places[0]) / f"{extra.get('name', 'hide')}_p{photo}"
    if (into / f"photo{photo}_protected.png").exists():
        raise SystemExit(f"{into} already holds a picture: give this one another name=")
    if set(team) - set(here()):
        raise SystemExit(f"not here: {', '.join(sorted(set(team) - set(here())))}")
    torch.set_num_threads(threads)
    img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
    notes = {"photo": photo, "practised": []}
    base = img
    if "on" in extra:
        notes = json.loads((Path(extra["on"]) / "results.json").read_text())
        base = np.array(Image.open(Path(extra["on"]) / f"photo{photo}_protected.png").convert("RGB"))
    asked = [KINDS[name](threads=threads) for name in here()]
    box = left, top, right, bottom = your_face(img, asked)
    for finder in asked:
        finder.close()
    del asked
    views, wrong = eyes(team, bands=extra.get("bands", "0") == "1"), []
    for eye in {eye.name: eye for eye in views}.values():
        usual, view = both_say(eye, img, box)
        print(f"    {eye.name}: its usual program is {usual:.3f} sure of the face in the untouched photo, the practice view {view:.3f}", flush=True)
        if abs(usual - view) > LOOSE.get(eye.name, 0.02):
            wrong.append(eye.name)
    if wrong:
        raise SystemExit(f"the practice view does not say what the usual program says: {', '.join(wrong)}")
    wide, high = rim * (right - left), rim * (bottom - top)
    h, w = img.shape[:2]
    left, top, right, bottom = max(0, int(left - wide)), max(0, int(top - high)), min(w, int(right + wide) + 1), min(h, int(bottom + high) + 1)
    face = np.zeros((h, w), bool)
    face[top:bottom, left:right] = True
    # an oval with a soft edge, so the layer has no corners and no border to be seen
    ys, xs = np.mgrid[0:h, 0:w]
    out = np.hypot((xs - (left + right) / 2) / ((right - left) / 2), (ys - (top + bottom) / 2) / ((bottom - top) / 2))
    free = np.clip((1.0 - out) / 0.15, 0, 1).astype(np.float32)
    start = time.time()

    def say(step, last):
        if step % 100 == 0 or step == last:
            print(f"    look {step} of {last}, {time.time() - start:.0f}s", flush=True)

    picture = finder_pass.practise(img, base, face, views, steps=steps, limit=limit, plain=limit, free=free, seed=int(extra.get("seed", 0)),
                                   progress=say, reframe=True, busiest=float(extra.get("busiest", limit)), even=True)
    change = np.abs(picture.astype(int) - base.astype(int)).max(2)
    where = free > 0
    into.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture).save(into / f"photo{photo}_protected.png")
    notes["face finders practised"] = team
    notes["face hidden"] = dict(limit=limit, steps=steps, busiest=float(extra.get("busiest", limit)), views=len(views), rim=rim, on=extra.get("on", "the untouched photo"),
                                average=float(change[where].mean()), largest=int(change[where].max()))
    (into / "results.json").write_text(json.dumps(notes))
    print(f"{into.name}: practised on {', '.join(team)}; change where the layer is: {change[where].mean():.2f} on average, {change[where].max()} at most; elsewhere {change[~where].max()}", flush=True)


if __name__ == "__main__":
    main()
