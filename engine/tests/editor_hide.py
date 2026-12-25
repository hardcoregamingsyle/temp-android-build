"""Can faint grain on the face spoil the inner copy AI picture editors make of a photo?

    python editor_hide.py <out folder> photo=2 [on=<run folder>] [team=sd,sdxl,flux1,flux2,qwen] [limit=4] [goal=away|blur]
                          [steps=400] [side=256] [rim=0.15] [seed=0] [threads=4] [name=copy]

Puts the grain of cloak/editor_pass.py on the face of a sample photo, or with on= on a picture that
already carries other noise. `rim`: how far round the face's box it reaches, as a share of the box.
Then editor_copy.py asks what the inner copies still show. Nothing in the face is redrawn.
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
from cloak import editor_pass  # noqa: E402
from cloak.real import editors  # noqa: E402
from cloak.real.faces import FaceSpotter  # noqa: E402


def oval(row, shape, rim):
    """1 on the face, 0 elsewhere, with a soft edge: no corners and no border to be seen"""
    h, w = shape
    x, y, wide, high = (float(v) for v in row[:4])
    left, top, right, bottom = max(0.0, x - rim * wide), max(0.0, y - rim * high), min(float(w), x + (1 + rim) * wide), min(float(h), y + (1 + rim) * high)
    ys, xs = np.mgrid[0:h, 0:w]
    out = np.hypot((xs - (left + right) / 2) / ((right - left) / 2), (ys - (top + bottom) / 2) / ((bottom - top) / 2))
    return np.clip((1.0 - out) / 0.15, 0, 1).astype(np.float32)


def main():
    places = [a for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if len(places) != 1 or set(extra) - {"photo", "on", "team", "limit", "goal", "steps", "side", "rim", "seed", "threads", "name"}:
        raise SystemExit(__doc__)
    photo, limit, steps, goal = int(extra.get("photo", 2)), float(extra.get("limit", 4)), int(extra.get("steps", 400)), extra.get("goal", "away")
    team = extra["team"].split(",") if "team" in extra else editors.here()
    into = Path(places[0]) / f"{extra.get('name', 'copy')}_p{photo}"
    if (into / f"photo{photo}_protected.png").exists():
        raise SystemExit(f"{into} already holds a picture: give this one another name=")
    torch.set_num_threads(int(extra.get("threads", 4)))
    img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
    row = FaceSpotter()(img)
    if row is None:
        raise SystemExit(f"no face found in photo {photo}")
    notes, base = {"photo": photo, "practised": []}, img
    if "on" in extra:
        notes = json.loads((Path(extra["on"]) / "results.json").read_text())
        base = np.array(Image.open(Path(extra["on"]) / f"photo{photo}_protected.png").convert("RGB"))
    free, start = oval(row, img.shape[:2], float(extra.get("rim", 0.15))), time.time()

    def say(step, last, off):
        if step in (5, 25) or step % 100 == 0 or step == last:
            print(f"    look {step} of {last}, {time.time() - start:.0f}s; off by " + ", ".join(f"{n} {v:.2f}" for n, v in off.items()), flush=True)

    picture = editor_pass.practise(img, base, free, editors.readers(team), steps=steps, limit=limit, goal=goal, side=int(extra.get("side", 256)), seed=int(extra.get("seed", 0)), progress=say)
    change = np.abs(picture.astype(int) - base.astype(int)).max(2)
    into.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture).save(into / f"photo{photo}_protected.png")
    notes["editors practised"] = team
    notes["copy spoiled"] = dict(limit=limit, steps=steps, goal=goal, on=extra.get("on", "the untouched photo"), average=float(change[free > 0].mean()), largest=int(change.max()))
    (into / "results.json").write_text(json.dumps(notes))
    print(f"{into.name}: practised on {', '.join(team)}, goal {goal}; change on the face {change[free > 0].mean():.2f} on average, {change[free > 0].max()} at most; elsewhere {change[free == 0].max()}", flush=True)


if __name__ == "__main__":
    main()
