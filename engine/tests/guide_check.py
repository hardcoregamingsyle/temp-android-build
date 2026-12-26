"""Which small finder tells best where the people are, and how large are they in the photo? Numbers only.

    python guide_check.py <photos folder> [photos=20] [skip=0] [threads=4] [guides=g_selfie,u2netp,modnet,...]

Before any noise is made, a guide is asked once where the people of the photo are (painter_spot.py: near=; spot.c: guide).
Per photo: how much of it the main person fills, and the height and width of their box as shares of the longer side.
Per guide: how alike its map is to the outline of everybody, how much of the main person it covers, and which share of
what it marks is nobody.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import painter_train as P  # noqa: E402
import run_real as R  # noqa: E402
from cloak import painter  # noqa: E402
from cloak.real.hard import finder_team  # noqa: E402


def main():
    folder, how = Path(sys.argv[1]), {"photos": "20", "skip": "0", "threads": "4", "guides": "g_selfie,g_parts,u2netp,modnet,pphumanseg,lraspp,deeplab_mobile,g_deeplab"}
    how.update(dict(a.split("=", 1) for a in sys.argv[2:]))
    torch.set_num_threads(int(how["threads"]))
    guides = how["guides"].split(",")
    eyes, all_of_them = {n: finder_team([n])[0] for n in guides}, {n: [] for n in guides}
    names = sorted(n for f in folder.glob("kept_*.json") for n in json.loads(f.read_text()))[int(how["skip"]) :][: int(how["photos"])]
    print(f"{'photo':18s} fills  high wide people   " + "".join(f"{n:>18s}" for n in guides) + "    (alike, covers the main person, nobody there)")
    for name in names:
        rgb = R.load_photo(folder / f"{name}.jpg")
        who = np.asarray(Image.open(folder / f"{name}.png").convert("L")) & P.PEOPLE
        photo = painter.working_copy(rgb)
        h, w = photo.shape[-2:]
        who = np.asarray(Image.fromarray(who).resize((w, h), Image.NEAREST))
        main_one, everybody, line = who == 1, who > 0, ""
        ys, xs = np.nonzero(main_one)
        for n, eye in eyes.items():
            began = time.time()
            with torch.no_grad():
                mark = (F.interpolate(eye.score(photo).float(), size=(h, w), mode="bilinear", align_corners=False) > 0)[0, 0].numpy()
            took = time.time() - began
            alike = (mark & everybody).sum() / max(1, (mark | everybody).sum())
            covers, nobody = (mark & main_one).sum() / main_one.sum(), (mark & ~everybody).sum() / max(1, mark.sum())
            all_of_them[n].append((alike, covers, nobody, took))
            line += f"{100 * alike:8.0f}{100 * covers:5.0f}{100 * nobody:5.0f}"
        print(f"{name:18s}{100 * main_one.mean():5.0f} {100 * (ys.max() - ys.min() + 1) / 1024:5.0f}{100 * (xs.max() - xs.min() + 1) / 1024:5.0f}{who.max():5d}      {line}", flush=True)
    print("\nin all: alike, of the main person at least half covered (in 100 photos), nobody there, seconds")
    for n, rows in all_of_them.items():
        rows = np.array(rows)
        print(f"{n:16s}{100 * rows[:, 0].mean():6.0f}{100 * (rows[:, 1] >= 0.5).mean():6.0f}{100 * rows[:, 2].mean():6.0f}{rows[:, 3].mean():7.2f}")


if __name__ == "__main__":
    main()
