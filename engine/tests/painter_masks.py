"""Marks the people in the practice photos (painter_train.py learns from them).

    python painter_masks.py <photos folder> [threads=2] [part=0] [parts=1]

list.json (ci/get_practice.py made it) names the photos and gives rough boxes round the
grown-ups in them. Two cut-out AIs are asked for the person in each box, up to three to a
photo; only people on whose outline they agree are kept, and a photo without the largest of its
people is left out. The body-parts model then says where the faces are.

Writes <name>.png beside each photo that is kept: 0 nobody, 1 to 3 the person, plus 8 on a face
(at the working size, longer side 1024), and kept_<part>.json with their names.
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
from cloak import bodyparts  # noqa: E402
from cloak.engine import to_canvas  # noqa: E402
from cloak.verify import predict  # noqa: E402

AGREE = 0.85  # how alike the two outlines of a person must be (intersection over union)


def people(rgb, boxes, sams):
    """The photo's map of its people, or None."""
    x, valid, (nh, nw) = to_canvas(rgb, 1024)
    inside = valid[0, 0].numpy() > 0.5
    who = np.zeros(rgb.shape[:2], np.uint8)
    for number, (left, top, right, bottom) in enumerate(boxes[:3], 1):
        box = (left * nw / 1024, top * nh / 1024, right * nw / 1024, bottom * nh / 1024)
        one, two = (predict(sam, x, None, box) & inside for sam in sams)
        both = one & two
        if both.sum() < AGREE * max(1, (one | two).sum()) or both.sum() < 0.03 * inside.sum():
            if number == 1:
                return None
            continue
        mask = np.asarray(Image.fromarray(both[:nh, :nw]).resize(rgb.shape[1::-1], Image.NEAREST))
        who[mask & (who == 0)] = number
    share = (who == 1).mean()
    return who if 0.03 <= share <= 0.9 else None


def main():
    folder = Path(sys.argv[1])
    extra = dict(a.split("=", 1) for a in sys.argv[2:])
    part, parts = int(extra.get("part", 0)), int(extra.get("parts", 1))
    torch.set_num_threads(int(extra.get("threads", 2)))
    sams = [R.MODELS[name]() for name in ("mobilesam", "efficientvit")]
    kept, began, listed = [], time.time(), json.loads((folder / "list.json").read_text())[part::parts]
    for i, item in enumerate(listed, 1):
        name = Path(item["file"]).stem
        try:
            rgb = R.load_photo(folder / item["file"])
            who = people(rgb, item["boxes"], sams)
        except (OSError, ValueError) as e:  # a broken file: one photo less
            print(f"{name}: {type(e).__name__}", flush=True)
            continue
        if who is None:
            continue
        face = bodyparts.parts_map(rgb, who > 0) == bodyparts.LABELS["face"]
        who = who + 8 * (face & (who > 0)).astype(np.uint8)
        Image.fromarray(who).save(folder / f"{name}.png", optimize=True)
        kept.append(name)
        if i % 25 == 0:
            print(f"{i} of {len(listed)}, {len(kept)} kept, {(time.time() - began) / i:.1f} s each", flush=True)
    (folder / f"kept_{part}.json").write_text(json.dumps(kept))
    print(f"{len(kept)} of {len(listed)} photos kept, {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
