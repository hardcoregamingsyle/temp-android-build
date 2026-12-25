"""Does an AI picture editor's inner copy of a photo still show you?

    python editor_copy.py <run folder> [<run folder> ...] out=<folder> [threads=4] [longest=768]
                          [readers=sd,sdxl,flux1,flux2,qwen] [travels="nothing,app upload,..."]
                          [whole=1]

A run folder holds photoN_protected.png and results.json. Every picture, and the untouched photo
with it, goes through each travel, then through every reader (cloak/real/editors.py), and is
painted back from the inner copy at once. Nothing is edited in between: this is the picture such a
tool starts from. Then the face recognisers of face_layer.py say whether it still shows the person
of the untouched photo (each in all its ways; the reading that is worst for you counts).

`longest`: the photo's longest side when the tool reads it. Only the part round the face is read,
because that is four times quicker; whole=1 reads the whole photo at once, as such tools mostly do,
and then looks at the same part (the readers mix in a little of what lies further away).

Prints, per picture and reader, how many of the recognisers' answers still are "the same person", next
to the same for the untouched photo's own copy, and how far the two copies are apart. Writes
copies.json ([picture, travel, reader, recogniser, likeness, likeness of the untouched photo's copy])
and a sheet of the copies per picture.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak.real import editors  # noqa: E402
from cloak.real.faces import moved  # noqa: E402
from face_layer import Panel, edited, middle  # noqa: E402

TRAVELS = ("nothing", "app upload", "jpeg 70", "repost", "half size")
SHOWN = ("nothing", "app upload")  # travels that get onto the sheet
MARGIN = 0.3  # how much round the face's box is read with it, as a share of the box


def fitted(rgb, longest):
    """The photo at the size the tool works at (a smaller one is enlarged, as they do)"""
    h, w = rgb.shape[:2]
    scale = longest / max(h, w)
    size = (round(w * scale), round(h * scale))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def round_the_face(row, shape):
    """(top, bottom, left, right) of the part to read; both sides multiples of 16"""
    h, w = shape
    x, y, wide, high = (float(v) for v in row[:4])
    left, right, top, bottom = x - MARGIN * wide, x + (1 + MARGIN) * wide, y - MARGIN * high, y + (1 + MARGIN) * high
    left, top, right, bottom = max(0, int(left)), max(0, int(top)), min(w, int(right)), min(h, int(bottom))
    return top, top + max(64, (bottom - top) // 16 * 16), left, left + max(64, (right - left) // 16 * 16)


def inner_copy(editor, rgb):
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255.0
    with torch.no_grad():
        return np.rint(editor.back(editor.code(x))[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def cut_out(editor, picture, box, whole):
    """The part of the inner copy inside `box` (top, bottom, left, right): read on its own, or with all of the photo round it"""
    top, bottom, left, right = box
    if not whole:
        return inner_copy(editor, picture[top:bottom, left:right])
    h, w = picture.shape[:2]
    return inner_copy(editor, np.pad(picture, ((0, -h % 16), (0, -w % 16), (0, 0)), mode="edge"))[top:bottom, left:right]


def likeness(panel, rgb, row, real):
    """{recogniser: the highest likeness to you in any of its ways}"""
    best = {}
    for (name, way), code in panel.codes(rgb, row).items():
        best[name] = max(best.get(name, -1.0), float(code @ real[name, way]))
    return best


def main():
    runs = [Path(a) for a in sys.argv[1:] if "=" not in a]
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not runs or "out" not in extra or set(extra) - {"out", "threads", "longest", "readers", "travels", "whole"} or len({r.name for r in runs}) < len(runs):
        raise SystemExit(__doc__)
    torch.set_num_threads(int(extra.get("threads", 4)))
    longest, out, whole = int(extra.get("longest", 768)), Path(extra["out"]), extra.get("whole", "0") == "1"
    names = extra["readers"].split(",") if "readers" in extra else editors.here()
    travels = extra["travels"].split(",") if "travels" in extra else list(TRAVELS)
    out.mkdir(parents=True, exist_ok=True)
    panel, nets, begin = Panel(), editors.readers(names), time.time()
    plain, rows = {}, []  # the untouched photo's copies are made once per photo
    for run in runs:
        photo = int(json.loads((run / "results.json").read_text()).get("photo", 1))
        img = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
        picture = np.array(Image.open(run / f"photo{photo}_protected.png").convert("RGB"))
        first = panel.spot(img)
        if first is None:
            print(f"{run.name}: no face found in the untouched photo, left out", flush=True)
            continue
        real, apart, tiles, done = panel.codes(img, first), {n: [] for n in names}, [], len(rows)
        for travel in travels:
            before, after = (fitted(edited(p, travel, None), longest) for p in (img, picture))
            there = panel.spot(before, near=middle(np.asarray(first[:4]) * longest / max(img.shape[:2])))
            if there is None:
                print(f"{run.name}, {travel}: no face found even in the untouched photo, left out", flush=True)
                continue
            top, bottom, left, right = round_the_face(there, before.shape[:2])
            spot = moved(there, -left, -top)
            x, y, wide, high = (int(v) for v in spot[:4])
            for net in nets:
                if (photo, travel, net.name) not in plain:
                    copy = cut_out(net, before, (top, bottom, left, right), whole)
                    plain[photo, travel, net.name] = copy, likeness(panel, copy, spot, real)
                was, said = plain[photo, travel, net.name]
                now = cut_out(net, after, (top, bottom, left, right), whole)
                rows += [[run.name, travel, net.name, who, value, said[who]] for who, value in likeness(panel, now, spot, real).items()]
                gap = (now.astype(float) - was)[max(0, y) : y + high, max(0, x) : x + wide]
                apart[net.name].append(float(10 * np.log10(255.0 ** 2 / max(1e-9, np.square(gap).mean()))))
                if travel in SHOWN:
                    tiles.append((f"{net.name}, {travel}", before[top:bottom, left:right], was, after[top:bottom, left:right], now))
        mine, share = rows[done:], {}
        print(f"{run.name}: {time.time() - begin:.0f}s", flush=True)
        for name in names:
            knew = [r for r in mine if r[2] == name and r[5] >= panel.same[r[3]]]  # answers that are "the same person" for the untouched photo's copy
            kept = [r for r in knew if r[4] >= panel.same[r[3]]]
            by = "; ".join(f"{t} {sum(r[1] == t for r in kept)}/{sum(r[1] == t for r in knew)}" for t in travels)
            share[name] = [len(kept), len(knew)]
            print(f"    {name:6s} the inner copy still shows you in {len(kept):2d} of {len(knew):2d} answers ({by}); likeness {np.mean([r[4] for r in knew]) if knew else float('nan'):+.2f}, "
                  f"untouched {np.mean([r[5] for r in knew]) if knew else float('nan'):+.2f}; the copies are {np.mean(apart[name]):.1f} dB apart", flush=True)
        (out / f"{run.name}_copies.json").write_text(json.dumps({"rows": mine, "bars": panel.same, "apart": apart, "still you": share, "longest": longest, "whole photo read": whole}))
        if tiles:
            high, wide = tiles[0][1].shape[:2]
            sheet = Image.new("RGB", (4 * wide + 24, len(tiles) * (high + 22)), "white")
            pen = ImageDraw.Draw(sheet)
            for i, (label, *pictures) in enumerate(tiles):
                pen.text((4, i * (high + 22) + 4), f"{label}: the photo | its inner copy | the protected picture | its inner copy", fill="black")
                for j, p in enumerate(pictures):
                    sheet.paste(Image.fromarray(p[:high, :wide]), (j * (wide + 8), i * (high + 22) + 20))
            sheet.save(out / f"{run.name}_copies.jpg", quality=88)
    print(f"done in {time.time() - begin:.0f}s", flush=True)


if __name__ == "__main__":
    main()
