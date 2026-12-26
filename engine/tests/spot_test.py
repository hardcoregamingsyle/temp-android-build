"""Is spot.c right, and how long does it take?

    python spot_test.py <library> <folder of looks> <photo or "-"> [reference]

1. The way back through a view (crop, another size, a JPEG on the way, mirrored, turned, framed): what the pixels of the photo
   are told must be what the pixels the AI saw were told, by the same shares. For every view without a JPEG:
   <what is seen - what is seen of a black photo, way> = <photo, way back>.
   And what an AI is asked: the person must lie where the picture shows them, the clicks on them, the boxes round them.
2. A view against the same thing done by PyTorch and by a real JPEG (reference; needs PyTorch and Pillow).
3. The time every AI takes, and the noise after some looks: within its limits, and the AIs' goals come down.
"""
from __future__ import annotations

import ctypes as C
import math
import sys
import time

import numpy as np

from spot_c import Engine, library

FACTS = "top left h w seen_h seen_w mirrored sent sent_h sent_w dy dx quality at_y at_x moved angle corner pad_l pad_r pad_t pad_b frame_r frame_g frame_b piece_top piece_left piece_h piece_w".split()


GRID, CELLS = 32, 128  # as in spot.c
EVERYWHERE = np.ones((GRID, GRID), np.float32)


def view(lib, photo, side, kind, plain, seed, way, people=EVERYWHERE):
    h, w = photo.shape[1:]
    seen, back, about, asked = np.zeros((3, side, side), np.float32), np.zeros_like(photo), (C.c_int * len(FACTS))(), np.zeros(2 * CELLS**2 + 32 + 8, np.float32)
    answer = lib.spot_try_view(photo, h, w, side, kind, plain, 0.3, seed, seen, way, back, about, people.copy(), asked)
    if answer < 0:
        raise SystemExit("a pixel was told something and not counted" if answer == -2 else "no memory")
    facts = dict(zip(FACTS, about))
    facts["asked"] = asked[: CELLS**2].reshape(CELLS, CELLS), asked[CELLS**2 : 2 * CELLS**2].reshape(CELLS, CELLS), asked[2 * CELLS**2 :][:32].reshape(16, 2), asked[-8:].reshape(2, 4)
    return seen, back, facts


def what_is_asked(lib):
    """The photo shows the person as white on black; so white is where they must be, however the photo was cut and turned."""
    worst, clicks_off, boxes_off, middles = 1.0, 0, 0.0, 0
    for seed in range(60):
        h, w = [(1024, 768), (683, 1024), (1024, 461), (1024, 1024)][seed % 4]
        ys, xs = (np.arange(GRID) + 0.5) / GRID, (np.arange(GRID) + 0.5) / GRID
        cy, cx = 0.3 + 0.4 * (seed * 7 % 10) / 10, 0.3 + 0.4 * (seed * 3 % 10) / 10
        people = (1 - ((ys[:, None] - cy) / 0.3) ** 2 - ((xs[None] - cx) / 0.15) ** 2).astype(np.float32)
        fine = lambda n, m: (np.clip((np.arange(n) + 0.5) * m / n - 0.5, 0, m - 1))  # noqa: E731
        y, x = fine(h, GRID), fine(w, GRID)
        a, l = np.minimum(y.astype(int), GRID - 2), np.minimum(x.astype(int), GRID - 2)
        fy, fx = (y - a)[:, None], (x - l)[None]
        large = (1 - fy) * ((1 - fx) * people[a][:, l] + fx * people[a][:, l + 1]) + fy * ((1 - fx) * people[a + 1][:, l] + fx * people[a + 1][:, l + 1])
        photo = np.repeat((large > 0).astype(np.float32)[None], 3, 0)
        kind, side = seed % 3, (512, 256)[seed // 3 % 2]
        nothing = np.zeros((3, side, side), np.float32)
        seen, _, facts = view(lib, photo, side, kind, 0.1, seed, nothing, people)
        bare = view(lib, np.zeros_like(photo), side, kind, 0.1, seed, nothing, people)[0]  # (frames and corners may be white too)
        you, inside, clicks, boxes = facts["asked"]
        k = side // CELLS
        white = (seen[0] - bare[0]).reshape(CELLS, k, CELLS, k).mean((1, 3)) > 0.5
        white[-(-facts["seen_h"] // k) :], white[:, -(-facts["seen_w"] // k) :] = False, False
        if white.sum() > 300:
            worst = min(worst, float((white & (you > 0)).sum() / (white | (you > 0)).sum()))
        assert abs(int(inside.sum()) - round(facts["seen_h"] / k) * round(facts["seen_w"] / k)) <= CELLS * 2, facts
        if you.any():
            at = np.clip((clicks * CELLS).astype(int), 0, CELLS - 1)
            clicks_off += int((you[at[:, 1], at[:, 0]] == 0).sum())
            rows, across = np.nonzero(you.any(1))[0], np.nonzero(you.any(0))[0]
            right = np.array([across[0], rows[0], across[-1] + 1, rows[-1] + 1]) / CELLS
            boxes_off = max(boxes_off, float(np.abs(boxes[0] - right).max()))
            middles += int(np.abs(clicks[10] - (right[:2] + right[2:]) / 2).max() < 0.15)
    print(f"what is asked: the person lies where the picture shows them ({worst:.2f} alike at worst), {clicks_off} of 960 clicks beside them, the careful box off by at most {boxes_off:.3f}, the first of the careful clicks near the middle in {middles} of 60", flush=True)
    if worst < 0.9 or clicks_off or boxes_off > 0.03 or middles < 45:
        raise SystemExit("the questions are wrong")


def ways_back(lib):
    rng, worst, most, kinds, placed = np.random.default_rng(1), 0.0, 0.0, {}, 0
    for seed in range(60):
        h, w = [(1024, 768), (683, 1024), (1024, 461), (1024, 1024)][seed % 4]
        kind, side = seed % 3, (320, 512, 256, 512)[seed // 3 % 4]
        # (pale and smooth, so that nothing is cut off at black or white)
        photo = np.float32(0.5) + 0.1 * rng.standard_normal((3, h, w), np.float32).clip(-2, 2)
        way = rng.standard_normal((3, side, side), np.float32)
        seen, back, facts = view(lib, photo, side, kind, 0.1, seed, way)
        bare = view(lib, np.zeros_like(photo), side, kind, 0.1, seed, way)[0]  # what frames and corners bring in by themselves
        way[:, facts["seen_h"] :], way[:, :, facts["seen_w"] :] = 0, 0
        # the picture is straight in its pixels: seen = A photo + b, so <A photo, way> = <photo, A' way>, up to what a JPEG rounds off
        one, other = float(((seen.astype(np.float64) - bare) * way).sum()), float((photo.astype(np.float64) * back).sum())
        off = abs(one - other) / float(np.linalg.norm(seen - 0.5) * np.linalg.norm(way))
        kinds[("whole", "piece", "stretched")[kind] + (", sent" if facts["sent"] else "") + (", mirrored" if facts["mirrored"] else "")
              + (", turned" if facts["angle"] else "") + (", framed" if facts["pad_l"] + facts["pad_r"] + facts["pad_t"] + facts["pad_b"] else "")] = facts
        if facts["moved"] and kind:  # a piece of a framed picture: the AI is told where it lies in THAT picture, in 32nds
            high, wide = facts["h"] + facts["pad_t"] + facts["pad_b"], facts["w"] + facts["pad_l"] + facts["pad_r"]
            if facts["piece_h"] < high or facts["piece_w"] < wide:  # (not the whole of it at half the size)
                up, across = ((high, wide) if kind == 2 else (max(high, wide), max(high, wide)))
                right = min(round(facts["at_y"] * up / 32), high - facts["piece_h"]), min(round(facts["at_x"] * across / 32), wide - facts["piece_w"])
                if (facts["piece_top"], facts["piece_left"]) != right:
                    raise SystemExit(f"the AI is told the wrong place of its piece: {facts}")
                placed += 1
        if facts["sent"]:
            most = max(most, off)
        else:
            worst = max(worst, off)
    print(f"60 views, {len(kinds)} kinds ({sum('turned' in k for k in kinds)} turned, {sum('framed' in k for k in kinds)} framed): the way back is off by {worst:.1e} without a JPEG, {most:.1e} with one", flush=True)
    if not any("turned" in k for k in kinds) or not any("framed" in k for k in kinds) or not placed:
        raise SystemExit("no turned or framed view was tried")
    if worst > 1e-5 or most > 2e-2:
        raise SystemExit("the way back is wrong")


def moved(part, f):
    """The turn and the frame of one view, as PyTorch makes them (engine/cloak/finder_pass.py)."""
    import torch
    import torch.nn.functional as F

    if f["mirrored"]:
        part = part.flip(-1)
    if f["angle"]:
        h, w = part.shape[-2:]
        cos, sin = math.cos(f["angle"] / 1e6), math.sin(f["angle"] / 1e6)
        grid = F.affine_grid(torch.tensor([[[cos, -sin * h / w, 0.0], [sin * w / h, cos, 0.0]]], dtype=part.dtype), (1, 1, h, w), align_corners=False)
        inside = F.grid_sample(torch.ones(1, 1, h, w), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        part = F.grid_sample(part, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + (1 - inside) * f["corner"]
    left, right, top, bottom = (f[k] for k in ("pad_l", "pad_r", "pad_t", "pad_b"))
    h, w = part.shape[-2:]
    framed = (torch.tensor([f["frame_r"], f["frame_g"], f["frame_b"]], dtype=part.dtype) / 1e6).view(1, 3, 1, 1).expand(1, 3, h + top + bottom, w + left + right).clone()
    framed[..., top : top + h, left : left + w] = part
    return framed[..., f["piece_top"] : f["piece_top"] + f["piece_h"], f["piece_left"] : f["piece_left"] + f["piece_w"]]


def like_torch(lib):
    import io

    import torch
    import torch.nn.functional as F
    from PIL import Image

    small = torch.rand(1, 3, 40, 30, generator=torch.Generator().manual_seed(3))
    photo = F.interpolate(small, size=(1024, 768), mode="bicubic").clamp(0, 1)
    apart, seen_sent, moves = 0.0, 0, 0
    for seed in range(100, 130):
        side = 512
        seen, _, f = view(lib, photo[0].numpy().copy(), side, seed % 3, 0.2, seed, np.zeros((3, side, side), np.float32))
        part = photo[..., f["top"] : f["top"] + f["h"], f["left"] : f["left"] + f["w"]]
        if f["moved"]:
            part = moved(part, f)
        if f["sent"]:
            part = F.interpolate(part, size=(f["sent_h"], f["sent_w"]), mode="bicubic", antialias=True).clamp(0, 1)
        if f["sent"] and f["dy"] == 0 and f["dx"] == 0 or f["sent"] and seen_sent < 12:
            y = F.pad(part, (f["dx"], (-(f["sent_w"] + f["dx"])) % 16, f["dy"], (-(f["sent_h"] + f["dy"])) % 16), mode="replicate")
            data = io.BytesIO()
            Image.fromarray((y[0].permute(1, 2, 0) * 255).round().byte().numpy()).save(data, "JPEG", quality=round(f["quality"] / 1000), subsampling=2)
            y = torch.from_numpy(np.array(Image.open(data))).permute(2, 0, 1)[None].float() / 255
            part, seen_sent, loose = y[..., f["dy"] : f["dy"] + f["sent_h"], f["dx"] : f["dx"] + f["sent_w"]], seen_sent + 1, True
        elif f["sent"]:
            continue
        else:
            loose = False
        right = F.interpolate(part, size=(f["seen_h"], f["seen_w"]), mode="bilinear", antialias=True).clamp(0, 1)
        right = (right.flip(-1) if f["mirrored"] and not f["moved"] else right)[0].numpy()
        far = np.abs(seen[:, : f["seen_h"], : f["seen_w"]] - right).mean()
        moves += f["moved"]
        if not loose:
            apart = max(apart, float(far))
        elif far > 0.01:
            raise SystemExit(f"a sent view is {far:.3f} away from a real JPEG: {f}")
    print(f"views like PyTorch's: {apart:.1e} apart ({moves} turned or framed); {seen_sent} sent ones like a real JPEG", flush=True)
    if apart > 1e-4 or not seen_sent or not moves:
        raise SystemExit("the views are wrong")


def main():
    lib = library(sys.argv[1])
    ways_back(lib)
    what_is_asked(lib)
    if "reference" in sys.argv[4:]:
        like_torch(lib)
    if sys.argv[3] == "-":
        rng = np.random.default_rng(0)
        photo = np.kron(rng.integers(30, 220, (100, 75, 3)), np.ones((40, 40, 1))).astype(np.uint8)
    else:
        from PIL import Image

        photo = np.asarray(Image.open(sys.argv[3]).convert("RGB"))
    from pathlib import Path

    names = sorted(f.stem.removeprefix("look_") for f in Path(sys.argv[2]).glob("look_*.onnx"))
    for name in names:
        began = time.time()
        engine = Engine(f"c={sys.argv[1]};in={sys.argv[2]};ais={name};looks=8")
        ready = time.time() - began
        times = [time.time()]
        try:
            done = engine.paint(photo, 1.0, 5, lambda who, k, all: times.append(time.time()) or 0)
        except RuntimeError as e:
            if "no AI here makes noise" not in str(e):
                raise
            print(f"{name}: ready in {ready:.1f} s, it only says where people are", flush=True)
            engine.close()
            continue
        far = done.astype(int) - photo
        print(f"{name}: ready in {ready:.1f} s, a look takes {np.median(np.diff(times[1:])):.2f} s, the photo {engine.took[0]:.1f} s; noise {10 * np.log10(255**2 / np.square(far).mean()):.1f} dB, at most {np.abs(far).max()} of 255", flush=True)
        if np.abs(far).max() > 17 or not far.any():
            raise SystemExit("the noise is out of its limits, or there is none")
        again = engine.paint(photo, 1.0, 5)
        print(f"   the same seed gives the same picture: {bool((again == done).all())}; stopped half way: ", end="")
        try:
            engine.paint(photo, 1.0, 5, lambda who, k, all: k == 3)
            raise SystemExit("it did not stop")
        except RuntimeError as e:
            print(e, flush=True)
        engine.close()


if __name__ == "__main__":
    main()
