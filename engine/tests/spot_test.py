"""Is spot.c right, and how long does it take?

    python spot_test.py <library> <folder of looks> <photo or "-"> [reference]

1. The way back through a view (crop, another size, a JPEG on the way, mirrored): what the pixels of the photo are told must be
   what the pixels the AI saw were told, by the same shares. For every view without a JPEG: <what is seen, way> = <photo, way back>.
2. A view against the same thing done by PyTorch and by a real JPEG (reference; needs PyTorch and Pillow).
3. The time every AI takes, and the noise after some looks: within its limits, and the AIs' goals come down.
"""
from __future__ import annotations

import ctypes as C
import sys
import time

import numpy as np

from spot_c import Engine, library

FACTS = "top left h w seen_h seen_w mirrored sent sent_h sent_w dy dx quality at_y at_x".split()


def view(lib, photo, side, kind, plain, seed, way):
    h, w = photo.shape[1:]
    seen, back, about = np.zeros((3, side, side), np.float32), np.zeros_like(photo), (C.c_int * 15)()
    lib.spot_try_view(photo, h, w, side, kind, plain, 0.3, seed, seen, way, back, about)
    return seen, back, dict(zip(FACTS, about))


def ways_back(lib):
    rng, worst, most, kinds = np.random.default_rng(1), 0.0, 0.0, {}
    for seed in range(60):
        h, w = [(1024, 768), (683, 1024), (1024, 461), (1024, 1024)][seed % 4]
        kind, side = seed % 3, (320, 512, 256, 512)[seed // 3 % 4]
        # (pale and smooth, so that nothing is cut off at black or white)
        photo = np.float32(0.5) + 0.1 * rng.standard_normal((3, h, w), np.float32).clip(-2, 2)
        way = rng.standard_normal((3, side, side), np.float32)
        seen, back, facts = view(lib, photo, side, kind, 0.1, seed, way)
        way[:, facts["seen_h"] :], way[:, :, facts["seen_w"] :] = 0, 0
        # the picture is straight in its pixels: seen = A photo, so <A photo, way> = <photo, A' way>, up to what a JPEG rounds off
        one, other = float((seen.astype(np.float64) * way).sum()), float((photo.astype(np.float64) * back).sum())
        off = abs(one - other) / float(np.linalg.norm(seen - 0.5) * np.linalg.norm(way))
        kinds[("whole", "piece", "stretched")[kind] + (", sent" if facts["sent"] else "") + (", mirrored" if facts["mirrored"] else "")] = facts
        if facts["sent"]:
            most = max(most, off)
        else:
            worst = max(worst, off)
    print(f"60 views, {len(kinds)} kinds: the way back is off by {worst:.1e} without a JPEG, {most:.1e} with one", flush=True)
    if worst > 1e-5 or most > 2e-2:
        raise SystemExit("the way back is wrong")


def like_torch(lib):
    import io

    import torch
    import torch.nn.functional as F
    from PIL import Image

    small = torch.rand(1, 3, 40, 30, generator=torch.Generator().manual_seed(3))
    photo = F.interpolate(small, size=(1024, 768), mode="bicubic").clamp(0, 1)
    apart, seen_sent = 0.0, 0
    for seed in range(100, 130):
        side = 512
        seen, _, f = view(lib, photo[0].numpy().copy(), side, seed % 3, 0.2, seed, np.zeros((3, side, side), np.float32))
        part = photo[..., f["top"] : f["top"] + f["h"], f["left"] : f["left"] + f["w"]]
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
        right = F.interpolate(part, size=(f["seen_h"], f["seen_w"]), mode="bicubic", antialias=True).clamp(0, 1)
        right = (right.flip(-1) if f["mirrored"] else right)[0].numpy()
        far = np.abs(seen[:, : f["seen_h"], : f["seen_w"]] - right).mean()
        if not loose:
            apart = max(apart, float(far))
        elif far > 0.01:
            raise SystemExit(f"a sent view is {far:.3f} away from a real JPEG: {f}")
    print(f"views like PyTorch's: {apart:.1e} apart; {seen_sent} sent ones like a real JPEG", flush=True)
    if apart > 1e-4 or not seen_sent:
        raise SystemExit("the views are wrong")


def main():
    lib = library(sys.argv[1])
    ways_back(lib)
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
        done = engine.paint(photo, 1.0, 5, lambda who, k, all: times.append(time.time()) or 0)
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
