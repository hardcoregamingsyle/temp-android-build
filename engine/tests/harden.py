"""Toughens a practice AI a little, so that noise made on it also works on AIs it never met.

    python harden.py <model> <photos folder> <out folder> minutes=150 [reach=2] [rate=2e-5]
                     [replays=4] [threads=4] [seed=0] [check=8] [start=<file>]

Why. Every cut-out AI can be upset by faint patterns that mean nothing to any other AI. Noise
practised on it leans on exactly those, so it does not carry over. An AI retrained until such
patterns hardly move it can only be fooled by what matters to every AI: outlines, shading,
shapes (Springer et al. 2021, "A little robustness goes a long way").

How. Only the image reader is retrained, one photo at a time. A nudge of at most `reach` steps of
255 is grown that moves the reader's inner picture as far as it can; the reader is corrected so
that its inner picture stays what the ORIGINAL reader sees in the untouched photo (Schlarmann et
al. 2024). One pass back through the model gives both the next nudge and the next correction
("free" adversarial training, Shafahi et al. 2019), `replays` times per photo. No labels are
needed and the rest of the AI stays as it was.

A "main subject" finder (u2netp, u2net, isnet) is retrained whole; its "inner picture" is its answer,
how sure it is of every spot.

The first `check` photos are never trained on. At the end they tell how far a nudge of 2 steps
moves the inner picture before and after, and whether the AI still cuts people out the same way.

<photos folder> holds the photos and list.json: [{"file": name, "boxes": [[left, top, right,
bottom], ...]}, ...], the boxes round people, as shares of the photo.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cloak.engine import to_canvas  # noqa: E402
from cloak.real import hard  # noqa: E402
from cloak.real.base import load_state, resize  # noqa: E402
from cloak.real.u2netp import Finder  # noqa: E402

CANVAS = 1024
CHECK_REACH = 2.0 / 255


def read(path, rng=None):
    """(canvas, where the photo is on it, its height and width there); with `rng`: mirrored and cropped at random"""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if rng is not None:
        if rng.random() < 0.5:
            img = ImageOps.mirror(img)
        if rng.random() < 0.6:
            share = 0.45 + 0.5 * rng.random()
            w, h = round(img.width * share), round(img.height * share)
            left, top = int(rng.integers(0, img.width - w + 1)), int(rng.integers(0, img.height - h + 1))
            img = img.crop((left, top, left + w, top + h))
    return to_canvas(np.asarray(img), CANVAS)


def maps(model, x, extent):
    """The inner picture(s) the rest of the AI works from; for a finder its raw answer, flattened where it is very sure."""
    if isinstance(model, Finder):
        h, w = extent
        return [torch.tanh(model.score_at(resize(x[..., :h, :w], (model.side, model.side))) / 4)]
    return model.feature_maps(model._reading(x, extent))


def apart(now, then):
    """How far the inner picture is from what it should be: 0 = the same, 1 = as far off as an empty one."""
    return sum((a - b).pow(2).mean() / b.pow(2).mean() for a, b in zip(now, then)) / len(then)


def pushed(model, x, valid, extent, goal, rounds=4, reach=CHECK_REACH):
    """How far the worst nudge found in `rounds` tries moves the inner picture."""
    nudge = (2 * torch.rand_like(x) - 1) * reach * valid
    for _ in range(rounds):
        leaf = (x + nudge).clamp(0, 1).requires_grad_(True)
        (pull,) = torch.autograd.grad(apart(maps(model, leaf, extent), goal), leaf)
        nudge = (nudge + 0.6 * reach * pull.sign()).clamp(-reach, reach) * valid
    with torch.no_grad():
        return float(apart(maps(model, (x + nudge).clamp(0, 1), extent), goal))


def examine(before, after, folder, photos):
    """Averages over photos never trained on."""
    rows = []
    for item in photos:
        x, valid, extent = read(folder / item["file"])
        with torch.no_grad():
            goal = maps(before, x, extent)
            calm = float(apart(maps(after, x, extent), goal))
            same = []
            for left, top, right, bottom in item["boxes"][:1]:
                sx, sy = extent[1] / CANVAS, extent[0] / CANVAS
                box = (left * sx, top * sy, right * sx, bottom * sy)
                a, b = (m.logits(x, None, box)[0, 0] > 0 for m in (before, after))
                same.append(float((a & b).sum() / (a | b).sum().clamp(min=1)))
                before._seen = after._seen = None
        rows.append((calm, pushed(before, x, valid, extent, goal), pushed(after, x, valid, extent, goal), float(np.mean(same)) if same else math.nan))
    calm, was, now, same = np.nanmean(np.array(rows, dtype=float), axis=0)
    return {"untouched photo: inner picture off by": calm, "nudged by 2: before": was, "nudged by 2: after": now, "same cut-out for a box (1 = identical)": same}


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    name, folder, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    extra = dict(a.split("=", 1) for a in sys.argv[4:])
    if set(extra) - {"minutes", "reach", "rate", "replays", "threads", "seed", "check", "start"}:
        raise SystemExit(__doc__)
    minutes, reach, rate = float(extra.get("minutes", 150)), float(extra.get("reach", 2)) / 255, float(extra.get("rate", 2e-5))
    replays, seed, check = int(extra.get("replays", 4)), int(extra.get("seed", 0)), int(extra.get("check", 8))
    torch.set_num_threads(int(extra.get("threads", 4)))
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    kind = {**hard.KINDS, **hard.FINDERS}[name]
    teacher, student = kind(), kind()
    reader = student.net if name in hard.FINDERS else student.net.image_encoder
    if "start" in extra:
        reader.load_state_dict(load_state(extra["start"]), strict=True)
    photos = json.loads((folder / "list.json").read_text())
    kept_out, train = photos[:check], photos[check:]
    # (TinyViT keeps a ready-made copy of its attention biases while it is not in training
    # mode, and training mode would change its batch statistics: those biases stay as they are)
    moving = [p for n, p in reader.named_parameters() if "attention_biases" not in n]
    for p in moving:
        p.requires_grad_(True)
    print(f"{name}: {sum(p.numel() for p in moving) / 1e6:.1f} million numbers to adjust, {len(train)} photos, "
          f"nudges up to {reach * 255:g}, {minutes:g} minutes, {replays} turns per photo", flush=True)
    opt = torch.optim.AdamW(moving, lr=rate, betas=(0.9, 0.99), weight_decay=0.0)
    steady = [p.detach().clone() for p in moving]  # a running average of the reader: that is what is kept
    begin, turns, typical, seen, first, last = time.time(), 0, None, 0, [], []
    order = []
    while (done := (time.time() - begin) / (60 * minutes)) < 1:
        if not order:
            order = [int(i) for i in rng.permutation(len(train))]
        x, valid, extent = read(folder / train[order.pop()]["file"], rng)
        with torch.no_grad():
            goal = maps(teacher, x, extent)
        nudge = (2 * torch.rand_like(x) - 1) * reach * valid
        for turn in range(replays):
            leaf = (x + nudge).clamp(0, 1).requires_grad_(True)
            loss = apart(maps(student, leaf, extent), goal)
            loss.backward()
            value = float(loss.detach())
            if not math.isfinite(value) or (turns > 40 and np.mean(first[-5:]) > 1.5):
                raise SystemExit(f"it fell apart after {turns} turns (off by {value:.2f}, {np.mean(first[-5:] or [math.nan]):.2f} after random nudges)")
            size = float(torch.nn.utils.clip_grad_norm_(moving, 3 * typical if typical else math.inf))
            typical = size if typical is None else 0.95 * typical + 0.05 * min(size, 3 * typical)
            for group in opt.param_groups:
                group["lr"] = rate * min(1.0, done / 0.03 + 0.02) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, done))))
            opt.step()
            opt.zero_grad(set_to_none=True)
            nudge = (nudge + reach * leaf.grad.sign()).clamp(-reach, reach) * valid
            turns += 1
            with torch.no_grad():
                share = 1 - min(0.998, (1 + turns) / (10 + turns))
                for kept, p in zip(steady, moving):
                    kept.lerp_(p, share)
            if turn == 0:
                first.append(value)
            elif turn == replays - 1:
                last.append(value)
        seen += 1
        if seen in (1, 3, 10) or seen % 25 == 0:
            print(f"  {time.time() - begin:6.0f}s  photo {seen}, {turns} turns: off by {np.mean(first[-25:]):.3f} after a random nudge, "
                  f"{np.mean(last[-25:] or [math.nan]):.3f} after the last one", flush=True)
    with torch.no_grad():
        for kept, p in zip(steady, moving):
            p.copy_(kept)
    for p in moving:
        p.requires_grad_(False)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().clone() for k, v in reader.state_dict().items()}, out / f"{name}.pt")
    found = examine(teacher, student, folder, kept_out)
    found |= {"model": name, "started from": extra.get("start", "the original"), "photos": seen, "turns": turns, "reach": reach * 255, "rate": rate, "minutes": round((time.time() - begin) / 60, 1),
              "off after a random nudge, start and end": [float(np.mean(first[:25])), float(np.mean(first[-25:]))],
              "off after the last nudge, start and end": [float(np.mean(last[:25] or [math.nan])), float(np.mean(last[-25:] or [math.nan]))]}
    (out / f"{name}.json").write_text(json.dumps(found, indent=1))
    print(json.dumps(found, indent=1), flush=True)


if __name__ == "__main__":
    main()
