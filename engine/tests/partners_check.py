"""Do the practice partners of cloak/real/other_finders.py answer the way the usual runner does?

    python partners_check.py [photo=2] [threads=4]

All three already judge as .onnx files run by onnxruntime. Here both get the very same small photo.
Printed for each: how far the two answers are apart, how well its outline fits what the small finder
sees, the seconds a practice look takes, and whether the slope reaches the photo. Ends red when one
does not run, differs, misses the person or has lost its slope.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak.memory import give_back, held  # noqa: E402
from cloak.real import judges as J  # noqa: E402
from cloak.real import other_finders  # noqa: E402
from cloak.verify import edit  # noqa: E402


def match(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def usual(judge, fed):
    """Raw answer of the .onnx file in the usual runner, 0..1."""
    out = np.asarray(judge.session.run(None, {judge.entry: fed})[0], np.float32)
    out = out.reshape(-1, *out.shape[-2:])
    out = out[1] if judge.more.get("two") else out[0]
    return 1.0 / (1.0 + np.exp(-out)) if judge.squash else out


def main():
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if set(extra) - {"photo", "threads"} or any("=" not in a for a in sys.argv[1:]):
        raise SystemExit(__doc__)
    threads = int(extra.get("threads", 4))
    torch.set_num_threads(threads)
    img = R.load_photo(R.SAMPLES / R.PHOTOS[int(extra.get("photo", 2)) - 1])
    x, _, _, valid = edit(img, "nothing", R.BATTERY["nothing"], np.ones(img.shape[:2], bool), None, R.TEST_SIZE, R.DEVICE)
    h, w = int(valid.any(1).sum()), int(valid.any(0).sum())
    leaf = x[..., :h, :w]
    photo = Image.fromarray(np.rint(leaf[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    person = R.Finder().logits(x)[0, 0, :h, :w].numpy() > 0
    names, trouble = other_finders.here(), []
    print(f"here: {names} of {list(other_finders.KINDS)}", flush=True)
    for name in names:
        try:
            eye, judge = other_finders.KINDS[name](), J.judge(name, x, person, threads)
            small = eye.read(photo)
            with torch.no_grad():
                mine = torch.sigmoid(eye.score_at(small))[0, 0].numpy()
            theirs = usual(judge, eye.normal(small).numpy())
            if mine.shape != theirs.shape:
                raise AssertionError(f"one answer is {mine.shape}, the other {theirs.shape}")
            gap = np.abs(mine - theirs)
            same = match(mine > 0.5, theirs > 0.5)
            outline = np.asarray(Image.fromarray(mine).resize(photo.size, Image.BILINEAR)) > 0.5
            fits = match(outline, person)
            leaf_now = leaf.clone().requires_grad_(True)
            begin = time.time()
            raw = eye.score(leaf_now)
            raw.sum().backward()
            spent = time.time() - begin
            there = leaf_now.grad.abs().amax(1)[0]
            good = float(gap.mean()) < 0.01 and same > 0.97 and fits > 0.6 and bool(torch.isfinite(leaf_now.grad).all()) and float(there.max()) > 0
            print(f"    {name:11s} differs {gap.mean():.6f} on average, {gap.max():.4f} at most; the two outlines fit {same:.4f}; its outline fits the person {fits:.2f}; "
                  f"practice look {spent:.1f}s, answer {tuple(raw.shape)} from {float(raw.min()):.1f} to {float(raw.max()):.1f}, slope on "
                  f"{100 * float((there > 0).float().mean()):.0f}% of the photo{'' if good else '   <-- NOT RIGHT'}", flush=True)
            judge.close()
        except Exception:  # noqa: BLE001  the others are still worth a look
            good = False
            print(f"    {name:11s} does not run:", flush=True)
            traceback.print_exc(limit=8, file=sys.stdout)
        if not good:
            trouble.append(name)
        eye = judge = raw = None
        give_back()
        print(f"                {held()}", flush=True)
    print("all answer as the usual runner does" if names and not trouble else f"TROUBLE: {trouble or 'none of them is here'}", flush=True)
    raise SystemExit(1 if trouble or not names else 0)


if __name__ == "__main__":
    main()
