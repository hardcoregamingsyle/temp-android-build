"""Do the finders of cloak/real/crowd.py answer the way their makers' own programs do?

    python crowd_check.py [photo=2] [threads=4]

Each one reads an untouched sample photo twice: through crowd.py, and through its makers' own steps
from beginning to end (for two of them those of the transformers package). Printed for each: the
largest or average difference, how well its outline fits what the small finder sees, the seconds an
answer takes, and for the three that are practised on whether the slope reaches the photo.
Ends red when one does not run, differs, misses the person or has lost its slope.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak.memory import give_back, held  # noqa: E402
from cloak.real import crowd  # noqa: E402
from cloak.verify import edit  # noqa: E402


def match(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def stretched(t):
    return (t - t.min()) / (t.max() - t.min() + 1e-8)


def big(answer, photo):
    return np.asarray(Image.fromarray(np.asarray(answer, np.float32)).resize(photo.size, Image.BILINEAR))


@torch.no_grad()
def tracer(eye, photo):
    x = eye.read(photo)
    own, mine = eye.net(eye.normal(x))[0], torch.sigmoid(eye.score_at(x))
    r, rows = 16, 80
    slow = torch.tensor([[1.0 if np.sqrt((i - rows / 2) ** 2 + (j - rows / 2) ** 2) < r else 0.0 for j in range(rows)] for i in range(rows)])
    if not torch.equal(slow, crowd.disc(rows, rows, r)):
        raise AssertionError("the disc is not the one its own loop makes")
    return float((own - mine).abs().max()), 1e-4


@torch.no_grad()
def inspyrenet(eye, photo):
    x = eye.read(photo)
    return float((eye.net.forward_inference(eye.normal(x)) - stretched(torch.sigmoid(eye.score_at(x)))).abs().max()), 1e-4


@torch.no_grad()
def ben2(eye, photo):
    alpha = np.asarray(eye.net.inference(photo.copy()).getchannel("A"), np.float32) / 255.0
    mine = eye.sure(photo)
    return float(np.abs(alpha - big((mine - mine.min()) / (mine.max() - mine.min()), photo)).mean()), 0.01


@torch.no_grad()
def eomt(eye, photo):
    from transformers import EomtImageProcessor

    steps = EomtImageProcessor(do_resize=True, size={"shortest_edge": 640, "longest_edge": 640}, do_pad=True, do_split_image=False, resample=2)
    fed = steps(images=photo, return_tensors="pt")["pixel_values"]
    small = eye.read(photo)
    whole = eye.normal(F.pad(small, (0, 640 - small.shape[-1], 0, 640 - small.shape[-2])))
    if fed.shape != whole.shape or float((fed - whole).abs().mean()) > 0.03:
        raise AssertionError(f"its makers feed it {tuple(fed.shape)}, here it gets {tuple(whole.shape)}, average difference {float((fed - whole).abs().mean()) if fed.shape == whole.shape else 'none'}")
    parts = steps.post_process_panoptic_segmentation(eye.net(pixel_values=fed), target_sizes=[(photo.height, photo.width)])[0]
    people = [p["id"] for p in parts["segments_info"] if p["label_id"] == eye.person]
    return 1.0 - match(np.isin(parts["segmentation"].numpy(), people), big(eye.sure(photo), photo) > 0.5), 0.1


@torch.no_grad()
def rfdetr(eye, photo):
    from transformers import RfDetrImageProcessor

    steps = RfDetrImageProcessor(size={"height": 384, "width": 384}, do_pad=False, resample=2)
    fed = steps(images=photo, return_tensors="pt")["pixel_values"]
    if float((fed - eye.normal(eye.read(photo))).abs().mean()) > 0.03:
        raise AssertionError("its makers feed it another picture")
    found = steps.post_process_instance_segmentation(eye.net(pixel_values=fed), threshold=0.5, target_sizes=[(photo.height, photo.width)], return_binary_maps=True)[0]
    people = np.zeros((photo.height, photo.width), bool)
    for part, about in zip(found["segmentation"], found["segments_info"]):
        people |= np.asarray(part).astype(bool) & (about["label_id"] == eye.person)
    return 1.0 - match(people, big(eye.sure(photo), photo) > 0.5), 0.1


THEIRS = dict(tracer=tracer, inspyrenet=inspyrenet, eomt=eomt, ben2=ben2, rfdetr=rfdetr)


def main():
    extra = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if set(extra) - {"photo", "threads"} or any("=" not in a for a in sys.argv[1:]):
        raise SystemExit(__doc__)
    torch.set_num_threads(int(extra.get("threads", 4)))
    img = R.load_photo(R.SAMPLES / R.PHOTOS[int(extra.get("photo", 2)) - 1])
    x, _, _, valid = edit(img, "nothing", R.BATTERY["nothing"], np.ones(img.shape[:2], bool), None, R.TEST_SIZE, R.DEVICE)
    h, w = int(valid.any(1).sum()), int(valid.any(0).sum())
    leaf = x[..., :h, :w]
    photo = Image.fromarray(np.rint(leaf[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    person = R.Finder().logits(x)[0, 0, :h, :w].numpy() > 0
    trouble, start = [], time.time()
    for name in crowd.JUDGES:
        try:
            eye = crowd.JUDGES[name]()
            begin = time.time()
            fits = match(big(eye.sure(photo), photo) > 0.5, person)
            spent = time.time() - begin
            gap, most = THEIRS[name](eye, photo)
            line, good = f"differs {gap:.5f} from its makers' way (at most {most}), outline fits {fits:.2f}, {spent:.1f}s an answer", gap <= most and fits > 0.6
            if name in crowd.KINDS:
                mine = leaf.clone().requires_grad_(True)
                begin = time.time()
                raw = eye.score(mine)
                raw.sum().backward()
                there = mine.grad.abs().amax(1)[0]
                line += f"; practice look {time.time() - begin:.1f}s, answer {tuple(raw.shape)} from {float(raw.min()):.1f} to {float(raw.max()):.1f}, slope on {100 * float((there > 0).float().mean()):.0f}% of the photo"
                good &= bool(torch.isfinite(mine.grad).all()) and float(there.max()) > 0
            print(f"    {name:11s} {line}{'' if good else '   <-- NOT RIGHT'}", flush=True)
        except Exception:  # noqa: BLE001  the others are still worth a look
            good = False
            print(f"    {name:11s} does not run:", flush=True)
            traceback.print_exc(limit=6, file=sys.stdout)
        if not good:
            trouble.append(name)
        eye = None
        give_back()
        print(f"                {time.time() - start:.0f}s{held()}", flush=True)
    print("all five answer as their makers' programs do" if not trouble else f"TROUBLE: {trouble}", flush=True)
    sys.exit(1 if trouble else 0)


if __name__ == "__main__":
    main()
