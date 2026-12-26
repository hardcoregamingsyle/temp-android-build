"""Does the phone's C code (app/native/painter.c) draw the same picture as the Python it was written after?

    python painter_phone.py <the C code as a library> [painter.pt] [photo ...] [threads=4] [skin=0] [kinds=1] [level=0] [mix=0] [silent=0]

Without a painter one with random numbers is used (a hard case: its noise is loud everywhere).
The photos are the public samples and made-up pictures of awkward sizes. Also tried: strengths,
rows with spare bytes at the end, a damaged file, a photo no thicker than a thread, one hand or
many. Prints how long the C code takes, too.
"""
from __future__ import annotations

import ctypes
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import painter_export  # noqa: E402
from cloak import painter  # noqa: E402

THREADS = 4


class Phone:
    def __init__(self, library, file):
        self.c = ctypes.CDLL(str(Path(library).resolve()))
        self.c.painter_open.restype, self.c.painter_open.argtypes = ctypes.c_void_p, (ctypes.c_char_p, ctypes.c_size_t)
        self.c.painter_close.argtypes = (ctypes.c_void_p,)
        self.c.painter_paint.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_float, ctypes.c_uint64, ctypes.c_int)
        self.bytes = Path(file).read_bytes()
        self.net = self.c.painter_open(self.bytes, len(self.bytes))
        assert self.net, "the C code does not take the file"

    def paint(self, rgb, more=1.0, threads=THREADS, spare=0, seed=0):
        """(the picture, seconds, what it answered); `spare`: unused bytes at the end of every row"""
        h, w = rgb.shape[:2]
        rows = np.full((h, w * 4 + spare), 77, np.uint8)
        rows[:, : w * 4].reshape(h, w, 4)[..., :3] = rgb
        began = time.time()
        said = self.c.painter_paint(self.net, rows.ctypes.data, w, h, rows.shape[1], more, seed, threads)
        took = time.time() - began
        seen = rows[:, : w * 4].reshape(h, w, 4)
        assert (seen[..., 3] == 77).all() and (rows[:, w * 4 :] == 77).all(), "it wrote where it should not"
        return seen[..., :3].copy(), took, said


def made_up(h, w, seed):
    """A picture with smooth places, stripes and grain."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = 128 + 90 * np.sin(x / (w / 7)) * np.cos(y / (h / 5)) + (x > w / 2) * rng.normal(0, 25, (h, w)) + ((y // 9) % 2) * (y > h * 0.7) * 40
    return np.clip(base[..., None] + np.array([0, 15, -25]), 0, 255).astype(np.uint8)


def main():
    global THREADS
    words = [a for a in sys.argv[1:] if "=" not in a]
    given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    THREADS = int(given.get("threads", THREADS))
    torch.set_num_threads(THREADS)
    folder = Path(tempfile.mkdtemp())
    if len(words) > 1 and words[1].endswith(".pt"):
        net, photos = painter.load(words[1])[0], words[2:]
    else:
        torch.manual_seed(5)
        net, photos = painter.Painter(**{k: int(given.get(k, d)) for k, d in (("skin", 0), ("kinds", 1), ("level", 0), ("mix", 0))}), words[1:]
        with torch.no_grad():
            net.leave.weight.normal_(0, 0.02 if net.bank is not None else 0.05)
            if "silent" in given:
                net.leave.weight.zero_()
            net.wall.normal_(0, 1)
            if net.skin is not None:
                net.skin.normal_(0, 1)
        painter.save(net, folder / "random.pt")
        net = painter.load(folder / "random.pt")[0]
    size = painter_export.write(net, folder / "painter.bin")
    phone = Phone(words[0], folder / "painter.bin")
    print(f"the file is {size / 1e6:.1f} MB")
    pictures = [(Path(p).name[:24], np.asarray(Image.open(p).convert("RGB"))) for p in photos]
    pictures += [(f"made up {w}x{h}", made_up(h, w, i)) for i, (h, w) in enumerate([(768, 1024), (1024, 577), (1333, 1000), (700, 500), (4000, 3000), (1600, 200), (3000, 3000)])]
    worst = 0.0
    for i, (name, rgb) in enumerate(pictures):
        more = (1.0, 0.7, 1.4)[i % 3]
        seed = (0, 2**64 - 1, 1234567890123456789, 987654321)[i % 4]
        want = painter.paint(net, rgb, more, seed)
        got, took, said = phone.paint(rgb, more, spare=(0, 36)[i % 2], seed=seed)
        assert said == 0, f"{name}: it answered {said}"
        gap = np.abs(want.astype(int) - got.astype(int))
        off = float((gap > 0).mean())
        worst = max(worst, off)
        print(f"{name} (strength {more}): {took:.2f} s; differs in {100 * off:.2f} in 100 numbers, by {gap.max()} at most; changed by {np.abs(got.astype(int) - rgb).mean():.1f} steps on average", flush=True)
        assert gap.max() <= 2 and off < 0.03, f"{name}: not the same picture"
    rgb = pictures[-6][1]
    one, slow, _ = phone.paint(rgb, threads=1)
    many, fast, _ = phone.paint(rgb, threads=8)
    assert (one == many).all(), "one hand and many hands draw different pictures"
    if net.kinds > 1 or net.skin is not None:
        assert (phone.paint(rgb, seed=1)[0] != many).mean() > 0.2, "another seed should lay the noise out in another way"
    print(f"one hand {slow:.2f} s, eight {fast:.2f} s, the same picture")
    assert phone.paint(made_up(4, 4000, 1))[2] == 1, "a thread should be refused"
    assert phone.paint(rgb, more=0.0)[2] == 1 and phone.paint(rgb, more=float("nan"))[2] == 1, "a senseless strength should be refused"
    good = phone.bytes
    for name, bad in (("cut short", good[:-2]), ("too long", good + b"\0\0"), ("another kind", b"XLK3" + good[4:]), ("no numbers", good[:5000] + b"\xff\xff" * 50 + good[5100:]), ("empty", b""), ("a wild size", good[:4] + b"\x30\x00\x00\x01" + good[8:]), ("a wild depth", good[:12] + b"\xff\xff\xff\x7f" + good[16:]), ("a wild number of textures", good[:32] + b"\xff\xff\xff\x7f" + good[36:]), ("no texture", good[:32] + b"\0\0\0\0" + good[36:]),
                      ("a wild level", good[:36] + b"\xff\xff\xff\x7f" + good[40:]), ("a wild mixture", good[:40] + b"\x00\x10\x00\x00" + good[44:]), ("another mixture", good[:40] + bytes([good[40] ^ 16]) + good[41:])):
        assert not phone.c.painter_open(bad, len(bad)), f"a damaged file was taken ({name})"
    phone.c.painter_close(phone.net)
    print(f"ALL FINE: the phone's code draws the same picture (at most {100 * worst:.2f} in 100 numbers one step off)")


if __name__ == "__main__":
    main()
