"""Makes a painter with a network out of patterns that were taught alone (painter_train.py, only_skin=1).

    python painter_grow.py <new painter.pt> <pattern.pt> [more patterns.pt ...] [mix=32] [level=0] [width=48] [depths=2-3-4-5]

The new painter draws exactly what the first pattern draws until its network has learned something. With mix= the network
picks from a bank of textures; the bank begins with all the patterns given (also upside down and mirrored, as far as there is
room), so that from the first step on it has something to pick from that works. Patterns of 64 pixels fit into a bank of 128.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cloak import painter  # noqa: E402


def turned(cells):
    """A pattern (48 x t x t, cells of 4 x 4 pixels) mirrored, upside down and both."""
    small = torch.nn.functional.pixel_shuffle(cells[None], 4)
    return [torch.nn.functional.pixel_unshuffle(small.flip(way), 4)[0] for way in ((-1,), (-2,), (-1, -2))]


def grown(first, others=(), mix=0, level=0, width=48, depths=(2, 3, 4, 5)):
    side = first.skin.shape[-1]
    torch.manual_seed(1234)
    net = painter.Painter(width, depths, skin=4 * side, level=level, mix=mix)
    known = []
    for old in (first, *others):
        t = old.skin.shape[-1]
        if side % t:
            raise SystemExit(f"a pattern of {4 * t} pixels does not fit into one of {4 * side}")
        known += [p.repeat(1, side // t, side // t) for p in old.skin.detach()]
    with torch.no_grad():
        net.skin.copy_(known[0][None])
        net.leave.weight.zero_()  # (nothing is added yet; the pull on it is there from the first step)
        if mix:
            more = [way for ways in zip(*(turned(k) for k in known)) for way in ways]
            for place, texture in zip(range(mix), known + more):
                net.bank[place] = texture / texture.pow(2).mean().sqrt()
    return net, len(known)


def main():
    words = [a for a in sys.argv[1:] if "=" not in a]
    how = {"mix": "0", "level": "0", "width": "48", "depths": "2-3-4-5", **dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)}
    olds, notes = zip(*(painter.load(w) for w in words[1:]))
    net, count = grown(olds[0], olds[1:], int(how["mix"]), int(how["level"]), int(how["width"]), tuple(int(d) for d in how["depths"].split("-")))
    practised = sorted({n for note in notes for n in note.get("practised", [])})
    painter.save(net, words[0], practised=practised, grown_from=count)
    net, note = painter.load(words[0])
    photo = torch.rand(1, 3, 160, 96)
    room, plan = painter.allowance(photo), painter.new_plan(net, photo, 3)
    olds[0].only_skin = True
    with torch.no_grad():
        gap = float((painter.drawn(net, photo, room, plan)[0] - painter.drawn(olds[0], photo, room, plan)[0]).abs().max())
    assert gap < 1e-6, f"it draws something else than the pattern ({gap})"
    print(f"{words[0]}: {net.plan}, from {count} patterns, draws what the first one draws; practised on {', '.join(practised)}")


if __name__ == "__main__":
    main()
