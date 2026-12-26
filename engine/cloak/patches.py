"""Fake patches: which of the painter's textures lies where in a photo. Another layout for every photo.

An AI that finds nothing hands the app the whole photo, so "nothing" is no protection; and noise that is the
same everywhere can be learned and taken out. So the noise divides every photo into patches of odd shapes. Next
to each other lie different textures, each shifted by a chance amount, and to a cut-out AI every patch should
look like a thing of its own: a tap returns the patch it lands in, a scrap that follows no real outline.

    plan = lay(rows, across, kinds, seed)      rows, across: the photo in cells of 4 x 4 pixels

The seed is drawn anew for every photo and thrown away. Everything is done in whole numbers, so that the
phone's C code (app/native/painter.c) makes exactly the same layout from the same seed.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

CELL = 4  # pixels a side
SMALL, SPREAD = 32, 33  # the patches' usual size: 32 to 64 cells, 128 to 256 of the 1024 pixels
FINE = 16  # distances are taken in 16ths of a cell
LOOSE = 12  # the bends of the borders: one chance push every 12 cells
SHIFTS = 64  # a texture begins anywhere in its first 64 cells (the largest of the painter's repeats)


class Dice:
    """The same simple chance numbers here and on the phone (a linear congruential generator, its upper bits)."""

    def __init__(self, seed):
        self.state = int(seed) & 0xFFFFFFFFFFFFFFFF

    def below(self, n):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (self.state >> 33) % n


def lay(rows, across, kinds, seed):
    """.which: the patch of every cell (rows x across); .kind, .down, .over: of every patch its texture and its shifts in cells.
    With one texture the whole photo is one patch, and the shift is the only secret: then photos cannot be laid over each other
    to find the noise they have in common."""
    dice = Dice(seed)
    if kinds == 1:
        down, over = dice.below(SHIFTS), dice.below(SHIFTS)
        return SimpleNamespace(which=np.zeros((rows, across), np.int64), kind=np.zeros(1, np.int64), down=np.array([down]), over=np.array([over]), pitch=0)
    pitch = SMALL + dice.below(SPREAD)
    ny, nx = rows // pitch + 3, across // pitch + 3
    kind, down, over = np.zeros((ny, nx), np.int64), np.zeros((ny, nx), np.int64), np.zeros((ny, nx), np.int64)
    cy, cx = np.zeros((ny, nx), np.int64), np.zeros((ny, nx), np.int64)
    edge = pitch // 10
    for i in range(ny):
        for j in range(nx):
            cy[i, j] = FINE * ((i - 1) * pitch + edge + dice.below(pitch - 2 * edge))
            cx[i, j] = FINE * ((j - 1) * pitch + edge + dice.below(pitch - 2 * edge))
            near = {int(kind[a, b]) for a, b in ((i - 1, j - 1), (i - 1, j), (i - 1, j + 1), (i, j - 1)) if a >= 0 and 0 <= b < nx}
            k = dice.below(kinds)
            for _ in range(kinds):
                if k not in near:
                    break
                k = (k + 1) % kinds
            kind[i, j], down[i, j], over[i, j] = k, dice.below(SHIFTS), dice.below(SHIFTS)
    push = FINE * pitch * 3 // 10
    ly, lx = rows // LOOSE + 2, across // LOOSE + 2
    y, x = np.arange(rows), np.arange(across)
    gy, fy, gx, fx = (y // LOOSE)[:, None], (y % LOOSE)[:, None], (x // LOOSE)[None], (x % LOOSE)[None]
    bent = []
    for _ in range(2):
        v = np.array([[dice.below(push) for _ in range(lx)] for _ in range(ly)], np.int64)
        v = ((v[gy, gx] * (LOOSE - fx) + v[gy, gx + 1] * fx) * (LOOSE - fy) + (v[gy + 1, gx] * (LOOSE - fx) + v[gy + 1, gx + 1] * fx) * fy) // (LOOSE * LOOSE)
        bent.append(v - push // 2)
    at_y, at_x = FINE * y[:, None] + bent[0], FINE * x[None] + bent[1]
    best, which = None, None
    for n, (a, b) in enumerate(zip(cy.ravel(), cx.ravel())):  # (the first of two that are equally near)
        far = (at_y - a) ** 2 + (at_x - b) ** 2
        if best is None:
            best, which = far, np.zeros((rows, across), np.int64)
        else:
            nearer = far < best
            best, which = np.where(nearer, far, best), np.where(nearer, n, which)
    return SimpleNamespace(which=which, kind=kind.ravel(), down=down.ravel(), over=over.ravel(), pitch=pitch)
