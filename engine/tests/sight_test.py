"""Is the way back written out by hand (cloak/sight.py) the same as PyTorch's?   python sight_test.py [photo]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
from cloak import painter  # noqa: E402
from cloak.real.base import drowned  # noqa: E402
from cloak.real.pieces import Pieces  # noqa: E402
from cloak.real.pointed import Pointed  # noqa: E402
from cloak.sight import SIDE, Sight  # noqa: E402


def main():
    torch.set_num_threads(3)
    if len(sys.argv) > 1:
        photo = painter.working_copy(R.load_photo(sys.argv[1]))
        photo = F.pad(photo, (0, max(0, SIDE - photo.shape[-1]), 0, max(0, SIDE - photo.shape[-2])), mode="replicate")[0, :, :SIDE, :SIDE]
    else:
        photo = F.interpolate(torch.rand(1, 3, 40, 40, generator=torch.Generator().manual_seed(1)), size=(SIDE, SIDE), mode="bicubic")[0].clamp(0, 1)
    noised = (photo + 0.03 * torch.randn(photo.shape, generator=torch.Generator().manual_seed(2))).clamp(0, 1)
    sam = Pieces(Pointed(R.MODELS["mobilesam"](), seed=1, face=True)).sam  # (made for pieces of 512)
    encoder = sam.net.image_encoder
    sight = Sight(encoder)
    with torch.no_grad():
        c = sam.encode_image(photo[None])
    x = noised[None].clone().requires_grad_(True)
    began = time.time()
    f = sam.encode_image(x)
    goal = drowned([f], [c], [f.detach().mean((2, 3), keepdim=True)], 1.0)
    (way,) = torch.autograd.grad(goal, x)
    usual = time.time() - began
    before = sight.read(photo)
    print("what it reads differs by", float((before.view(32, 32, 256).permute(2, 0, 1) - c[0]).abs().max() / c.abs().max()), "of the largest number")
    began = time.time()
    mine, back = sight.pull(noised, before)
    print(f"goal {mine:.6f} (PyTorch {float(goal):.6f}); the way back differs by {float((back - way[0]).abs().max() / way.abs().max()):.2e} of its largest number; {time.time() - began:.1f} s (PyTorch {usual:.1f} s)")
    assert abs(mine - float(goal)) < 1e-4 and float((back - way[0]).abs().max() / way.abs().max()) < 1e-3


if __name__ == "__main__":
    main()
