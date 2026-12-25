"""Two bigger "what is the main thing here" models to practise the finder layer on.

    U2Net   the full-size U2-Net (Apache-2.0, 176 MB), big brother of the small one in u2netp.py
    IsNet   IS-Net "general use" (Apache-2.0, 177 MB), github.com/xuebinqin/DIS: another
            design, and it reads the photo at 1024 instead of 320

Practising on one small finder teaches the noise that finder's own weak spots; three
different ones together leave more for a finder it never met. A model counts only once
its weights file is in models/weights/finders.
"""
from __future__ import annotations

import torch.nn as nn

from .base import CODE, WEIGHTS, load_state, use_code
from .u2netp import Finder

FOLDER = WEIGHTS / "finders"


class U2Net(Finder):
    name = "u2net"
    file = FOLDER / "u2net.pth"

    def build(self):
        use_code("U-2-Net")
        from model.u2net import U2NET

        net = U2NET(3, 1)
        net.load_state_dict(load_state(self.file))
        return net, net.outconv


class IsNet(Finder):
    name = "isnet"
    side = 1024
    mean, std = (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)
    file = FOLDER / "isnet-general-use.pth"
    code = (CODE / "DIS" / "IS-Net" / "models" / "isnet.py",)

    def build(self):
        use_code("DIS/IS-Net/models")
        from isnet import ISNetDIS

        net = ISNetDIS(3, 1)
        net.load_state_dict(load_state(self.file))
        return net, net.side1


KINDS = {"u2netp": Finder, "u2net": U2Net, "isnet": IsNet}


def team(names) -> list[nn.Module]:
    unknown = [n for n in names if n not in KINDS]
    if unknown:
        raise ValueError(f"unknown finder {unknown[0]}; known: {', '.join(KINDS)}")
    return [KINDS[n]() for n in names]
