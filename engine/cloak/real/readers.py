"""AIs that read a picture instead of cutting something out of it. For practice only.

What such a reader makes of a photo is where others begin: AIs that describe pictures, AI editors that are told
"make this person ...", and newer cut-out AIs (Meta built SAM 3 on its Perception Encoder; `pe_spatial` and `pe_core`
are small ones of that family, SigLIP 2 and DINOv2 those of Google and of Meta that many others use). They answer
nothing by themselves, so the goal is their inner picture: unlike the one of the photo without noise, and the same
whatever the photo (base.py: drowned, patched).

    eye = Reader("pe_spatial")
    eye.maps(look)      three of its inner pictures, each 1 x layers x down x across, over the whole photo

An editor that also keeps an exact copy of the photo (cloak/real/editors.py) still has the face in that copy.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .base import WEIGHTS
from .inside import Inside

EVEN, NATURE = ((0.5,) * 3, (0.5,) * 3), ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
KINDS = {  # its name among the libraries' models, the side it reads at here, and how it wants its colours
    "pe_spatial": ("vit_pe_spatial_base_patch16_512", 384, EVEN),
    "pe_core": ("vit_pe_core_base_patch16_224", 336, EVEN),
    "siglip2": ("vit_base_patch16_siglip_512", 384, EVEN),
    "dinov2": ("vit_base_patch14_reg4_dinov2", 378, NATURE),
}
DEPTHS = (6, 9, 11)  # of its twelve layers


class Reader:
    own_ways, tapped, common = False, False, None

    def __init__(self, name, weights=True):
        import timm

        kind, self.side, (mean, std) = KINDS[name]
        file = Path(WEIGHTS) / "readers" / f"{name}.safetensors"
        how = dict(pretrained=True, pretrained_cfg_overlay={"file": str(file), "custom_load": False}) if weights else {}
        self.name, self.net = name, timm.create_model(kind, img_size=self.side, num_classes=0, **how).eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(v).view(1, 3, 1, 1) for v in (mean, std))

    def maps(self, look):
        x = F.interpolate(look, size=(self.side, self.side), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        found = self.net.forward_intermediates((x - self.mean) / self.std, indices=list(DEPTHS), norm=False, output_fmt="NCHW", intermediates_only=True)
        return [m.float() for m in found]

    average = Inside.average  # (the average place in its maps so far)


def alike(maps, before):
    """How much of what it read without the noise it still reads (0 to 1)."""
    return float(F.cosine_similarity(maps[-1], before[-1], dim=1).mean().clamp(0, 1))
