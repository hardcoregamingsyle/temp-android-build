"""Three finders that so far only judged, as practice partners for the finder layer.

A finder falls only when the noise met it (or a near copy) in practice, so the noise the app uses
should meet as many kinds as it can. Once met, a finder no longer tells what strangers would do.

    birefnet    background remover, its "lite" version (MIT, huggingface.co/ZhengPeng7/BiRefNet_lite); its makers' own code
    modnet      portrait cutter, also run inside web pages (Apache-2.0, github.com/ZHKKKe/MODNet); an .onnx file
    pphumanseg  people in video calls (Apache-2.0, by Baidu, from OpenCV's zoo); an .onnx file

tests/partners_check.py compares their answers with the ones the usual runner gives (that is how they judge).
"""
from __future__ import annotations

import types

import torch.nn as nn

from .base import CODE, WEIGHTS, alone
from .crowd import Eye
from .onnx_net import Onnx


class Settings:
    """Stands in for the settings class of the transformers package; BiRefNet's code only stores things in it."""

    def __init__(self, **given):
        self.__dict__.update(given)


class Bare(nn.Module):
    """Likewise for the package's model class."""

    def __init__(self, config, *_, **__):
        super().__init__()
        self.config = config

    def post_init(self):
        pass


class Birefnet(Eye):
    name = "birefnet"
    file = WEIGHTS / "others" / "birefnet_lite.safetensors"
    code = tuple(CODE / "BiRefNet" / "birefnet_lite" / f for f in ("__init__.py", "birefnet.py", "BiRefNet_config.py"))
    side = 1024

    def build(self):
        from safetensors.torch import load_file

        package, unused = types.ModuleType("transformers"), types.ModuleType("kornia.filters")
        package.PretrainedConfig, package.PreTrainedModel = Settings, Bare
        unused.laplacian = None  # (its code needs it only while it is being trained)
        with alone("BiRefNet", ("birefnet_lite",), {"transformers": package, "kornia": types.ModuleType("kornia"), "kornia.filters": unused}):
            from birefnet_lite.birefnet import BiRefNet

        net = BiRefNet(bb_pretrained=False)
        net.load_state_dict({name: t.float() if t.is_floating_point() else t for name, t in load_file(str(self.file)).items()}, strict=True)
        return net, None

    def score_at(self, small):
        return self.net(self.normal(small))[-1]


class FromFile(Eye):
    """An .onnx file whose steps PyTorch does (onnx_net.py)."""

    folder = WEIGHTS / "people"
    mean = std = (0.5, 0.5, 0.5)

    def build(self):
        net = Onnx.read(self.file)
        if net.unknown():
            raise RuntimeError(f"{self.name}: nobody here knows how to do {net.unknown()}")
        return net, None

    def inside(self, small, name):
        return self.net.run([self.normal(small)], [name])[name]


class Modnet(FromFile):
    name = "modnet"
    file = FromFile.folder / "modnet.onnx"
    side = 512

    def size_for(self, h, w):
        """The shorter side becomes 512, the shape stays; both sides a multiple of 32."""
        scale = self.side / min(h, w)
        return tuple(max(1, int(n * scale + 1e-6) // 32) * 32 for n in (h, w))

    def score_at(self, small):
        return self.inside(small, self.net.before_squashing(self.net.outputs[0]))


class PpHumanSeg(FromFile):
    name = "pphumanseg"
    file = FromFile.folder / "human_segmentation_pphumanseg_2023mar.onnx"
    side = 192
    any_size = False

    def score_at(self, small):
        """Its two numbers for every spot, "a person" less "not a person", before they become shares of one."""
        last = next(step for step in reversed(self.net.steps) if step.kind == "Softmax")
        both = self.inside(small, last.inputs[0])  # 1 x across x down x 2
        return (both[..., 1] - both[..., 0]).transpose(1, 2)[:, None]


KINDS = {kind.name: kind for kind in (Birefnet, Modnet, PpHumanSeg)}


def here():
    """The names whose files are on this machine."""
    return [name for name, kind in KINDS.items() if kind.file.is_file()]
