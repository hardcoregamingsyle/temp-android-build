"""EfficientViT-SAM-L0: a mostly-convolution Segment Anything (Apache-2.0, 139 MB).

Source: github.com/mit-han-lab/efficientvit, code and weights. The picture goes
in at 512, but clicks and boxes are given in Segment Anything's 1024 space.
"""
from __future__ import annotations

import importlib
import sys
import types
from functools import lru_cache

import torch
import torch.nn.functional as F

from .base import CODE, WEIGHTS, RealSam, load_state, resize, use_code

MEAN = (123.675 / 255, 116.28 / 255, 103.53 / 255)
STD = (58.395 / 255, 57.12 / 255, 57.375 / 255)
PROMPT_SIZE = 1024


def _stand_in(name, **contents):
    """Put an empty module in place of one that must not (or cannot) be run."""
    module = types.ModuleType(name)
    module.__dict__.update(contents)
    sys.modules[name] = module
    return module


@lru_cache(maxsize=None)
def _zoo():
    """(model code, norm code), importing only what the model is built from.

    The zoo's package files pull in triton, onnx and segment_anything, which are
    not installed, so they are skipped. Meta's prompt encoder and mask decoder
    come from MobileSAM, which carries the same ones.
    """
    root = CODE / "efficientvit" / "efficientvit"
    for name, folder in (
        ("efficientvit", root),
        ("efficientvit.models", root / "models"),
        ("efficientvit.models.efficientvit", root / "models" / "efficientvit"),
        ("efficientvit.models.nn", root / "models" / "nn"),
    ):
        _stand_in(name, __path__=[str(folder)])
    _stand_in("efficientvit.models.nn.triton_rms_norm", TritonRMSNorm2dFunc=None)
    layers = sys.modules["efficientvit.models.nn"]
    for part in ("act", "norm", "ops"):
        module = importlib.import_module(f"efficientvit.models.nn.{part}")
        layers.__dict__.update({k: getattr(module, k) for k in module.__all__})

    use_code("MobileSAM")
    from mobile_sam import SamAutomaticMaskGenerator, modeling
    from mobile_sam.utils import amg, transforms

    borrowed = {
        "segment_anything": {"SamAutomaticMaskGenerator": SamAutomaticMaskGenerator},
        "segment_anything.modeling": {
            k: getattr(modeling, k) for k in ("MaskDecoder", "PromptEncoder", "TwoWayTransformer")
        },
        "segment_anything.modeling.mask_decoder": {"MaskDecoder": modeling.MaskDecoder},
        "segment_anything.modeling.prompt_encoder": {"PromptEncoder": modeling.PromptEncoder},
        "segment_anything.utils": {},
        "segment_anything.utils.amg": {"build_all_layer_point_grids": amg.build_all_layer_point_grids},
        "segment_anything.utils.transforms": {"ResizeLongestSide": transforms.ResizeLongestSide},
    }
    before = {name: sys.modules.get(name) for name in borrowed}
    try:
        for name, contents in borrowed.items():
            _stand_in(name, **contents)
        sam = importlib.import_module("efficientvit.models.efficientvit.sam")
    finally:
        for name, module in before.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return sam, sys.modules["efficientvit.models.nn.norm"]


class EfficientVitSam(RealSam):
    name = "efficientvit"
    file, needs = WEIGHTS / "efficientvit_sam" / "efficientvit_sam_l0.pt", ("efficientvit", "MobileSAM")
    input_size = 512

    def __init__(self, finder=None):
        super().__init__(finder)
        sam, norm = _zoo()
        self.net = sam.efficientvit_sam_l0(image_size=self.input_size)
        norm.set_norm_eps(self.net, 1e-6)
        state = load_state(self.file)
        self.net.load_state_dict(state, strict=True)
        self.freeze()

    def _reading(self, x, extent):
        """The padding comes off before the resize, so it cannot bleed into the
        photo's last row or column."""
        h, w = extent
        s = self.input_size / x.shape[-1]
        return self.encode_image(resize(x[..., :h, :w], (int(h * s + 0.5), int(w * s + 0.5))))

    def early_layer(self):
        # after its first two stages; the three later ones all feed the answer
        return self.net.image_encoder.backbone.stages[1]

    def side_branches(self):
        return [
            module.main
            for module in self.net.image_encoder.modules()
            if type(module).__name__ == "ResidualBlock" and module.main is not None and module.shortcut is not None
        ]

    def encode_image(self, x):
        h, w = x.shape[-2:]
        mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
        std = x.new_tensor(STD).view(1, 3, 1, 1)
        # it pads after normalising, so its padding is zero here, not in the canvas
        photo = F.pad((x - mean) / std, (0, self.input_size - w, 0, self.input_size - h))
        return self.net.image_encoder(photo)

    def decode_mask(self, enc, points, box):
        masks, scores = self._candidates(enc, points, box)
        best = int(scores[0].argmax())
        return masks[:, best : best + 1]

    def decode_every(self, enc, points, box):
        masks, _ = self._candidates(enc, points, box)
        return [masks[:, i : i + 1] for i in range(masks.shape[1])]

    def _candidates(self, enc, points, box):
        scale = PROMPT_SIZE / self.input_size
        clicks, rect = None, None
        if points is not None:
            xy = enc.new_tensor(points).view(1, -1, 2) * scale
            clicks = (xy, torch.ones(xy.shape[:2], dtype=torch.int, device=xy.device))
        if box is not None:
            rect = enc.new_tensor(box).view(1, 4) * scale
        prompts = self.net.prompt_encoder
        sparse, dense = prompts(points=clicks, boxes=rect, masks=None)
        # one tap is ambiguous (shirt or person?): ask for three, keep its favourite
        lone_tap = rect is None and points is not None and len(points) == 1
        return self.net.mask_decoder(
            image_embeddings=enc,
            image_pe=prompts.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=lone_tap,
        )

    def feature_maps(self, enc):
        return [enc]
