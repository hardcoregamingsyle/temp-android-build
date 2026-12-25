"""More AIs to judge the noise with. The app itself needs none of them.

Cut-out AIs (you point, they cut). Both are bigger relatives of the ones practised on:
    SamVitB        Meta's original Segment Anything in its ViT-B size (Apache-2.0, 375 MB);
                   MobileSAM and EfficientSAM are small models taught by this family
    Sam2BasePlus   SAM 2.1 in its base-plus size (Apache-2.0, 324 MB)

"What is the main thing here" AIs, the kind behind a remove-background or sticker
button. They come as ready-to-run files (ONNX) from the popular rembg tool's own
download page and are run the way that tool runs them:
    u2net, u2net_human, silueta, isnet, birefnet

A model counts only once its weights file is in models/weights; without it nothing
changes for the rest of the project.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .base import WEIGHTS, RealSam, load_state, photo_extent, use_code
from .mobile_sam import MobileSam
from .sam2_tiny import Sam2Tiny


class SamVitB(MobileSam):
    """Reads photos and answers clicks exactly as MobileSAM does; only the image reader differs."""

    name = "sam_vit_b"
    file = WEIGHTS / "sam" / "sam_vit_b_01ec64.pth"

    @classmethod
    def available(cls):
        return cls.file.is_file()

    def __init__(self, finder=None):
        RealSam.__init__(self, finder)
        use_code("MobileSAM")
        from mobile_sam import build_sam_vit_b

        self.net = build_sam_vit_b(checkpoint=None)
        self.net.load_state_dict(load_state(self.file), strict=True)
        self.freeze()

    def early_layer(self):
        return self.net.image_encoder.blocks[1]

    def side_branches(self):
        return [part for block in self.net.image_encoder.blocks for part in (block.attn, block.mlp)]


class Sam2BasePlus(Sam2Tiny):
    name = "sam2_base"
    config = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    file = WEIGHTS / "sam2" / "sam2.1_hiera_base_plus.pt"

    @classmethod
    def available(cls):
        return cls.file.is_file()


IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))
# name: (file, side of its input square, how it wants the colours, does its answer still need squashing to 0..1)
FINDERS = {
    "u2net": ("u2net.onnx", 320, IMAGENET, False),
    "u2net_human": ("u2net_human_seg.onnx", 320, IMAGENET, False),
    "silueta": ("silueta.onnx", 320, IMAGENET, False),
    "isnet": ("isnet-general-use.onnx", 1024, HALF, False),
    "birefnet": ("BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx", 1024, IMAGENET, True),
}
FOLDER = WEIGHTS / "finders_onnx"


def finders_here():
    return [name for name, (file, *_) in FINDERS.items() if (FOLDER / file).is_file()]


class OnnxFinder:
    def __init__(self, name, threads=2):
        import onnxruntime

        self.name = name
        file, self.side, (mean, std), self.squash = FINDERS[name]
        self.mean, self.std = np.float32(mean), np.float32(std)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(str(FOLDER / file), options, providers=["CPUExecutionProvider"])
        self.entry = self.session.get_inputs()[0].name

    def answer(self, x):
        """How sure it is, per pixel of the canvas `x` (0..1, not stretched); the padding reads 0."""
        h, w = photo_extent(x)
        photo = Image.fromarray(np.rint(x[0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
        small = np.asarray(photo.resize((self.side, self.side), Image.LANCZOS), np.float32)
        small = (small / max(float(small.max()), 1e-6) - self.mean) / self.std
        out = self.session.run(None, {self.entry: small.transpose(2, 0, 1)[None].astype(np.float32)})[0]
        out = np.asarray(out, np.float32).reshape(-1, *np.shape(out)[-2:])[0]
        if self.squash:
            out = 1.0 / (1.0 + np.exp(-out))
        full = np.zeros(x.shape[-2:], np.float32)
        full[:h, :w] = np.asarray(Image.fromarray(out).resize((w, h), Image.BILINEAR))
        return full


@torch.no_grad()
def practised_answer(finder, x):
    """The same number from the project's own (practised) finder."""
    return torch.sigmoid(finder.logits(x))[0, 0].cpu().numpy()
