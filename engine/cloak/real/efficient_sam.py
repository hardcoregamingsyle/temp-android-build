"""EfficientSAM-Ti: a small "click or box it" cut-out model (Apache-2.0, 41 MB).

Source: github.com/yformer/EfficientSAM (code and weights).
It does not pad: the photo is squashed to a 1024 square, so the canvas padding
is cut off first. It normalises the colours itself (ImageNet mean/std), and a
box goes in as two labelled points, top-left and bottom-right.
"""
from __future__ import annotations

from types import MethodType

import torch
import torch.nn.functional as F

from .base import WEIGHTS, RealSam, load_state, resize, use_code

CLICK, TOP_LEFT, BOTTOM_RIGHT = 1, 2, 3  # the model's point labels


def _attention(self, x):
    """The encoder's own attention, done by torch: same answer, a third of the memory."""
    b, n, c = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    if self.quiet:  # see RealSam.pay_no_attention: where it looks counts as fixed
        q, k = q.detach(), k.detach()
    return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class EfficientSam(RealSam):
    name = "efficientsam"
    file, needs = WEIGHTS / "efficient_sam" / "efficient_sam_vitt.pt", ("EfficientSAM",)
    stretched = True

    def __init__(self, finder=None):
        super().__init__(finder)
        use_code("EfficientSAM")
        from efficient_sam.efficient_sam import build_efficient_sam

        # the "vitt" settings, built with no checkpoint so nothing is unpickled
        self.net = build_efficient_sam(encoder_patch_embed_dim=192, encoder_num_heads=3)
        state = load_state(self.file)
        self.net.load_state_dict(state["model"], strict=True)
        for block in self.net.image_encoder.blocks:
            block.attn.quiet = False
            block.attn.forward = MethodType(_attention, block.attn)
        self.freeze()

    def _reading(self, x, extent):
        """Reads the photo alone, and notes where it sits in the canvas."""
        h, w = extent
        embeddings = self.encode_image(resize(x[..., :h, :w], self.input_size))
        return embeddings, (h, w), tuple(x.shape[-2:])

    def early_layer(self):
        return self.net.image_encoder.blocks[1]  # after the first two of its twelve blocks

    def side_branches(self):
        return [part for block in self.net.image_encoder.blocks for part in (block.attn, block.mlp)]

    def encode_image(self, x):
        return self.net.get_image_embeddings(x)

    def feature_maps(self, enc):
        return [enc[0]]

    def decode_mask(self, enc, points, box):
        masks, iou = self._candidates(enc, points, box)
        return masks[:, int(iou.argmax())][:, None]  # the one it rates highest

    def decode_every(self, enc, points, box):
        masks, _ = self._candidates(enc, points, box)
        return [masks[:, i : i + 1] for i in range(masks.shape[1])]

    def _candidates(self, enc, points, box):
        embeddings, (h, w), (height, width) = enc
        prompts = []  # box corners first: the model keeps only the first six
        if box is not None:
            prompts += [(box[0], box[1], TOP_LEFT), (box[2], box[3], BOTTOM_RIGHT)]
        prompts += [(x, y, CLICK) for x, y in points or []]
        # input_size pixels of the canvas -> canvas pixels, kept on the photo
        sx, sy = width / self.input_size, height / self.input_size
        coords = embeddings.new_tensor([(min(x * sx, w), min(y * sy, h)) for x, y, _ in prompts])
        labels = embeddings.new_tensor([label for _, _, label in prompts])
        masks, iou = self.net.predict_masks(
            embeddings, coords[None, None], labels[None, None], multimask_output=True,
            input_h=h, input_w=w, output_h=h, output_w=w,
        )
        # (1, 3, h, w) back onto the square canvas; the padding reads as "no"
        return F.pad(masks[:, 0], (0, width - w, 0, height - h), value=-14.0), iou[0, 0]
