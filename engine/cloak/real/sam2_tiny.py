"""SAM 2.1 hiera-tiny, used for photo and video cut-outs (Apache-2.0, Meta).

Source: github.com/facebookresearch/sam2, weights sam2.1_hiera_tiny.pt. The
steps follow its SAM2ImagePredictor, without no_grad and numpy so gradients
reach the picture.
"""
from __future__ import annotations

from types import MethodType

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .base import WEIGHTS, RealSam, load_state, resize, use_code


def _attention(self, x):
    """Hiera's own attention, step for step, plus the `quiet` switch
    (see RealSam.pay_no_attention): where it looks then counts as fixed."""
    from sam2.modeling.backbones.hieradet import do_pool

    b, h, w, _ = x.shape
    q, k, v = torch.unbind(self.qkv(x).reshape(b, h * w, 3, self.num_heads, -1), 2)
    if self.q_pool:  # the stages that shrink the picture pool their queries
        q = do_pool(q.reshape(b, h, w, -1), self.q_pool)
        h, w = q.shape[1:3]
        q = q.reshape(b, h * w, self.num_heads, -1)
    if self.quiet:
        q, k = q.detach(), k.detach()
    x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return self.proj(x.transpose(1, 2).reshape(b, h, w, -1))


def _again_later(own):
    """A block that forgets its inner steps and works them out again on the way back: the same numbers, far less memory."""
    def forward(x):
        return checkpoint(own, x, use_reentrant=False) if torch.is_grad_enabled() and x.requires_grad else own(x)
    return forward


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Sam2Tiny(RealSam):
    name = "sam2"
    config = "configs/sam2.1/sam2.1_hiera_t.yaml"
    file, needs = WEIGHTS / "sam2" / "sam2.1_hiera_tiny.pt", ("sam2",)
    input_size = 1024
    stretched = True
    lean = False  # True: practise with little memory, for one more reading's time (see _again_later)

    def __init__(self, finder=None):
        super().__init__(finder)
        use_code("sam2")
        from sam2.build_sam import build_sam2

        self.net = build_sam2(self.config, ckpt_path=None, device="cpu")
        state = load_state(self.file)["model"]
        self.net.load_state_dict(state, strict=True)
        self.freeze()
        for module in self.net.image_encoder.modules():
            if type(module).__name__ == "MultiScaleAttention":
                module.quiet = False
                module.forward = MethodType(_attention, module)
        if self.lean:
            for block in self.net.image_encoder.trunk.blocks:
                block.forward = _again_later(block.forward)

    def _reading(self, x, extent):
        """The padding comes off first: the real predictor stretches the photo
        itself to a square."""
        h, w = extent
        enc = self.encode_image(resize(x[..., :h, :w], (self.input_size, self.input_size)))
        enc["photo"], enc["canvas"] = (h, w), tuple(x.shape[-2:])
        return enc

    def early_layer(self):
        # Its first block. Every later stage hangs off this one, so the whole rest of
        # the model reads the cut-down change; one block further on, the first
        # stage's fine-detail output would slip past with the full change.
        return self.net.image_encoder.trunk.blocks[0]

    def side_branches(self):
        return [part for block in self.net.image_encoder.trunk.blocks for part in (block.attn, block.mlp)]

    def encode_image(self, x):
        mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
        std = x.new_tensor(STD).view(1, 3, 1, 1)
        s0, s1, s2 = self.net.forward_image((x - mean) / std)["backbone_fpn"]
        embed = s2 + self.net.no_mem_embed.view(1, -1, 1, 1)
        square = tuple(x.shape[-2:])  # _encoded narrows "photo" to the real picture
        return {"embed": embed, "high": [s0, s1], "photo": square, "canvas": square}

    def decode_mask(self, enc, points, box):
        masks, ious = self._candidates(enc, points, box)
        best = int(ious[0].argmax())  # one click is ambiguous: best of three masks
        return masks[:, best : best + 1]

    def decode_every(self, enc, points, box):
        masks, _ = self._candidates(enc, points, box)
        return [masks[:, i : i + 1] for i in range(masks.shape[1])]

    def _candidates(self, enc, points, box):
        (h, w), (ch, cw) = enc["photo"], enc["canvas"]
        sx, sy = cw / w, ch / h  # canvas pixels -> stretched-photo pixels
        coords, labels = [], []
        if box is not None:  # a box is two corner points, ahead of any clicks
            coords += [(box[0] * sx, box[1] * sy), (box[2] * sx, box[3] * sy)]
            labels += [2, 3]
        if points is not None:
            coords += [(u * sx, v * sy) for u, v in points]
            labels += [1] * len(points)

        prompt = self.net.sam_prompt_encoder
        device = enc["embed"].device
        sparse, dense = prompt(
            points=(torch.tensor([coords], dtype=torch.float32, device=device),
                    torch.tensor([labels], dtype=torch.int32, device=device)),
            boxes=None,
            masks=None,
        )
        masks, ious, _, _ = self.net.sam_mask_decoder(
            image_embeddings=enc["embed"],
            image_pe=prompt.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=len(labels) == 1,  # one click: three candidate masks
            repeat_image=False,
            high_res_features=enc["high"],
        )
        # unstretch back onto the square canvas; the padding reads as "no"
        masks = F.interpolate(masks, size=(h, w), mode="bilinear", align_corners=False)
        return F.pad(masks, (0, cw - w, 0, ch - h), value=-14.0), ious

    def feature_maps(self, enc):
        return [enc["embed"], *enc["high"]]
