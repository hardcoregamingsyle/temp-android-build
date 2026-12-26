"""MobileSAM: Segment Anything with a small TinyViT image encoder (Apache-2.0, 40 MB).

Source: github.com/ChaoningZhang/MobileSAM (encoder from Microsoft's TinyViT,
prompt encoder and mask decoder from Meta's Segment Anything).
"""
from __future__ import annotations

from types import MethodType

import torch

from .base import CODE, RealSam, load_state, resize, use_code


def _attention(self, x):
    """TinyViT's own attention, step for step, plus the `quiet` switch
    (see RealSam.pay_no_attention): where it looks then counts as fixed."""
    b, n, _ = x.shape
    qkv = self.qkv(self.norm(x))
    q, k, v = qkv.view(b, n, self.num_heads, -1).split([self.key_dim, self.key_dim, self.d], dim=3)
    q, k, v = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
    attn = ((q @ k.transpose(-2, -1)) * self.scale + self.ab).softmax(dim=-1)
    if self.quiet:
        attn = attn.detach()
    return self.proj((attn @ v).transpose(1, 2).reshape(b, n, self.dh))


class MobileSam(RealSam):
    name = "mobilesam"
    file, needs = CODE / "MobileSAM" / "weights" / "mobile_sam.pt", ("MobileSAM",)
    input_size = 1024

    def __init__(self, finder=None):
        super().__init__(finder)
        use_code("MobileSAM")
        from mobile_sam import build_sam_vit_t

        self.net = build_sam_vit_t(checkpoint=None)  # its own loader is not data-only
        self.net.load_state_dict(load_state(MobileSam.file), strict=True)
        # Must come after loading: eval() is when TinyViT copies its attention biases.
        self.freeze()
        for module in self.net.image_encoder.modules():
            if type(module).__name__ == "Attention" and hasattr(module, "attention_biases"):
                module.quiet = False
                module.forward = MethodType(_attention, module)

    def _reading(self, x, extent):
        """The padding comes off before the resize, so it cannot bleed into the
        photo's last row or column."""
        h, w = extent
        s = self.input_size / x.shape[-1]
        return self.encode_image(resize(x[..., :h, :w], (int(h * s + 0.5), int(w * s + 0.5))))

    def early_layer(self):
        return self.net.image_encoder.layers[0]  # its first two (convolution) blocks

    def side_branches(self):
        found = []
        for module in self.net.image_encoder.modules():
            kind = type(module).__name__
            if kind == "MBConv":
                found.append(module.conv3)
            elif kind == "TinyViTBlock":
                found += [module.attn, module.mlp]
        return found

    def encode_image(self, x):
        # As SamPredictor does it: normalise 0..255 pixels, then pad with zeros.
        return self.net.image_encoder(self.net.preprocess(x * 255.0))

    def decode_mask(self, enc, points, box):
        masks, scores = self._candidates(enc, points, box)
        best = int(scores[0].argmax())
        return masks[:, best : best + 1]

    def decode_every(self, enc, points, box):
        masks, _ = self._candidates(enc, points, box)
        return [masks[:, i : i + 1] for i in range(masks.shape[1])]

    def _candidates(self, enc, points, box):
        clicks = None
        if points is not None:
            xy = enc.new_tensor(points).view(1, -1, 2)
            clicks = (xy, torch.ones(xy.shape[:2], dtype=torch.int, device=xy.device))  # 1 = wanted
        rect = None if box is None else enc.new_tensor(box).view(1, 4)
        sparse, dense = self.net.prompt_encoder(points=clicks, boxes=rect, masks=None)
        # A single tap is ambiguous (shirt or person?): SAM offers three masks and
        # apps keep the one it rates best. A box or several clicks get one mask.
        return self.net.mask_decoder(
            image_embeddings=enc,
            image_pe=self.net.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=box is None and len(points) == 1,
        )

    def feature_maps(self, enc):
        return [enc]
