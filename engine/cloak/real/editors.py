"""How AI picture editors and photo animators take a photo in.

"Put this person somewhere else", "change the clothes", "make this photo move": before such a
tool changes anything, a reader turns the photo into a small stack of numbers, its INNER COPY.
The tool works on that copy only, and a painter turns the result back into a picture. If the
copy no longer shows you, what is made from it does not either. The readers of the tools
anyone can download come from a few makers, openly licensed, so noise can be practised on them:

    sd      Stable Diffusion 1 and 2, and the older animators built on them   (MIT, stabilityai/sd-vae-ft-mse)
    sdxl    Stable Diffusion XL and its many offspring                        (MIT, madebyollin/sdxl-vae-fp16-fix)
    flux1   FLUX.1 and Kontext, Z-Image and others                            (Apache-2.0, from Tongyi-MAI/Z-Image-Turbo)
    flux2   FLUX.2                                                            (Apache-2.0, FLUX.2-klein-4B)
    qwen    Qwen-Image and its editor; its reader is the one of Wan's animators (Apache-2.0, Qwen/Qwen-Image)

Some editors also look at the photo with a second AI that describes what is on it. That way in
is not covered here, and nothing here says anything about tools that run on their makers' own
computers only. Nothing is edited or animated in this project: photos are read in and painted
back unchanged, to see what the inner copy still shows.

The nets are written out below in plain PyTorch, so no further package is needed.
tests/editor_check.py compares them with the makers' own program (diffusers).
"""
from __future__ import annotations

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import WEIGHTS

FOLDER = WEIGHTS / "editors"
NAMES = ("sd", "sdxl", "flux1", "flux2", "qwen")


# ---- the four of Stable Diffusion's kind ----

class Block(nn.Module):
    def __init__(self, inp, out):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, inp, eps=1e-6), nn.Conv2d(inp, out, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(32, out, eps=1e-6), nn.Conv2d(out, out, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(inp, out, 1) if inp != out else None

    def forward(self, x):
        y = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        return y + (x if self.conv_shortcut is None else self.conv_shortcut(x))


class Attention(nn.Module):
    def __init__(self, wide):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, wide, eps=1e-6)
        self.to_q, self.to_k, self.to_v = (nn.Linear(wide, wide) for _ in range(3))
        self.to_out = nn.ModuleList([nn.Linear(wide, wide)])

    def forward(self, x):
        y = self.group_norm(x).flatten(2).transpose(1, 2)
        y = F.scaled_dot_product_attention(self.to_q(y), self.to_k(y), self.to_v(y))
        return x + self.to_out[0](y).transpose(1, 2).reshape(x.shape)


class Middle(nn.Module):
    def __init__(self, wide, block, attention):
        super().__init__()
        self.resnets, self.attentions = nn.ModuleList([block(wide, wide), block(wide, wide)]), nn.ModuleList([attention(wide)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Conv(nn.Module):
    """A convolution one name deeper, as the makers' files have it (`pad`: one more row and column at the far ends first)."""

    def __init__(self, inp, out, stride=1):
        super().__init__()
        self.conv, self.stride = nn.Conv2d(inp, out, 3, stride=stride, padding=1 if stride == 1 else 0), stride

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest") if self.stride == 1 else F.pad(x, (0, 1, 0, 1)))


class Step(nn.Module):
    """A few blocks and, except in the last step, a change of size."""

    def __init__(self, inp, out, blocks, smaller=False, larger=False):
        super().__init__()
        self.resnets = nn.ModuleList([Block(inp if i == 0 else out, out) for i in range(blocks)])
        if smaller:
            self.downsamplers = nn.ModuleList([Conv(out, out, 2)])
        if larger:
            self.upsamplers = nn.ModuleList([Conv(out, out)])
        self.after = "downsamplers" if smaller else "upsamplers" if larger else None

    def forward(self, x):
        for block in self.resnets:
            x = block(x)
        return getattr(self, self.after)[0](x) if self.after else x


class Encoder(nn.Module):
    def __init__(self, sizes, code):
        super().__init__()
        self.conv_in = nn.Conv2d(3, sizes[0], 3, padding=1)
        self.down_blocks = nn.ModuleList([Step(sizes[max(0, i - 1)], n, 2, smaller=i < len(sizes) - 1) for i, n in enumerate(sizes)])
        self.mid_block = Middle(sizes[-1], Block, Attention)
        self.conv_norm_out, self.conv_out = nn.GroupNorm(32, sizes[-1], eps=1e-6), nn.Conv2d(sizes[-1], 2 * code, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for step in self.down_blocks:
            x = step(x)
        return self.conv_out(F.silu(self.conv_norm_out(self.mid_block(x))))


class Decoder(nn.Module):
    def __init__(self, sizes, code):
        super().__init__()
        back = sizes[::-1]
        self.conv_in = nn.Conv2d(code, back[0], 3, padding=1)
        self.mid_block = Middle(back[0], Block, Attention)
        self.up_blocks = nn.ModuleList([Step(back[max(0, i - 1)], n, 3, larger=i < len(back) - 1) for i, n in enumerate(back)])
        self.conv_norm_out, self.conv_out = nn.GroupNorm(32, back[-1], eps=1e-6), nn.Conv2d(back[-1], 3, 3, padding=1)

    def forward(self, z):
        z = self.mid_block(self.conv_in(z))
        for step in self.up_blocks:
            z = step(z)
        return self.conv_out(F.silu(self.conv_norm_out(z)))


# ---- Qwen's and Wan's: made for video. A single picture is a film of one frame, with nothing before it, so of
# every filter that spans three frames only the slice for the present frame does anything: flat filters are left ----

class Level(nn.Module):
    """Brings every spot to the same loudness."""

    def __init__(self, wide):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(wide, 1, 1))
        self.loud = wide ** 0.5

    def forward(self, x):
        return F.normalize(x, dim=1) * self.loud * self.gamma


class FilmBlock(nn.Module):
    def __init__(self, inp, out):
        super().__init__()
        self.norm1, self.conv1, self.norm2, self.conv2 = Level(inp), nn.Conv2d(inp, out, 3, padding=1), Level(out), nn.Conv2d(out, out, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(inp, out, 1) if inp != out else None

    forward = Block.forward


class FilmAttention(nn.Module):
    def __init__(self, wide):
        super().__init__()
        self.norm, self.to_qkv, self.proj = Level(wide), nn.Conv2d(wide, 3 * wide, 1), nn.Conv2d(wide, wide, 1)

    def forward(self, x):
        q, k, v = self.to_qkv(self.norm(x)).flatten(2).transpose(1, 2).chunk(3, -1)
        return x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape))


class FilmSize(nn.Module):
    """Half or double size; the filter is the second thing in the makers' list."""

    def __init__(self, inp, out, smaller):
        super().__init__()
        self.smaller = smaller
        self.resample = nn.ModuleList([nn.Identity(), nn.Conv2d(inp, out, 3, stride=2 if smaller else 1, padding=0 if smaller else 1)])

    def forward(self, x):
        return self.resample[1](F.pad(x, (0, 1, 0, 1)) if self.smaller else F.interpolate(x, scale_factor=2.0, mode="nearest-exact"))


class FilmStep(nn.Module):
    def __init__(self, inp, out, larger):
        super().__init__()
        self.resnets = nn.ModuleList([FilmBlock(inp if i == 0 else out, out) for i in range(3)])
        if larger:
            self.upsamplers = nn.ModuleList([FilmSize(out, out // 2, False)])
        self.larger = larger

    def forward(self, x):
        for block in self.resnets:
            x = block(x)
        return self.upsamplers[0](x) if self.larger else x


class FilmEncoder(nn.Module):
    def __init__(self, base, mult, code):
        super().__init__()
        sizes, row = [base * m for m in (1, *mult)], []
        for i, (inp, out) in enumerate(zip(sizes[:-1], sizes[1:])):
            row += [FilmBlock(inp, out), FilmBlock(out, out)] + ([FilmSize(out, out, True)] if i < len(mult) - 1 else [])
        self.conv_in, self.down_blocks = nn.Conv2d(3, sizes[0], 3, padding=1), nn.ModuleList(row)
        self.mid_block = Middle(sizes[-1], FilmBlock, FilmAttention)
        self.norm_out, self.conv_out = Level(sizes[-1]), nn.Conv2d(sizes[-1], 2 * code, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for step in self.down_blocks:
            x = step(x)
        return self.conv_out(F.silu(self.norm_out(self.mid_block(x))))


class FilmDecoder(nn.Module):
    def __init__(self, base, mult, code):
        super().__init__()
        sizes = [base * m for m in (mult[-1], *mult[::-1])]
        self.conv_in = nn.Conv2d(code, sizes[0], 3, padding=1)
        self.mid_block = Middle(sizes[0], FilmBlock, FilmAttention)
        self.up_blocks = nn.ModuleList([FilmStep(inp if i == 0 else inp // 2, out, i < len(mult) - 1) for i, (inp, out) in enumerate(zip(sizes[:-1], sizes[1:]))])
        self.norm_out, self.conv_out = Level(sizes[-1]), nn.Conv2d(sizes[-1], 3, 3, padding=1)

    def forward(self, z):
        z = self.mid_block(self.conv_in(z))
        for step in self.up_blocks:
            z = step(z)
        return self.conv_out(F.silu(self.norm_out(z)))


# ---- the readers ----

OLD_NAMES = {".query.": ".to_q.", ".key.": ".to_k.", ".value.": ".to_v.", ".proj_attn.": ".to_out.0."}


def flat_filters(state):
    """Filters over three frames (5 sizes) cut down to the present frame, the last one."""
    out = {}
    for name, value in state.items():
        if ".time_conv." in name:  # only used between frames
            continue
        out[name] = value[:, :, -1] if value.dim() == 5 else value[:, 0] if name.endswith("gamma") and value.dim() == 4 else value
    return out


class Editor(nn.Module):
    """One reader and its painter. `code` turns a picture (1 x 3 x H x W in 0..1, sides multiples of 16)
    into the inner copy (1 x code x H/8 x W/8); `back` paints an inner copy."""

    cell = 8

    def __init__(self, name, how):
        super().__init__()
        self.name, self.film = name, "base_dim" in how
        if self.film:
            code = how["z_dim"]
            self.encoder = FilmEncoder(how["base_dim"], how["dim_mult"], code)
            self.decoder = FilmDecoder(how["base_dim"], how["dim_mult"], code)
        else:
            code, sizes = how["latent_channels"], how["block_out_channels"]
            if how["layers_per_block"] != 2 or how.get("norm_num_groups", 32) != 32 or not how.get("mid_block_add_attention", True):
                raise ValueError(f"{name} is built another way than this file knows")
            self.encoder, self.decoder = Encoder(sizes, code), Decoder(sizes, code)
        self.quant_conv = nn.Conv2d(2 * code, 2 * code, 1) if self.film or how.get("use_quant_conv", True) else nn.Identity()
        self.post_quant_conv = nn.Conv2d(code, code, 1) if self.film or how.get("use_post_quant_conv", True) else nn.Identity()
        self.channels = code
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def take(self, state):
        """The makers' numbers, every one of them in its place."""
        state = flat_filters(state) if self.film else {self.renamed(k): v for k, v in state.items() if not k.startswith("bn.")}
        own = self.state_dict()
        for name, value in state.items():  # an old way of writing the attention's filters
            if name in own and own[name].dim() == 2 and value.dim() == 4:
                state[name] = value[:, :, 0, 0]
        self.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
        return self

    @staticmethod
    def renamed(name):
        for old, new in OLD_NAMES.items():
            name = name.replace(old, new)
        return name

    def code(self, x):
        return self.quant_conv(self.encoder(x * 2.0 - 1.0))[:, : self.channels]

    def back(self, z):
        return (self.decoder(self.post_quant_conv(z)) * 0.5 + 0.5).clamp(0.0, 1.0)


def here():
    return [n for n in NAMES if (FOLDER / n / "model.safetensors").is_file() and (FOLDER / n / "config.json").is_file()]


def reader(name):
    from safetensors.torch import load_file

    how = json.loads((FOLDER / name / "config.json").read_text(encoding="utf-8"))
    return Editor(name, how).take(load_file(str(FOLDER / name / "model.safetensors")))


def readers(names):
    missing = [n for n in names if n not in here()]
    if missing:
        raise ValueError(f"not here: {', '.join(missing)}; here are: {', '.join(here()) or 'none'}")
    return [reader(n) for n in names]
