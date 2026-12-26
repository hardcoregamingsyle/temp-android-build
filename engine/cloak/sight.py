"""The small AI the phone works against: MobileSAM's reader (TinyViT, 6 M numbers) with its way back written out by hand.

PyTorch finds the way back by itself; the phone's C code (app/native/sight.c) cannot. This file is its model, step by step, and
its test: `pull()` gives the same answer as PyTorch (tests/sight_test.py). Everything is laid out as places x channels, the
batch norms are folded into the convolutions.

    sight = Sight(encoder)                        the encoder of MobileSAM, for pieces of 512 x 512 pixels
    before = sight.read(piece)                    what it holds of a piece (1024 places x 256 numbers), piece: 3 x 512 x 512 in 0..1
    goal, way = sight.pull(noised, before)        how alike the noised piece still is, and what every pixel should change by to be less so
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SIDE = 512
MEAN, SPREAD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)


def _folded(part):
    """A convolution with its batch norm folded in: (weights, bias, step, groups)."""
    c = part.fuse()
    return c.weight.detach(), c.bias.detach(), c.stride[0], c.groups


def bend(x):
    """GELU."""
    return 0.5 * x * (1.0 + torch.erf(x * math.sqrt(0.5)))


def bend_slope(x):
    return 0.5 * (1.0 + torch.erf(x * math.sqrt(0.5))) + x * torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def conv(x, part):
    w, b, step, groups = part
    return F.conv2d(x, w, b, step, w.shape[-1] // 2, 1, groups)


def conv_back(g, part, shape):
    w, _, step, groups = part
    pad = w.shape[-1] // 2
    spare = shape[-1] - ((g.shape[-1] - 1) * step - 2 * pad + w.shape[-1])
    return F.conv_transpose2d(g, w, None, step, pad, spare, groups)


def even(x, gain, shift, eps):
    """Layer norm over the last side: (answer, what the way back needs)."""
    low = x - x.mean(-1, keepdim=True)
    size = torch.sqrt((low * low).mean(-1, keepdim=True) + eps)
    y = low / size
    return y * gain + shift, (y, size, gain)


def even_back(g, kept):
    y, size, gain = kept
    g = g * gain
    return (g - g.mean(-1, keepdim=True) - y * (g * y).mean(-1, keepdim=True)) / size


class Sight:
    def __init__(self, encoder):
        e = encoder
        self.enter = [_folded(e.patch_embed.seq[0]), _folded(e.patch_embed.seq[2])]
        self.first = [[_folded(b.conv1), _folded(b.conv2), _folded(b.conv3)] for b in e.layers[0].blocks]
        self.merges = [[_folded(m.conv1), _folded(m.conv2), _folded(m.conv3)] for m in (layer.downsample for layer in e.layers[:3])]
        self.stages = [[self._block(b) for b in layer.blocks] for layer in e.layers[1:]]
        n = e.neck
        self.neck = (n[0].weight.detach(), n[1].weight.detach(), n[1].bias.detach(), n[2].weight.detach(), n[3].weight.detach(), n[3].bias.detach())
        self.neck_eps = n[1].eps

    @staticmethod
    def _block(b):
        a, m = b.attn, b.mlp
        linear = lambda l: (l.weight.detach(), l.bias.detach())  # noqa: E731
        norm = lambda l: (l.weight.detach(), l.bias.detach(), l.eps)  # noqa: E731
        bias = a.attention_biases.detach()[:, a.attention_bias_idxs]
        return dict(window=b.window_size, heads=a.num_heads, norm1=norm(a.norm), qkv=linear(a.qkv), bias=bias, proj=linear(a.proj),
                    local=_folded(b.local_conv), norm2=norm(m.norm), up=linear(m.fc1), down=linear(m.fc2))

    # ---- one block of a stage: x is places-down x places-across x channels ----

    @staticmethod
    def _windows(x, n):
        h, w, c = x.shape
        x = F.pad(x, (0, 0, 0, -w % n, 0, -h % n))
        H, W = x.shape[:2]
        return x.view(H // n, n, W // n, n, c).transpose(1, 2).reshape(-1, n * n, c)

    @staticmethod
    def _whole(x, n, h, w):
        H, W = (h + n - 1) // n, (w + n - 1) // n
        return x.view(H, W, n, n, -1).transpose(1, 2).reshape(H * n, W * n, -1)[:h, :w]

    def _attend(self, x, b, tape):
        h, w, c = x.shape
        n, heads = b["window"], b["heads"]
        q, keep = even(self._windows(x, n), *b["norm1"])  # (the empty places past the edge are looked at too, as in the original)
        q = q @ b["qkv"][0].t() + b["qkv"][1]
        q = q.view(len(q), n * n, heads, 3 * c // heads).transpose(1, 2)
        q, k, v = q.split(c // heads, -1)
        scale = (c // heads) ** -0.5
        look = ((q @ k.transpose(-2, -1)) * scale + b["bias"]).softmax(-1)
        y = (look @ v).transpose(1, 2).reshape(-1, n * n, c)
        tape.append((keep, q, k, v, look, scale))
        return self._whole(y @ b["proj"][0].t() + b["proj"][1], n, h, w)

    def _attend_back(self, g, b, tape):
        h, w, c = g.shape
        n, heads = b["window"], b["heads"]
        keep, q, k, v, look, scale = tape.pop()
        g = self._windows(g, n) @ b["proj"][0]
        g = g.view(len(g), n * n, heads, c // heads).transpose(1, 2)
        gv = look.transpose(-2, -1) @ g
        ga = g @ v.transpose(-2, -1)
        ga = look * (ga - (ga * look).sum(-1, keepdim=True)) * scale
        gq, gk = ga @ k, ga.transpose(-2, -1) @ q
        g = torch.cat((gq, gk, gv), -1).transpose(1, 2).reshape(-1, n * n, 3 * c) @ b["qkv"][0]
        return self._whole(even_back(g, keep), n, h, w)

    @staticmethod
    def _by_place(x, part, step_back=None):
        """A convolution on places x channels."""
        y = x.permute(2, 0, 1)[None]
        return (conv(y, part) if step_back is None else conv_back(y, part, step_back))[0].permute(1, 2, 0)

    def _step(self, x, b, tape):
        x = x + self._attend(x, b, tape)
        x = self._by_place(x, b["local"])
        y, keep = even(x, *b["norm2"])
        y = y @ b["up"][0].t() + b["up"][1]
        tape.append((keep, y))
        return x + bend(y) @ b["down"][0].t() + b["down"][1]

    def _step_back(self, g, b, tape):
        keep, y = tape.pop()
        g = g + even_back(((g @ b["down"][0]) * bend_slope(y)) @ b["up"][0], keep)
        g = self._by_place(g, b["local"], g.shape[:2])
        return g + self._attend_back(g, b, tape)

    # ---- the whole reader ----

    def _forward(self, piece, tape):
        x = (piece * 255.0 - piece.new_tensor(MEAN)[:, None, None]) / piece.new_tensor(SPREAD)[:, None, None]
        x = conv(x[None], self.enter[0])
        tape.append(x)
        x = conv(bend(x), self.enter[1])
        for one, two, three in self.first:
            a = conv(x, one)
            b = conv(bend(a), two)
            c = conv(bend(b), three) + x
            tape.append((a, b, c))
            x = bend(c)
        for i, merge in enumerate(self.merges):
            a = conv(x, merge[0])
            b = conv(bend(a), merge[1])
            tape.append((a, b))
            x = conv(bend(b), merge[2])[0].permute(1, 2, 0)
            for b in self.stages[i]:
                x = self._step(x, b, tape)
            if i < 2:
                x = x.permute(2, 0, 1)[None]
        w1, g1, s1, w2, g2, s2 = self.neck
        x, keep = even(x @ w1[:, :, 0, 0].t(), g1, s1, self.neck_eps)
        tape.append(keep)
        x, keep = even(self._by_place(x, (w2, None, 1, 1)), g2, s2, self.neck_eps)
        tape.append(keep)
        return x

    def _backward(self, g, tape):
        w1, _, _, w2, _, _ = self.neck
        g = self._by_place(even_back(g, tape.pop()), (w2, None, 1, 1), g.shape[:2])
        g = even_back(g, tape.pop()) @ w1[:, :, 0, 0]
        for i in (2, 1, 0):
            for b in reversed(self.stages[i]):
                g = self._step_back(g, b, tape)
            a, b = tape.pop()
            merge = self.merges[i]
            g = conv_back(g.permute(2, 0, 1)[None], merge[2], b.shape) * bend_slope(b)
            g = conv_back(g, merge[1], a.shape) * bend_slope(a)
            g = conv_back(g, merge[0], a.shape)
            if i:
                g = g[0].permute(1, 2, 0)
        for one, two, three in reversed(self.first):
            a, b, c = tape.pop()
            g = g * bend_slope(c)
            g = g + conv_back(conv_back(conv_back(g, three, b.shape) * bend_slope(b), two, a.shape) * bend_slope(a), one, a.shape)
        a = tape.pop()
        g = conv_back(conv_back(g, self.enter[1], a.shape) * bend_slope(a), self.enter[0], (SIDE, SIDE))
        return g[0] * 255.0 / g.new_tensor(SPREAD)[:, None, None]

    @torch.no_grad()
    def read(self, piece):
        return self._forward(piece, []).reshape(-1, 256)

    @torch.no_grad()
    def pull(self, piece, before):
        tape = []
        f = self._forward(piece, tape)
        shape, f = f.shape, f.reshape(-1, 256)
        middle = before.mean(0)
        u, v = f - middle, before - middle
        nu, nv = u.norm(dim=1, keepdim=True).clamp(min=1e-8), v.norm(dim=1, keepdim=True).clamp(min=1e-8)
        alike = (u * v).sum(1, keepdim=True) / (nu * nv)
        g = 2.0 * (v / (nu * nv) - alike * u / (nu * nu)) / len(u)
        return float(2.0 * (1.0 + alike).mean()), self._backward(g.view(shape), tape)
