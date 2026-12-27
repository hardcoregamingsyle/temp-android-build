"""Writes down one look of a small AI at a photo, there and back, as an .onnx file: what the phone runs (app/native/spot.c).

    python spot_export.py <folder> mobilesam,efficientsam,sam2,efficientvit,u2netp [asked=1] [check] [whole] [halves]
    python spot_export.py <folder> <recipe file>                                    (its words ais, asked, scraps, drown and guide count)

A cut-out AI reads a piece of the photo, a finder of people all of it. What goes in: the picture with noise and the one
without (1 x 3 x side x side, 0..1) and, for some, where the piece lies ("at", in 32nds of the photo). What comes out: "way",
which way every pixel should go; "goal", how far the noise is from its goal (cloak/real/base.py, drowned); and from a finder
"found", where it saw people in the picture without noise. PyTorch itself writes the list of steps, way back included; here
each step becomes a step of the file, whatever does not depend on the inputs is worked out beforehand, and the weights are
kept in half precision (whole: in full). halves: the large products are worked out in half precision too.
asked=1: a cut-out AI is also asked for the person (spot_ask.py); then the file wants to know where to click ("clicks", "boxes",
in shares of the AI's square) and where the person and the photo are ("who", in cells). scraps=1: it should answer with a scrap.
drown=0: only the questions count, and the picture without noise is not needed.
guide=1: the first of them is only asked where the people are, so its file holds the way there and no way back.
check: the usual runner does the file, and both must give the same.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_real as R  # noqa: E402
import spot_ask as A  # noqa: E402
from cloak.real import pieces  # noqa: E402
from cloak.real.base import drowned  # noqa: E402
from cloak.real.hard import finder_team  # noqa: E402
from cloak.real.inside import Inside  # noqa: E402
from cloak.real.pieces import Pieces  # noqa: E402
from cloak.real.pointed import Pointed  # noqa: E402
from onnx_check import CODES, field, place, setting, tensor  # noqa: E402

SAME = ("alias", "clone", "detach", "lift_fresh_copy", "contiguous")
SHAPED = ("view", "_unsafe_view", "reshape", "unsqueeze", "squeeze", "flatten")
BLANK = ("full", "full_like", "zeros", "zeros_like", "ones", "ones_like", "empty", "empty_like", "scalar_tensor", "arange")
ONE_TO_ONE = {"erf": "Erf", "exp": "Exp", "sqrt": "Sqrt", "neg": "Neg", "tanh": "Tanh", "relu": "Relu", "sin": "Sin", "cos": "Cos", "abs": "Abs", "logical_not": "Not", "sign": "Sign", "sigmoid": "Sigmoid", "log": "Log"}
PAIRS = {"mul": "Mul", "add": "Add", "sub": "Sub", "div": "Div"}
ASKED = {"eq": "Equal", "le": "LessOrEqual", "lt": "Less", "ge": "GreaterOrEqual", "gt": "Greater"}


class Sheet:
    """The steps written so far. A value is a torch tensor (known beforehand) or the name of what a step gives."""

    def __init__(self):
        self.steps, self.fixed, self.count, self.held, self.yes = [], {}, 0, {}, set()  # yes: the names that stand for yes or no, not for numbers

    def fix(self, v, whole=False):
        v = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, np.int64 if whole else np.float32)
        v = np.ascontiguousarray(v).reshape(v.shape)
        mark = lambda a: (a.dtype.str, a.shape, hashlib.sha1(a.tobytes()).digest())  # noqa: E731
        key = mark(v)
        if key not in self.held:
            turned = self.held.get(mark(np.ascontiguousarray(v.T))) if v.ndim == 2 and v.size > 256 else None
            self.held[key] = f"c{len(self.held)}"
            if turned:  # the way back uses the same weights the other way round: they lie in the file once
                self.steps.append(("Transpose", [turned], [self.held[key]], {"perm": [1, 0]}, ""))
            else:
                self.fixed[self.held[key]] = v
        return self.held[key]

    def add(self, kind, inputs, outs=1, domain="", **how):
        if kind in ("ReduceSum", "ReduceMean", "Mul", "Div", "Add", "Sub", "MatMul"):  # (counting and weighing wants numbers)
            inputs = [self.add("Cast", [n], to=1) if isinstance(n, str) and n in self.yes else n for n in inputs]
        self.count += 1
        names = [f"s{self.count}" + ("" if outs == 1 else f"_{i}") for i in range(outs)]
        self.steps.append((kind, [n if isinstance(n, str) else self.fix(n) for n in inputs], names, how, domain))
        if kind in ASKED.values() or kind == "Not" or kind in ("Expand", "Reshape") and inputs[0] in self.yes:
            self.yes.update(names)
        return names[0] if outs == 1 else names


class Lazy:
    """A value that would only be a smaller one repeated: most steps repeat it by themselves."""

    def __init__(self, name, own, shape):
        self.name, self.own, self.shape = name, own, shape


def _translate(sheet, op, args, kwargs, at, out, name_of):
    """One step of PyTorch as steps of the file. at: the shapes of the inputs (None: no tensor); out: PyTorch's own answer."""
    base = op.split(".")[0].rstrip("_") if op not in ("_softmax.default", "_unsafe_view.default") else op.split(".")[0]
    x, shapes = args[0] if args else None, [s for s in at if s is not None]
    full = lambda v: name_of(v, True)  # noqa: E731
    loose = lambda v: name_of(v, False)  # noqa: E731
    if base in SAME:
        return x
    if base in ("_to_copy", "to_copy", "to"):
        return sheet.add("Cast", [full(x)], to=1) if isinstance(x, str) and x in sheet.yes and out.is_floating_point() else x
    if base in SHAPED:
        return sheet.add("Reshape", [full(x), sheet.fix(list(out.shape), True)])
    if base == "permute":
        return sheet.add("Transpose", [full(x)], perm=[d % out.ndim for d in args[1]])
    if base == "expand":
        return Lazy(full(x), shapes[0], tuple(out.shape)) if len(shapes[0]) == out.ndim else Lazy(sheet.add("Reshape", [full(x), sheet.fix([1] * (out.ndim - len(shapes[0])) + list(shapes[0]), True)]), (1,) * (out.ndim - len(shapes[0])) + tuple(shapes[0]), tuple(out.shape))
    if base == "copy":
        return args[1] if tuple(shapes[1]) == tuple(out.shape) else sheet.add("Expand", [full(args[1]), sheet.fix(list(out.shape), True)])
    if base in PAIRS:
        y, alpha = args[1], kwargs.get("alpha", args[2] if len(args) > 2 else 1)
        own = [v.own if isinstance(v, Lazy) else tuple(v.shape) if torch.is_tensor(v) else () if isinstance(v, (int, float)) else at[i] for i, v in enumerate((x, y))]
        x, y = (torch.tensor(float(v)) if isinstance(v, (int, float)) else v for v in (x, y))
        if alpha != 1:
            y = sheet.add("Mul", [loose(y), torch.tensor(float(alpha))])
        what, got = sheet.add(PAIRS[base], [loose(x), loose(y)]), tuple(np.broadcast_shapes(*own))
        return what if got == tuple(out.shape) else Lazy(what, got, tuple(out.shape))
    if base in ONE_TO_ONE:
        return Lazy(sheet.add(ONE_TO_ONE[base], [x.name]), x.own, x.shape) if isinstance(x, Lazy) else sheet.add(ONE_TO_ONE[base], [full(x)])
    if base == "rsqrt":
        return sheet.add("Reciprocal", [sheet.add("Sqrt", [full(x)])])
    if base == "reciprocal":
        return sheet.add("Reciprocal", [full(x)])
    if base in ASKED:
        if args[1] == float("-inf"):  # (is a row of an attention masked out altogether? There are no masks here)
            return torch.zeros(out.shape, dtype=torch.bool)
        return sheet.add(ASKED[base], [full(x), full(args[1]) if isinstance(args[1], (str, Lazy)) or torch.is_tensor(args[1]) else torch.tensor(float(args[1]))])
    if base == "where":
        if torch.is_tensor(x) and (x.all() or not x.any()):
            v = args[1] if x.all() else args[2]
            return v if torch.is_tensor(v) and v.shape == out.shape or isinstance(v, str) else sheet.add("Expand", [full(v), sheet.fix(list(out.shape), True)])
        return sheet.add("Where", [loose(a) for a in args[:3]])
    if base in ("mm", "bmm", "matmul"):
        return sheet.add("MatMul", [full(x), full(args[1])])
    if base == "addmm":
        assert kwargs.get("alpha", 1) == 1 and kwargs.get("beta", 1) == 1
        return sheet.add("Add", [sheet.add("MatMul", [full(args[1]), full(args[2])]), loose(x)])
    if base == "gelu":
        return sheet.add("Gelu" if kwargs.get("approximate", "none") == "none" else "FastGelu", [full(x)], domain="com.microsoft")
    if base == "pow":
        if not isinstance(args[1], (int, float)):
            raise NotImplementedError(op)
        if args[1] == 2:
            return sheet.add("Mul", [full(x), full(x)])
        if args[1] == 1:
            return x
        return sheet.add("Sqrt", [full(x)]) if args[1] == 0.5 else sheet.add("Pow", [full(x), torch.tensor(float(args[1]))])
    if base in ("clamp_min", "clamp_max"):
        return sheet.add("Max" if base == "clamp_min" else "Min", [full(x), torch.tensor(float(args[1]))])
    if base == "clamp":
        low, high = (list(args[1:]) + [None, None])[:2]
        x = full(x)
        x = x if low is None else sheet.add("Max", [x, torch.tensor(float(low))])
        return x if high is None else sheet.add("Min", [x, torch.tensor(float(high))])
    if base in ("sum", "mean"):
        axes = [d % len(shapes[0]) for d in args[1]] if len(args) > 1 and args[1] is not None and len(args[1]) else list(range(len(shapes[0])))
        keep = int(bool(args[2])) if len(args) > 2 else 0
        if isinstance(x, Lazy) and all(x.own[d] == x.shape[d] for d in axes):
            own = tuple(1 if d in axes else n for d, n in enumerate(x.own)) if keep else tuple(n for d, n in enumerate(x.own) if d not in axes)
            what = sheet.add("ReduceSum", [x.name, sheet.fix(axes, True)], keepdims=keep) if base == "sum" else sheet.add("ReduceMean", [x.name], axes=axes, keepdims=keep)
            return Lazy(what, own, tuple(out.shape))
        return sheet.add("ReduceSum", [full(x), sheet.fix(axes, True)], keepdims=keep) if base == "sum" else sheet.add("ReduceMean", [full(x)], axes=axes, keepdims=keep)
    if base in ("amax", "amin"):
        axes = [d % len(shapes[0]) for d in args[1]] if len(args) > 1 and len(args[1]) else list(range(len(shapes[0])))
        return sheet.add("ReduceMax" if base == "amax" else "ReduceMin", [full(x)], axes=axes, keepdims=int(bool(args[2])) if len(args) > 2 else 0)
    if base == "_softmax" or base == "softmax":
        return sheet.add("Softmax", [full(x)], axis=args[1] % out.ndim)
    if base == "slice":
        dim, start, end, step = (list(args[1:]) + [0, None, None, 1][len(args) - 1:])[:4]
        n = shapes[0][dim]
        start, end = 0 if start is None else start, n if end is None else min(end, n)
        if start % n == 0 and end == n and step == 1:
            return x
        return sheet.add("Slice", [full(x)] + [sheet.fix([int(v)], True) for v in (start, end, dim % len(shapes[0]), step)])
    if base == "select":
        dim, i = args[1] % len(shapes[0]), args[2]
        return sheet.add("Gather", [full(x), sheet.fix(np.int64(i % shapes[0][dim]), True)], axis=dim)
    if base == "index":  # (a picture made larger by repeating its places: a row number for every new row, a column number for every new column)
        picked = [(d, v) for d, v in enumerate(args[1]) if v is not None]
        if len(picked) == 1 and torch.is_tensor(picked[0][1]) and picked[0][1].ndim == 1 and picked[0][1].dtype == torch.int64:
            return sheet.add("Gather", [full(x), picked[0][1]], axis=picked[0][0])
        if len(picked) != 2:
            raise NotImplementedError(f"{op} {[(d, tuple(v.shape), v.dtype) for d, v in picked]}")
        (_, rows), (_, across) = picked
        if len(args[1]) != 4 or args[1][0] is not None or args[1][1] is not None or rows.shape != (out.shape[2], 1) or across.numel() != out.shape[3]:
            raise NotImplementedError(op)
        return sheet.add("Gather", [sheet.add("Gather", [full(x), rows.flatten()], axis=2), across.flatten()], axis=3)
    if base == "slice_scatter":
        dim, start, end, step = (list(args[2:]) + [0, None, None, 1][len(args) - 2:])[:4]
        n = shapes[0][dim]
        start, end = (d if v is None else max(0, n + v) if v < 0 else min(v, n) for v, d in ((start, 0), (end, n)))
        assert step == 1
        if start == 0 and end == n:
            return args[1]
        if torch.is_tensor(x) and not x.any():
            pads = [0] * (2 * out.ndim)
            pads[dim], pads[out.ndim + dim] = start, n - end
            return sheet.add("Pad", [full(args[1]), sheet.fix(pads, True)])
        cut = lambda a, b: sheet.add("Slice", [full(x)] + [sheet.fix([int(v)], True) for v in (a, b, dim, 1)])  # noqa: E731
        return sheet.add("Concat", ([cut(0, start)] if start else []) + [full(args[1])] + ([cut(end, n)] if end < n else []), axis=dim)
    if base == "split_with_sizes":
        return sheet.add("Split", [full(x), sheet.fix(list(args[1]), True)], outs=len(args[1]), axis=(args[2] if len(args) > 2 else 0) % len(shapes[0])) if len(args[1]) > 1 else [x]
    if base == "cat":
        return sheet.add("Concat", [full(v) for v in x], axis=(args[1] if len(args) > 1 else 0) % out.ndim)
    if base == "constant_pad_nd":
        pads, nd, x = [0] * (2 * out.ndim), out.ndim, full(x)
        for i in range(len(args[1]) // 2):
            pads[nd - 1 - i], pads[2 * nd - 1 - i] = args[1][2 * i], args[1][2 * i + 1]
        value = args[2] if len(args) > 2 else 0
        if any(p > 0 for p in pads):
            x = sheet.add("Pad", [x, sheet.fix([max(p, 0) for p in pads], True)] + ([torch.tensor(float(value))] if value else []))
        cut = [d for d in range(nd) if pads[d] < 0 or pads[nd + d] < 0]
        if cut:
            x = sheet.add("Slice", [x, sheet.fix([max(-pads[d], 0) for d in cut], True), sheet.fix([shapes[0][d] + max(pads[d], 0) + max(pads[nd + d], 0) - max(-pads[nd + d], 0) for d in cut], True), sheet.fix(cut, True)])
        return x
    if base == "convolution":
        x, w, b, stride, pad, dilation, turned, spare, groups = args
        two = lambda v: [int(v[0]), int(v[-1])]  # noqa: E731
        if turned:
            return sheet.add("ConvTranspose", [full(x), full(w)] + ([full(b)] if b is not None else []), strides=two(stride), pads=two(pad) * 2, dilations=two(dilation), group=groups, output_padding=two(spare))
        return sheet.add("Conv", [full(x), full(w)] + ([full(b)] if b is not None else []), strides=two(stride), pads=two(pad) * 2, dilations=two(dilation), group=groups, kernel_shape=list(shapes[1][2:]))
    if base == "convolution_backward":
        g, x, w, _, stride, pad, dilation, turned, spare, groups, wanted = args
        assert list(wanted) == [True, False, False], wanted
        two = lambda v: [int(v[0]), int(v[-1])]  # noqa: E731
        stride, pad, dilation, side = two(stride), two(pad), two(dilation), shapes[2][2:]
        if turned:
            return [sheet.add("Conv", [full(g), full(w)], strides=stride, pads=pad * 2, dilations=dilation, group=groups, kernel_shape=list(side)), None, None]
        left = [shapes[1][2 + i] - ((shapes[0][2 + i] - 1) * stride[i] - 2 * pad[i] + dilation[i] * (side[i] - 1) + 1) for i in range(2)]
        return [sheet.add("ConvTranspose", [full(g), full(w)], strides=stride, pads=pad * 2, dilations=dilation, group=groups, output_padding=left, kernel_shape=list(side)), None, None]
    if base == "native_batch_norm":
        x, w, b, mean, var, training, _, eps = args
        assert not training
        k = (1 if w is None else w) / torch.sqrt(var + eps)
        side = (1, -1) + (1,) * (len(shapes[0]) - 2)
        return [sheet.add("Add", [sheet.add("Mul", [full(x), k.reshape(side)]), ((0 if b is None else b) - mean * k).reshape(side)]), None, None]
    if base == "native_layer_norm":
        x, shape, w, b, eps = args
        return sheet.add("LayerNormalization", [full(x), full(w) if w is not None else torch.ones(shape)] + ([full(b)] if b is not None else []), outs=3, axis=-len(shape), epsilon=float(eps))
    if base == "native_group_norm":
        x, w, b, n, c, _, groups, eps = args
        assert groups == 1 and len(shapes[0]) == 4
        x, all_of_it = full(x), dict(axes=[1, 2, 3], keepdims=1)
        middle = sheet.add("ReduceMean", [x], **all_of_it)
        off = sheet.add("Sub", [x, middle])
        spread = sheet.add("Reciprocal", [sheet.add("Sqrt", [sheet.add("Add", [sheet.add("ReduceMean", [sheet.add("Mul", [off, off])], **all_of_it), torch.tensor(float(eps))])])])
        y = sheet.add("Mul", [off, spread])
        y = y if w is None else sheet.add("Mul", [y, w.reshape(1, -1, 1, 1)])
        y = y if b is None else sheet.add("Add", [y, b.reshape(1, -1, 1, 1)])
        return [y] + [sheet.add("Reshape", [v, sheet.fix([n, 1], True)]) for v in (middle, spread)]
    if base == "avg_pool2d_backward":  # every place of the pool goes back to all the pixels it was made of
        g, was, side, stride = args[0], shapes[1][2:], args[2], args[3] if len(args) > 3 and args[3] else args[2]
        ky, kx = int(side[0]), int(side[-1])
        assert [ky, kx] == [int(stride[0]), int(stride[-1])] and was == (ky * shapes[0][2], kx * shapes[0][3]) and not any(args[4])
        g = sheet.add("Mul", [full(g), torch.tensor(1.0 / (ky * kx))])
        if tuple(shapes[0][2:]) == (1, 1):
            return Lazy(g, shapes[0], tuple(out.shape))
        return sheet.add("Gather", [sheet.add("Gather", [g, sheet.fix(np.arange(was[0]) // ky, True)], axis=2), sheet.fix(np.arange(was[1]) // kx, True)], axis=3)
    if base == "index_select":
        return sheet.add("Gather", [full(x), args[2].flatten()], axis=args[1] % len(shapes[0]))
    if base == "hardtanh":
        low, high = (list(args[1:]) + [-1.0, 1.0][len(args) - 1 :])[:2]
        return sheet.add("Min", [sheet.add("Max", [full(x), torch.tensor(float(low))]), torch.tensor(float(high))])
    if base in ("max_pool2d_with_indices", "max_pool2d_with_indices_backward"):
        back = base.endswith("backward")
        x, side, stride = (args[1], args[2], args[3]) if back else (args[0], args[1], args[2] if len(args) > 2 and args[2] else args[1])
        side, stride, more = [int(side[0]), int(side[-1])], [int(stride[0]), int(stride[-1])], args[4 if back else 3 :]
        assert not (more and any(more[0])) and (shapes[1 if back else 0][2] - side[0]) % stride[0] == 0
        best = sheet.add("MaxPool", [full(x)], outs=2, kernel_shape=side, strides=stride)
        return best if not back else sheet.add("MaxUnpool", [full(args[0]), best[1], sheet.fix(list(out.shape), True)], kernel_shape=side, strides=stride)
    if base == "avg_pool2d":
        side, stride = args[1], args[2] if len(args) > 2 and args[2] else args[1]
        assert not any(args[3]) if len(args) > 3 else True
        return sheet.add("AveragePool", [full(x)], kernel_shape=[int(side[0]), int(side[-1])], strides=[int(stride[0]), int(stride[-1])])
    if base == "upsample_nearest2d_backward":
        ky, kx = shapes[0][2] // out.shape[2], shapes[0][3] // out.shape[3]
        assert shapes[0][2:] == (ky * out.shape[2], kx * out.shape[3])
        return sheet.add("Mul", [sheet.add("AveragePool", [full(args[0])], kernel_shape=[ky, kx], strides=[ky, kx]), torch.tensor(float(ky * kx))])
    if base.startswith(("upsample_", "_upsample_")):  # each side by itself: every new pixel is a fixed mixture of old ones
        back = base.endswith("backward")
        size, was = (args[1], args[2][2:]) if back else (args[1], shapes[0][2:])
        if list(size) == list(was):
            return x
        how = "bicubic" if "bicubic" in base else "bilinear" if "bilinear" in base else "nearest"
        about = dict(mode=how, antialias="_aa" in base, align_corners=bool(args[3] if back else args[2])) if how != "nearest" else dict(mode=how)
        down = F.interpolate(torch.eye(was[0]).reshape(1, was[0], was[0], 1).expand(1, was[0], was[0], 2), size=(size[0], 2), **about)[0, :, :, 0]  # old x new
        over = F.interpolate(torch.eye(was[1]).reshape(1, was[1], 1, was[1]).expand(1, was[1], 2, was[1]), size=(2, size[1]), **about)[0, :, 0, :]
        first, second = (down, over.t()) if back else (down.t(), over)
        return sheet.add("MatMul", [sheet.add("MatMul", [first.contiguous(), full(x)]), second.contiguous()])
    raise NotImplementedError(op)


def _given(v):
    """Is it known beforehand?"""
    return v is None or torch.is_tensor(v) or isinstance(v, (list, tuple)) and all(_given(one) for one in v)


def written(look, examples, names, ends=("way", "goal"), made=None):
    """The steps of what `look` does with inputs like the examples. made: inputs that the file works out by itself."""
    from torch._decomp import core_aten_decompositions
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        module = make_fx(look, decomposition_table=core_aten_decompositions(), tracing_mode="real")(*examples)
    module.graph.eliminate_dead_code()
    sheet, now, known = Sheet(), {}, {}
    last = {}
    for n in module.graph.nodes:
        for a in n.all_input_nodes:
            last[a] = n
    feeds, order = {}, iter(zip(names, examples))

    def name_of(v, full):
        if isinstance(v, Lazy):
            return sheet.add("Expand", [v.name, sheet.fix(list(v.shape), True)]) if full and v.own != v.shape else v.name
        return sheet.fix(v) if torch.is_tensor(v) else v

    for n in module.graph.nodes:
        if n.op == "placeholder":
            name, v = next(order)
            now[n], known[n] = v.detach(), name
            if made and name in made:
                known[n] = made[name](sheet, feeds)
            else:
                feeds[name] = v
        elif n.op == "get_attr":
            now[n] = known[n] = getattr(module, n.target)
        elif n.op == "output":
            last_ones = [known[a] for a in n.args[0]]
        else:
            real = lambda v: now[v] if isinstance(v, torch.fx.Node) else v  # noqa: E731
            args, kwargs = torch.fx.map_arg(n.args, real), torch.fx.map_arg(n.kwargs, real)
            with torch.no_grad():
                now[n] = n.target(*args, **kwargs)
            op = getattr(n.target, "__name__", str(n.target)) if n.target.__module__ == "_operator" else str(n.target).replace("aten.", "")
            fresh = op.split(".")[0] in BLANK or all(_given(known[a]) for a in n.all_input_nodes)
            if fresh:
                known[n] = now[n].float() if torch.is_tensor(now[n]) and now[n].dtype == torch.float64 else now[n]
            elif op == "getitem":
                known[n] = known[n.args[0]][n.args[1]]
            else:
                shapes = [tuple(now[a].shape) if isinstance(a, torch.fx.Node) and torch.is_tensor(now[a]) else None for a in n.args]
                told = lambda v: known[v]  # noqa: E731
                known[n] = _translate(sheet, op, torch.fx.map_arg(n.args, told), torch.fx.map_arg(n.kwargs, told), shapes, now[n], name_of)
        for a in n.all_input_nodes:
            if last[a] is n:
                del now[a]
    for name, v in zip(ends, last_ones):
        sheet.steps.append(("Identity", [name_of(v, True)], [name], {}, ""))
    return sheet, feeds, {name: CODES[np.dtype(np.float32)] for name in ends}


def in_halves(sheet, steps, kinds):
    """The large products are to be worked out in half precision: twice as quick on phones that can, and on the others the
    runner itself turns them back. What goes in and out is turned over right before and after."""
    small = {n for n, v in sheet.fixed.items() if v.dtype != np.float32 or v.size > 256 and np.abs(v).max() >= 60000}
    turned, done = set(), []

    def halved(n):
        if n not in turned:
            turned.add(n)
            done.append(("Cast", [n], [n + "r"], {"to": 10}, ""))
        return n + "r"

    for kind, ins, outs, how, domain in steps:
        if kind in kinds and not domain and not small & set(ins):
            done.append((kind, [halved(n) for n in ins], [outs[0] + "r"], how, domain))
            done.append(("Cast", [outs[0] + "r"], outs, {"to": 1}, ""))
            turned.add(outs[0])  # (the next product can take it as it is)
        else:
            done.append((kind, ins, outs, how, domain))
    return done


def packed(sheet, feeds, ends, half=True, about=None, halves=()):
    """The bytes of the file: only what the answers need, the larger numbers in half precision."""
    needed, steps = set(ends), []
    for kind, ins, outs, how, domain in reversed(sheet.steps):
        if needed & set(outs):
            steps.append((kind, ins, outs, how, domain))
            needed |= set(ins)
    steps.reverse()
    if halves:
        steps = in_halves(sheet, steps, halves)
    fixed, more = {}, []
    for name, v in sheet.fixed.items():
        if name not in needed:
            continue
        if half and v.dtype == np.float32 and v.size > 256 and np.abs(v).max() < 60000:
            fixed[name + "h"] = v.astype(np.float16)
            more.append(("Cast", [name + "h"], [name], {"to": 1}, ""))
        else:
            fixed[name] = v
    graph = b"".join(field(1, b"".join(field(1, n) for n in ins) + b"".join(field(2, n) for n in outs) + field(4, kind)
                           + b"".join(field(5, setting(k, v)) for k, v in how.items()) + (field(7, domain) if domain else b"")) for kind, ins, outs, how, domain in more + steps)
    graph += field(2, "look") + b"".join(field(5, tensor(n, v)) for n, v in fixed.items())
    graph += b"".join(field(11, place(n, CODES[np.dtype(np.int64 if v.dtype == torch.int64 else np.float32)], v.shape)) for n, v in feeds.items()) + b"".join(field(12, place(n, kind)) for n, kind in ends.items())
    told = b"".join(field(14, field(1, k) + field(2, v)) for k, v in (about or {}).items())
    return field(1, 8) + field(7, graph) + field(8, field(1, "") + field(2, 17)) + field(8, field(1, "com.microsoft") + field(2, 1)) + told, len(steps)


def _places(sam):
    """What an AI adds to every place of a piece to tell where in the photo it lies: (an example, the steps that work it out
    from "at", in 32nds of the photo), or None for an AI that does not ask."""
    net, side = sam.net, sam.input_size

    def begin(sheet, feeds, scale, i=None):  # where the piece begins in the table, and where it ends
        feeds["at"] = torch.zeros(2, dtype=torch.int64)
        at = "at" if i is None else sheet.add("Gather", ["at", sheet.fix([i], True)], axis=0)
        return sheet.add("Mul", [at, sheet.fix([scale], True)])

    if type(sam).__name__ == "EfficientSam":
        from efficient_sam.efficient_sam_encoder import get_abs_pos

        encoder, n = net.image_encoder, side // 16
        table = get_abs_pos(encoder.pos_embed, encoder.pretrain_use_cls_token, [2 * n, 2 * n]).detach()

        def steps(sheet, feeds):
            first = begin(sheet, feeds, 2)
            cut = sheet.add("Slice", [table, first, sheet.add("Add", [first, sheet.fix([n], True)]), sheet.fix([1, 2], True)])
            return sheet.add("Reshape", [cut, sheet.fix([1, n, n, table.shape[-1]], True)])
        return (lambda top, left: table[:, 2 * top : 2 * top + n, 2 * left : 2 * left + n]), steps
    if type(sam).__name__ == "Sam2Tiny":
        trunk, n = net.image_encoder.trunk, side // 4
        own, tile = trunk.pos_embed.detach(), trunk.pos_embed_window.detach()  # a coarse map that is made larger, and tiles
        curve = F.interpolate(torch.eye(own.shape[-1]).reshape(own.shape[-1], 1, own.shape[-1], 1).expand(-1, 1, -1, 2), size=(2 * n, 2), mode="bicubic")[:, 0, :, 0].t().contiguous()
        k = tile.shape[-1]

        def table(top, left):
            rows, across = curve[8 * top : 8 * top + n], curve[8 * left : 8 * left + n]
            return (rows @ own @ across.t() + tile.tile(1, 1, n // k, n // k)).permute(0, 2, 3, 1)

        def steps(sheet, feeds):
            cut = []
            for i in range(2):
                first = begin(sheet, feeds, 8, i)
                part = sheet.add("Slice", [curve, first, sheet.add("Add", [first, sheet.fix([n], True)]), sheet.fix([0], True)])
                cut.append(sheet.add("Reshape", [part, sheet.fix([n, own.shape[-1]], True)]))
            large = sheet.add("MatMul", [sheet.add("MatMul", [cut[0], own]), sheet.add("Transpose", [cut[1]], perm=[1, 0])])
            return sheet.add("Transpose", [sheet.add("Add", [large, sheet.add("Tile", [tile, sheet.fix([1, 1, n // k, n // k], True)])])], perm=[0, 2, 3, 1])
        return table, steps
    return None


def look_of(name, centred=1.0, loud=1.0, asked=0, scraps=0, drown=1.0, guide=False):
    """One look of an AI as a function of tensors alone, and what is needed to write it down. loud: the way back comes so many
    times larger (half precision knows no very small numbers)."""
    if name not in R.MODELS:
        (eye,) = finder_team([name])
        inner = Inside(eye)
        coarse = lambda found: found if found.shape[-1] <= 128 else F.avg_pool2d(found, max(1, found.shape[-1] // 64))  # noqa: E731
        for p in eye.net.parameters() if hasattr(eye.net, "parameters") else ():
            p.requires_grad_(False)
        if guide:
            return (lambda photo: (coarse(eye.score_at(photo).float()),)), dict(side=eye.side, kind="whole", ends=("found",), place=None, wants=("noised",))

        def look(noised, clean):
            with torch.no_grad():
                found, before = eye.score_at(clean).float(), [m.detach() for m in inner.maps()]
            eye.score_at(noised)
            maps = inner.maps()
            goal = drowned(maps, before, [m.detach().mean((2, 3), keepdim=True) for m in maps], centred)
            (way,) = torch.autograd.grad(goal * loud, noised)
            return way, goal, coarse(found)
        return look, dict(side=eye.side, kind="whole", ends=("way", "goal", "found"), place=None, wants=("noised", "clean"))
    sam = Pieces(Pointed(R.MODELS[name](), seed=1, face=True)).sam
    side = sam.input_size
    sam._read = lambda y, live: sam._reading(y, (side, side))
    for m in sam.net.modules():
        for p in m._parameters.values():
            if p is not None:
                p.requires_grad_(False)
    given = _places(sam)

    def inner(x):
        sam._seen = None
        found = [v.float() for v in sam.features(x)]
        sam._seen = None
        return found

    answers = A.asker(sam) if asked else None

    def asking(noised, clicks, boxes, who, clean=None):
        before = None if clean is None else inner(clean)
        sam._seen = None
        enc = sam._encoded(noised)
        found = sam.feature_maps(enc)
        got, counts = answers(enc, clicks, boxes)
        goals = [(1.0, A.away_from(got.float(), counts, who, clicks, boxes, bool(scraps)))]
        if clean is not None:
            goals.append((drown, drowned([v.float() for v in found], before, [v.detach().mean((2, 3), keepdim=True) for v in found], centred)))
        pull = [0.0] * len(found)
        for weight, goal in goals:  # each of them equally loud
            ways = torch.autograd.grad(goal, found, retain_graph=True)
            size = sum((w * w).sum() for w in ways).sqrt() + 1e-20
            pull = [p + weight * w / size for p, w in zip(pull, ways)]
        (way,) = torch.autograd.grad(sum((p.detach() * f).sum() for p, f in zip(pull, found)) * loud, noised)
        return way, goals[0][1]

    def lying(*given):
        pieces._own_places = lambda whole, at, side, scale: given[-1]
        return seen(*given[:-1])

    def look(noised, clean):
        found, before = inner(noised), inner(clean)
        goal = drowned(found, before, [v.detach().mean((2, 3), keepdim=True) for v in found], centred)
        (way,) = torch.autograd.grad(goal * loud, noised)
        return way, goal

    if not asked:
        seen, wants = look, ("noised", "clean")
    elif drown:
        seen, wants = (lambda noised, clean, clicks, boxes, who: asking(noised, clicks, boxes, who, clean)), ("noised", "clean", "clicks", "boxes", "who")
    else:
        seen, wants = asking, ("noised", "clicks", "boxes", "who")
    return lying if given else seen, dict(side=side, kind="stretched" if sam.stretched else "piece", ends=("way", "goal"), place=given, wants=wants)


# the words of a recipe the phone knows: spot_read (spot.c) and Painter.java (ais=, small=)
PHONE_WORDS = {"ais", "small", "looks", "together", "rate", "slow", "keep", "plain", "blur", "wide", "guide", "fit", "moves", "rare",
               "asked", "scraps", "drown"}


def main():
    folder, names, further = Path(sys.argv[1]), sys.argv[2].split(","), [a for a in sys.argv[3:] if "=" not in a]
    words = dict(a.split("=") for a in sys.argv[3:] if "=" in a)
    if Path(sys.argv[2]).is_file():
        recipe_words = dict(w.split("=") for w in Path(sys.argv[2]).read_text().strip().split(";"))
        unknown = set(recipe_words) - PHONE_WORDS
        if unknown:  # the phone refuses a recipe with a word it does not know: better found out here
            raise SystemExit(f"the phone does not know {sorted(unknown)} of this recipe")
        words = {**recipe_words, **words}
        names = words["ais"].split("+")
    goals = {k: kind(words[k]) for k, kind in (("asked", int), ("scraps", int), ("drown", float)) if k in words}
    guided = float(words.get("guide", 0)) > 0
    finders = [n for n in names if n not in R.MODELS]
    if guided and names[0] not in finders:
        raise SystemExit("guide=1: the first AI has to be one that finds people by itself")
    taking_turns = [n for i, n in enumerate(names) if n in finders and not (guided and i == 0)]
    if taking_turns and (goals.get("scraps") or goals.get("drown", 1.0) == 0 or "fdrown" in words):
        # (asked= is for the cut-out AIs; a finder on the phone only drowns its inner picture, as fasked=0 does in painter_spot.py)
        raise SystemExit(f"{taking_turns} take turns, and a finder's look on the phone only drowns its inner picture: scraps, drown=0 and fdrown "
                         "would be quietly left out there (make it the guide, or drop these words)")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(0)
    for i, name in enumerate(names):
        began = time.time()
        look, how = look_of(name, loud=4096.0 if "halves" in further else 1.0, guide=i == 0 and guided, **goals)
        side, given = how["side"], how["place"]
        clean = F.interpolate(torch.rand(1, 3, side // 13, side // 13), size=(side, side), mode="bicubic").clamp(0, 1)
        noised = (clean + 0.06 * torch.randn_like(clean)).clamp(0, 1).requires_grad_(True)
        at = (3, 11)
        across = (torch.arange(A.CELLS) + 0.5) / A.CELLS
        person = ((across[None] - 0.5).square() / 0.05 + (across[:, None] - 0.5).square() / 0.12 < 1).float()
        samples = {"noised": noised, "clean": clean, "clicks": 0.4 + 0.2 * torch.rand(A.CLICKS, 2), "boxes": torch.tensor([[0.28, 0.16, 0.72, 0.84], [0.25, 0.12, 0.74, 0.88]]),
                 "who": torch.stack([person, (across[None] < 0.9).float().expand(A.CELLS, -1)])[None]}
        examples = [samples[k] for k in how["wants"]] + ([given[0](*at)] if given else [])
        sheet, feeds, ends = written(look, examples, [*how["wants"]] + (["place"] if given else []), how["ends"], {"place": given[1]} if given else None)
        data, count = packed(sheet, feeds, ends, "whole" not in further, {"look": f"{how['kind']} {side}"}, ("MatMul", "Gemm", "Conv") if "halves" in further else ())
        file = folder / f"look_{name}.onnx"
        file.write_bytes(data)
        print(f"{name}: {how['kind']} {side}, {count} steps, {len(data) / 1e6:.1f} MB, written in {time.time() - began:.0f} s", flush=True)
        if "check" in further:
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads, options.log_severity_level = 3, 3
            began = time.time()
            net = onnxruntime.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
            ready, took = time.time() - began, []
            put = {**{k: samples[k].detach().numpy() for k in how["wants"]}, **({"at": np.array(at)} if given else {})}
            for _ in range(3):
                began = time.time()
                got = net.run(list(how["ends"]), put)
                took.append(time.time() - began)
            began = time.time()
            right = [v.detach().numpy() for v in look(*examples)]
            slow = time.time() - began
            alike = float((got[0] * right[0]).sum() / (np.linalg.norm(got[0]) * np.linalg.norm(right[0])))
            if len(got) == 1:
                print(f"  only where the people are: {np.abs(got[0] - right[0]).max():.1e} apart at most, alike {alike:.4f}, a map of {got[0].shape[-2]} x {got[0].shape[-1]}; {min(took):.2f} s, PyTorch {slow:.2f} s; ready in {ready:.1f} s", flush=True)
                continue
            print(f"  goal {float(got[1]):.5f}, PyTorch {float(right[1]):.5f}; the way back differs by {np.abs(got[0] - right[0]).max() / np.abs(right[0]).max():.1e} of its largest number, alike {alike:.4f};"
                  + (f" people {np.abs(got[2] - right[2]).max():.1e} apart, a map of {got[2].shape[-2]} x {got[2].shape[-1]};" if len(got) > 2 else "")
                  + f" {min(took):.2f} s a look, PyTorch {slow:.2f} s; ready in {ready:.1f} s", flush=True)


if __name__ == "__main__":
    main()
