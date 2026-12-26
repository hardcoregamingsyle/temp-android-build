"""Runs a phone AI (a .tflite file) inside PyTorch, so that noise can be practised on it.

Google's own runner only gives answers; it cannot say which way a photo would have to change
to get another answer. A .tflite file is a plain list of steps (convolutions, sums,
enlargements) and the numbers for them, so here PyTorch does the same steps.
tests/lite_check.py compares every single step with Google's runner.

Only the steps that segmentation files use are known; an unknown one stops with its name.
Pictures in these files lie as (1, height, width, channels), and that is kept throughout.
"""
from __future__ import annotations

import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# the steps by their number in the file format
NAMES = """ADD AVERAGE_POOL_2D CONCATENATION CONV_2D DEPTHWISE_CONV_2D DEPTH_TO_SPACE DEQUANTIZE EMBEDDING_LOOKUP FLOOR
FULLY_CONNECTED HASHTABLE_LOOKUP L2_NORMALIZATION L2_POOL_2D LOCAL_RESPONSE_NORMALIZATION LOGISTIC LSH_PROJECTION LSTM
MAX_POOL_2D MUL RELU RELU_N1_TO_1 RELU6 RESHAPE RESIZE_BILINEAR RNN SOFTMAX SPACE_TO_DEPTH SVDF TANH CONCAT_EMBEDDINGS
SKIP_GRAM CALL CUSTOM EMBEDDING_LOOKUP_SPARSE PAD UNIDIRECTIONAL_SEQUENCE_RNN GATHER BATCH_TO_SPACE_ND SPACE_TO_BATCH_ND
TRANSPOSE MEAN SUB DIV SQUEEZE UNIDIRECTIONAL_SEQUENCE_LSTM STRIDED_SLICE BIDIRECTIONAL_SEQUENCE_RNN EXP TOPK_V2 SPLIT
LOG_SOFTMAX DELEGATE BIDIRECTIONAL_SEQUENCE_LSTM CAST PRELU MAXIMUM ARG_MAX MINIMUM LESS NEG PADV2 GREATER GREATER_EQUAL
LESS_EQUAL SELECT SLICE SIN TRANSPOSE_CONV SPARSE_TO_DENSE TILE EXPAND_DIMS EQUAL NOT_EQUAL LOG SUM SQRT RSQRT SHAPE POW
ARG_MIN FAKE_QUANT REDUCE_PROD REDUCE_MAX PACK LOGICAL_OR ONE_HOT LOGICAL_AND LOGICAL_NOT UNPACK REDUCE_MIN FLOOR_DIV
REDUCE_ANY SQUARE ZEROS_LIKE FILL FLOOR_MOD RANGE RESIZE_NEAREST_NEIGHBOR LEAKY_RELU SQUARED_DIFFERENCE MIRROR_PAD ABS
SPLIT_V UNIQUE CEIL REVERSE_V2 ADD_N GATHER_ND COS WHERE RANK ELU REVERSE_SEQUENCE MATRIX_DIAG QUANTIZE MATRIX_SET_DIAG
ROUND HARD_SWISH IF WHILE NON_MAX_SUPPRESSION_V4 NON_MAX_SUPPRESSION_V5 SCATTER_ND SELECT_V2 DENSIFY SEGMENT_SUM
BATCH_MATMUL PLACEHOLDER CUMSUM CALL_ONCE BROADCAST_TO RFFT2D CONV_3D IMAG REAL COMPLEX_ABS HASHTABLE HASHTABLE_FIND
HASHTABLE_IMPORT HASHTABLE_SIZE REDUCE_ALL CONV_3D_TRANSPOSE VAR_HANDLE READ_VARIABLE ASSIGN_VARIABLE BROADCAST_ARGS
RANDOM_STANDARD_NORMAL BUCKETIZE RANDOM_UNIFORM MULTINOMIAL GELU DYNAMIC_UPDATE_SLICE RELU_0_TO_1""".split()
KINDS = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8, 4: np.int64, 6: np.bool_, 7: np.int16, 9: np.int8, 10: np.float64}

_ACT = dict(act=(0, "b", 0))
_POOL = dict(border=(0, "b", 0), stride_w=(1, "i", 1), stride_h=(2, "i", 1), size_w=(3, "i", 1), size_h=(4, "i", 1), act=(5, "b", 0))
_KEEP = dict(keep=(0, "b", 0))
_AXIS = dict(count=(0, "i", 0), axis=(1, "i", 0))
# how a step is set: {setting: (place in the file, kind of number, what it is when the file leaves it out)}
SETTINGS = {
    "CONV_2D": dict(border=(0, "b", 0), stride_w=(1, "i", 1), stride_h=(2, "i", 1), act=(3, "b", 0), apart_w=(4, "i", 1), apart_h=(5, "i", 1)),
    "DEPTHWISE_CONV_2D": dict(border=(0, "b", 0), stride_w=(1, "i", 1), stride_h=(2, "i", 1), act=(4, "b", 0), apart_w=(5, "i", 1), apart_h=(6, "i", 1)),
    "TRANSPOSE_CONV": dict(border=(0, "b", 0), stride_w=(1, "i", 1), stride_h=(2, "i", 1), act=(3, "b", 0)),
    "AVERAGE_POOL_2D": _POOL, "MAX_POOL_2D": _POOL, "ADD": _ACT, "SUB": _ACT, "MUL": _ACT, "DIV": _ACT,
    "RESIZE_BILINEAR": dict(corners=(2, "b", 0), half=(3, "b", 0)), "RESIZE_NEAREST_NEIGHBOR": dict(corners=(0, "b", 0), half=(1, "b", 0)),
    "CONCATENATION": dict(axis=(0, "i", 0), act=(1, "b", 0)), "SOFTMAX": dict(beta=(0, "f", 1.0)), "FULLY_CONNECTED": _ACT,
    "BATCH_MATMUL": dict(turn_a=(0, "b", 0), turn_b=(1, "b", 0)), "MEAN": _KEEP, "SUM": _KEEP, "REDUCE_MAX": _KEEP, "REDUCE_MIN": _KEEP,
    "STRIDED_SLICE": dict(begin_mask=(0, "i", 0), end_mask=(1, "i", 0), dots_mask=(2, "i", 0), new_mask=(3, "i", 0), drop_mask=(4, "i", 0)),
    "SPLIT": dict(count=(0, "i", 1)), "PACK": _AXIS, "UNPACK": _AXIS, "GATHER": dict(axis=(0, "i", 0), batch=(1, "i", 0)),
    "LEAKY_RELU": dict(alpha=(0, "f", 0.0)), "DEPTH_TO_SPACE": dict(block=(0, "i", 1)), "SPACE_TO_DEPTH": dict(block=(0, "i", 1)),
    "GELU": dict(about=(0, "b", 0)), "MIRROR_PAD": dict(mode=(0, "b", 0)), "CAST": dict(to=(1, "b", 0)),
}


class Box:
    """One table of the file: numbered fields, each of which may be left out."""

    def __init__(self, data, at):
        self.data, self.at = data, at
        self.index = at - struct.unpack_from("<i", data, at)[0]
        self.size = struct.unpack_from("<H", data, self.index)[0]

    def _where(self, field):
        spot = 4 + 2 * field
        away = struct.unpack_from("<H", self.data, self.index + spot)[0] if spot < self.size else 0
        return self.at + away if away else 0

    def _target(self, field):
        where = self._where(field)
        return where + struct.unpack_from("<I", self.data, where)[0] if where else 0

    def number(self, field, kind="i", default=0):
        where = self._where(field)
        return struct.unpack_from("<" + kind, self.data, where)[0] if where else default

    def span(self, field):
        """(start, how many) of a list"""
        at = self._target(field)
        return (at + 4, struct.unpack_from("<I", self.data, at)[0]) if at else (0, 0)

    def numbers(self, field, kind="i"):
        start, count = self.span(field)
        return list(struct.unpack_from(f"<{count}{kind}", self.data, start)) if count else []

    def text(self, field):
        start, count = self.span(field)
        return bytes(self.data[start : start + count]).decode("utf-8", "replace")

    def table(self, field):
        at = self._target(field)
        return Box(self.data, at) if at else None

    def tables(self, field):
        start, count = self.span(field)
        spots = [start + 4 * i for i in range(count)]
        return [Box(self.data, s + struct.unpack_from("<I", self.data, s)[0]) for s in spots]


class Step:
    def __init__(self, name, inputs, outputs, how, custom):
        self.name, self.inputs, self.outputs, self.how, self.custom = name, inputs, outputs, how, custom


class File:
    """What is in a .tflite file: .steps, .shapes, .kinds, .names, .fixed (its numbers), .inputs, .outputs, .scaling"""

    def __init__(self, data):
        if bytes(data[4:8]) != b"TFL3":
            raise ValueError("this is not a .tflite file")
        top = Box(data, struct.unpack_from("<I", data, 0)[0])
        graphs = top.tables(2)
        if len(graphs) != 1:
            raise ValueError(f"the file holds {len(graphs)} graphs; only one is understood")
        graph, buffers = graphs[0], top.tables(4)
        codes = []
        for code in top.tables(1):
            number = max(code.number(0, "b"), code.number(3, "i"))
            codes.append(code.text(1) if number == 32 else NAMES[number] if number < len(NAMES) else f"step {number}")
        self.shapes, self.kinds, self.names, self.fixed = [], [], [], {}
        for i, tensor in enumerate(graph.tables(0)):
            self.shapes.append(tensor.numbers(0))
            self.kinds.append(tensor.number(1, "b"))
            self.names.append(tensor.text(3))
            start, count = buffers[tensor.number(2, "I")].span(0)
            if count:
                if tensor.table(6) is not None:
                    raise ValueError(f"{self.names[-1]}: packed sparsely, which is not understood")
                values = np.frombuffer(data, KINDS[self.kinds[-1]], count // np.dtype(KINDS[self.kinds[-1]]).itemsize, start).reshape(self.shapes[-1])
                self.fixed[i] = self._plain(values, tensor.table(4))
        self.steps = []
        for op in graph.tables(3):
            name, options = codes[op.number(0, "I")], op.table(4)
            how = {k: (default if options is None else options.number(place, kind, default)) for k, (place, kind, default) in SETTINGS.get(name, {}).items()}
            start, count = op.span(5)
            self.steps.append(Step(name, op.numbers(1), op.numbers(2), how, bytes(data[start : start + count])))
        self.inputs, self.outputs = graph.numbers(1), graph.numbers(2)
        self.scaling = self._scaling(top, buffers, data)

    @staticmethod
    def _plain(values, rounding):
        """The numbers as they are meant: small whole numbers are turned back into fractions."""
        if values.dtype in (np.int8, np.uint8, np.int16, np.int32) and rounding is not None and rounding.span(2)[1]:  # sizes and axes carry no scale
            scale, zero = np.float32(rounding.numbers(2, "f")), np.float32(rounding.numbers(3, "q") or [0])
            if len(scale) > 1:
                shape = [1] * values.ndim
                shape[rounding.number(6, "i")] = -1
                scale, zero = scale.reshape(shape), (zero.reshape(shape) if len(zero) > 1 else zero)
            return (values.astype(np.float32) - zero) * scale
        return values.astype(np.float32) if values.dtype in (np.float16, np.float64) else values

    @staticmethod
    def _scaling(top, buffers, data):
        """(what is taken off, what it is divided by) for colours of 0..255, if the file says so"""
        try:
            for note in top.tables(6):
                if note.text(0) == "TFLITE_METADATA":
                    start, count = buffers[note.number(1, "I")].span(0)
                    inner = bytes(data[start : start + count])
                    about = Box(inner, struct.unpack_from("<I", inner, 0)[0])
                    for unit in about.tables(3)[0].tables(2)[0].tables(4):
                        if unit.number(0, "B") == 1:
                            return unit.table(1).numbers(0, "f"), unit.table(1).numbers(1, "f")
        except (struct.error, IndexError, AttributeError):
            pass
        return None


def _act(t, kind):
    if kind == 0:
        return t
    return {1: F.relu, 2: lambda v: v.clamp(-1, 1), 3: F.relu6, 4: torch.tanh}[kind](t)


def _borders(size, window, stride, apart=1):
    """How many zeros go before and after, so that the answer has size / stride cells"""
    total = max((-(-size // stride) - 1) * stride + (window - 1) * apart + 1 - size, 0)
    return total // 2, total - total // 2


def _first(x):  # channels to the front, the way PyTorch wants them
    return x.permute(0, 3, 1, 2)


def _last(x):
    return x.permute(0, 2, 3, 1)


def _conv(x, weight, bias, how, each):
    x = _first(x)
    w = weight.permute(3, 0, 1, 2) if each else weight.permute(0, 3, 1, 2)
    stride, apart = (how["stride_h"], how["stride_w"]), (how["apart_h"], how["apart_w"])
    if how["border"] == 0:
        (up, down), (left, right) = (_borders(x.shape[2 + i], w.shape[2 + i], stride[i], apart[i]) for i in (0, 1))
        x = F.pad(x, (left, right, up, down)) if up or down or left or right else x
    return _act(_last(F.conv2d(x, w, bias, stride, 0, apart, x.shape[1] // w.shape[1])), how["act"])


def _grow(x, weight, bias, stride, size, act):
    """A convolution run backwards, cut to the size the file gives."""
    out = F.conv_transpose2d(_first(x), weight.permute(3, 0, 1, 2), None, stride)
    up, left = max(out.shape[2] - size[0], 0) // 2, max(out.shape[3] - size[1], 0) // 2
    out = out[..., up : up + size[0], left : left + size[1]]
    out = _last(F.pad(out, (0, size[1] - out.shape[3], 0, size[0] - out.shape[2])))
    return _act(out if bias is None else out + bias, act)


def _pool(x, how, largest):
    x, window, stride = _first(x), (how["size_h"], how["size_w"]), (how["stride_h"], how["stride_w"])
    (up, down), (left, right) = (_borders(x.shape[2 + i], window[i], stride[i]) if how["border"] == 0 else (0, 0) for i in (0, 1))
    borders = (left, right, up, down)
    if largest:
        out = F.max_pool2d(F.pad(x, borders, value=-torch.inf) if any(borders) else x, window, stride)
    elif any(borders):  # the borders do not count in the average
        out = F.avg_pool2d(F.pad(x, borders), window, stride) / F.avg_pool2d(F.pad(torch.ones_like(x[:, :1]), borders), window, stride)
    else:
        out = F.avg_pool2d(x, window, stride)
    return _act(_last(out), how["act"])


def _enlarge(x, size, how):
    x = _first(x)
    if how["corners"] or how["half"]:
        return _last(F.interpolate(x, size=size, mode="bilinear", align_corners=bool(how["corners"])))
    for dim, want in ((2, size[0]), (3, size[1])):  # the format's old way: cell i is read at i x scale
        have = x.shape[dim]
        spot = torch.arange(want, dtype=torch.float32) * (have / want)
        low = spot.floor().long().clamp(max=have - 1)
        part = (spot - low).view([-1 if d == dim else 1 for d in range(4)])
        x = x.index_select(dim, low) * (1 - part) + x.index_select(dim, (low + 1).clamp(max=have - 1)) * part
    return _last(x)


def pick(photo, size):
    """A photo (1, 3, h, w) shrunk the way Google's phone tools do it: cell i is read at i x scale, between
    the two nearest pixels; the pixels in between are never looked at."""
    return _first(_enlarge(_last(photo), size, dict(corners=0, half=0)))


def _nearest(x, size, how):
    for dim, want in ((1, size[0]), (2, size[1])):
        have = x.shape[dim]
        scale = (have - 1) / (want - 1) if how["corners"] and want > 1 else have / want
        spot = (torch.arange(want, dtype=torch.float32) + (0.5 if how["half"] else 0.0)) * scale
        x = x.index_select(dim, ((spot + 0.5).floor() if how["corners"] else spot.floor()).long().clamp(0, have - 1))  # halves go up
    return x


def _slice(x, begin, end, stride, how):
    if how["dots_mask"] or how["new_mask"] or min(stride) < 1:
        raise NotImplementedError("STRIDED_SLICE with dots, new axes or backwards steps")
    cut = []
    for d, (b, e, s) in enumerate(zip(begin, end, stride)):
        if how["drop_mask"] >> d & 1:
            cut.append(b)
        else:
            cut.append(slice(None if how["begin_mask"] >> d & 1 else b, None if how["end_mask"] >> d & 1 else e, s))
    return x[tuple(cut)]


def _to_batch(x, block, borders):
    (up, down), (left, right) = borders
    x = F.pad(x, (0, 0, left, right, up, down))
    n, h, w, c = x.shape
    (a, b) = block
    return x.reshape(n, h // a, a, w // b, b, c).permute(2, 4, 0, 1, 3, 5).reshape(n * a * b, h // a, w // b, c)


def _from_batch(x, block, borders):
    (up, down), (left, right) = borders
    (a, b), (n, h, w, c) = block, x.shape
    n //= a * b
    x = x.reshape(a, b, n, h, w, c).permute(2, 3, 0, 4, 1, 5).reshape(n, h * a, w * b, c)
    return x[:, up : h * a - down, left : w * b - right]


def _deep_to_wide(x, b):
    n, h, w, c = x.shape
    return x.reshape(n, h, w, b, b, c // (b * b)).permute(0, 1, 3, 2, 4, 5).reshape(n, h * b, w * b, c // (b * b))


def _wide_to_deep(x, b):
    n, h, w, c = x.shape
    return x.reshape(n, h // b, b, w // b, b, c).permute(0, 1, 3, 2, 4, 5).reshape(n, h // b, w // b, c * b * b)


def _pad(x, borders, value=0.0):
    flat = [v for pair in reversed(borders) for v in pair]
    return F.pad(x, flat, value=value)


def _list(t):
    return [int(v) for v in t.reshape(-1).tolist()]


PLAIN = {
    "LOGISTIC": torch.sigmoid, "TANH": torch.tanh, "RELU": F.relu, "RELU6": F.relu6, "RELU_N1_TO_1": lambda v: v.clamp(-1, 1),
    "RELU_0_TO_1": lambda v: v.clamp(0, 1), "HARD_SWISH": F.hardswish, "ELU": F.elu, "ABS": torch.abs, "NEG": torch.neg, "EXP": torch.exp,
    "SQRT": torch.sqrt, "RSQRT": lambda v: v.rsqrt(), "SQUARE": torch.square, "LOG": torch.log, "FLOOR": torch.floor, "SIN": torch.sin, "COS": torch.cos,
    "MAXIMUM": torch.maximum, "MINIMUM": torch.minimum, "POW": torch.pow, "SQUARED_DIFFERENCE": lambda a, b: (a - b) ** 2,
    "PRELU": lambda x, a: F.relu(x) - a * F.relu(-x), "QUANTIZE": lambda v: v, "DEQUANTIZE": lambda v: v.float(),
    "SELECT": torch.where, "SELECT_V2": torch.where, "LESS": torch.lt, "GREATER": torch.gt, "GREATER_EQUAL": torch.ge, "EQUAL": torch.eq,
}


class Lite(nn.Module):
    """The phone AI. `net(x)` with x = (1, height, width, channels) gives the list of its answers."""

    def __init__(self, data):
        super().__init__()
        self.file = File(data)
        self.numbers = nn.ParameterDict()  # its weights, by their place in the file
        self.still = {}  # whole numbers: sizes, axes
        self.watch, self.watched = (), {}  # places whose tensors are to be kept in `watched` (None: all of them); see inside.py
        for i, values in self.file.fixed.items():
            value = torch.from_numpy(np.array(values))
            if value.is_floating_point():
                self.numbers[str(i)] = nn.Parameter(value, requires_grad=False)
            else:
                self.still[i] = value

    @classmethod
    def read(cls, path):
        with open(path, "rb") as f:
            return cls(f.read())

    def unknown(self):
        """The steps nobody here knows how to do."""
        return sorted({s.name for s in self.file.steps if s.name not in PLAIN and not hasattr(self, "do_" + s.name)})

    def run(self, inputs, keep=False):
        """Everything every step gave: {place in the file: tensor}. Without `keep`, only what is still needed is held."""
        file = self.file
        have = {int(i): v for i, v in self.numbers.items()} | self.still | dict(zip(file.inputs, inputs))
        last = {}
        for n, step in enumerate(file.steps):
            last.update({i: n for i in step.inputs})
        for n, step in enumerate(file.steps):
            args = [have[i] if i >= 0 else None for i in step.inputs]
            done = PLAIN[step.name](*args) if step.name in PLAIN else getattr(self, "do_" + step.name)(step, args)
            for i, value in zip(step.outputs, done if isinstance(done, (list, tuple)) else [done]):
                have[i] = value
                if self.watch is None or i in self.watch:
                    self.watched[i] = value
            if not keep:
                for i in set(step.inputs):
                    if last[i] == n and i not in file.outputs:
                        have.pop(i, None)
        return have

    def forward(self, *inputs):
        have = self.run(inputs)
        return [have[i] for i in self.file.outputs]

    def before_squashing(self, answer=0):
        """(place of the tensor just before the last sigmoid or softmax of an answer, the name of that step or None)"""
        place = self.file.outputs[answer]
        maker = next((s for s in self.file.steps if place in s.outputs), None)
        if maker is not None and maker.name in ("LOGISTIC", "SOFTMAX"):
            return maker.inputs[0], maker.name
        return place, None

    def raw(self, *inputs, answer=0):
        """An answer before it is squashed to 0..1, where it is flat and there is no slope to follow."""
        file, (place, _) = self.file, self.before_squashing(answer)
        kept, file.outputs = file.outputs, [*file.outputs, place]
        try:
            return self.run(inputs)[place]
        finally:
            file.outputs = kept

    # the steps that need their settings

    def size_of(self, step):
        return self.file.shapes[step.outputs[0]]

    def do_CONV_2D(self, step, a):
        return _conv(a[0], a[1], a[2] if len(a) > 2 else None, step.how, False)

    def do_DEPTHWISE_CONV_2D(self, step, a):
        return _conv(a[0], a[1], a[2] if len(a) > 2 else None, step.how, True)

    def do_TRANSPOSE_CONV(self, step, a):
        how = step.how
        return _grow(a[2], a[1], a[3] if len(a) > 3 else None, (how["stride_h"], how["stride_w"]), _list(a[0])[1:3], how["act"])

    def do_Convolution2DTransposeBias(self, step, a):  # one of Google's own steps; its settings are raw numbers: border, stride across, stride down
        _, across, down = struct.unpack_from("<3i", step.custom)
        return _grow(a[0], a[1], a[2] if len(a) > 2 else None, (down, across), self.size_of(step)[1:3], 0)

    def do_AVERAGE_POOL_2D(self, step, a):
        return _pool(a[0], step.how, False)

    def do_MAX_POOL_2D(self, step, a):
        return _pool(a[0], step.how, True)

    def do_RESIZE_BILINEAR(self, step, a):
        return _enlarge(a[0], _list(a[1]), step.how)

    def do_RESIZE_NEAREST_NEIGHBOR(self, step, a):
        return _nearest(a[0], _list(a[1]), step.how)

    def do_ADD(self, step, a):
        return _act(a[0] + a[1], step.how["act"])

    def do_SUB(self, step, a):
        return _act(a[0] - a[1], step.how["act"])

    def do_MUL(self, step, a):
        return _act(a[0] * a[1], step.how["act"])

    def do_DIV(self, step, a):
        return _act(a[0] / a[1], step.how["act"])

    def do_CONCATENATION(self, step, a):
        return _act(torch.cat(a, step.how["axis"]), step.how["act"])

    def do_SOFTMAX(self, step, a):
        return torch.softmax(a[0] * step.how["beta"], -1)

    def do_FULLY_CONNECTED(self, step, a):
        out = F.linear(a[0].reshape(-1, a[1].shape[1]), a[1], a[2].reshape(-1) if len(a) > 2 and a[2] is not None else None)
        return _act(out.reshape(self.size_of(step)), step.how["act"])

    def do_BATCH_MATMUL(self, step, a):
        return (a[0].mT if step.how["turn_a"] else a[0]) @ (a[1].mT if step.how["turn_b"] else a[1])

    def do_MEAN(self, step, a):
        return a[0].mean(_list(a[1]), keepdim=bool(step.how["keep"]))

    def do_SUM(self, step, a):
        return a[0].sum(_list(a[1]), keepdim=bool(step.how["keep"]))

    def do_REDUCE_MAX(self, step, a):
        return a[0].amax(_list(a[1]), keepdim=bool(step.how["keep"]))

    def do_REDUCE_MIN(self, step, a):
        return a[0].amin(_list(a[1]), keepdim=bool(step.how["keep"]))

    def _same_numbers(self, step, a):
        return a[0].reshape(self.size_of(step))

    do_RESHAPE = do_SQUEEZE = do_EXPAND_DIMS = _same_numbers

    def do_TRANSPOSE(self, step, a):
        return a[0].permute(_list(a[1]))

    def do_STRIDED_SLICE(self, step, a):
        return _slice(a[0], *(_list(v) for v in a[1:4]), step.how)

    def do_SLICE(self, step, a):
        return a[0][tuple(slice(b, None if n < 0 else b + n) for b, n in zip(_list(a[1]), _list(a[2])))]

    def do_SPLIT(self, step, a):
        axis = _list(a[0])[0]
        return list(a[1].split(a[1].shape[axis] // step.how["count"], axis))

    def do_SPLIT_V(self, step, a):
        sizes, axis = _list(a[1]), _list(a[2])[0]
        if -1 in sizes:  # "whatever is left"
            sizes[sizes.index(-1)] = a[0].shape[axis] - sum(sizes) - 1
        return list(a[0].split(sizes, axis))

    def do_PACK(self, step, a):
        return torch.stack(a, step.how["axis"])

    def do_UNPACK(self, step, a):
        return list(a[0].unbind(step.how["axis"]))

    def do_GATHER(self, step, a):
        if step.how["batch"]:
            raise NotImplementedError("GATHER over batches")
        axis = step.how["axis"] % a[0].ndim
        return a[0].index_select(axis, a[1].reshape(-1).long()).reshape([*a[0].shape[:axis], *a[1].shape, *a[0].shape[axis + 1 :]])

    def do_PAD(self, step, a):
        return _pad(a[0], a[1].tolist())

    def do_PADV2(self, step, a):
        return _pad(a[0], a[1].tolist(), float(a[2]))

    def do_SPACE_TO_BATCH_ND(self, step, a):
        return _to_batch(a[0], _list(a[1]), a[2].tolist())

    def do_BATCH_TO_SPACE_ND(self, step, a):
        return _from_batch(a[0], _list(a[1]), a[2].tolist())

    def do_DEPTH_TO_SPACE(self, step, a):
        return _deep_to_wide(a[0], step.how["block"])

    def do_SPACE_TO_DEPTH(self, step, a):
        return _wide_to_deep(a[0], step.how["block"])

    def do_LEAKY_RELU(self, step, a):
        return F.leaky_relu(a[0], step.how["alpha"])

    def do_GELU(self, step, a):
        return F.gelu(a[0], approximate="tanh" if step.how["about"] else "none")

    def do_TILE(self, step, a):
        return a[0].repeat(_list(a[1]))

    def do_BROADCAST_TO(self, step, a):
        return a[0].expand(_list(a[1]))

    def do_CAST(self, step, a):
        return a[0].to(torch.from_numpy(np.zeros(0, KINDS[step.how["to"]])).dtype)

    def do_SHAPE(self, step, a):
        return torch.tensor(a[0].shape, dtype=torch.int32)

    def do_ARG_MAX(self, step, a):
        return a[0].argmax(_list(a[1])[0])
