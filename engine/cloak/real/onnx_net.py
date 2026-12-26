"""Runs an AI stored as an .onnx file inside PyTorch, so that noise can be practised on it.

The usual runner only gives answers; it cannot say which way a photo would have to change to
get another answer. An .onnx file is a plain list of steps and the numbers for them, so here
PyTorch does the same steps (lite.py does this for Google's .tflite files).
tests/onnx_check.py compares every kind of step, and the real files, with the usual runner.

Only the steps that picture AIs use are known; an unknown one stops with its name.
"""
from __future__ import annotations

import math
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KINDS = {1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}


# ---- the file: messages of numbered fields, each a whole number or a stretch of bytes

def _whole(data, at):
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, at
        shift += 7


def _signed(value):
    return value - (1 << 64) if value >> 63 else value


def _fields(data):
    at = 0
    while at < len(data):
        key, at = _whole(data, at)
        kind = key & 7
        if kind == 0:
            value, at = _whole(data, at)
        elif kind == 2:
            size, at = _whole(data, at)
            value, at = data[at : at + size], at + size
        elif kind in (1, 5):
            size = 8 if kind == 1 else 4
            value, at = data[at : at + size], at + size
        else:
            raise ValueError("this is not an .onnx file")
        yield key >> 3, value


def _wholes(values):
    """A list of whole numbers, stored one by one or packed together."""
    out = []
    for value in values:
        if isinstance(value, int):
            out.append(_signed(value))
        else:
            at = 0
            while at < len(value):
                number, at = _whole(value, at)
                out.append(_signed(number))
    return out


def _message(data):
    out = {}
    for number, value in _fields(data):
        out.setdefault(number, []).append(value)
    return out


def _text(values):
    return bytes(values[0]).decode("utf-8", "replace") if values else ""


def _tensor(data):
    """(name, its numbers) of one stored tensor"""
    m = _message(data)
    if 13 in m or m.get(14, [0])[0]:
        raise ValueError("the numbers lie in another file, which is not understood")
    shape, kind = _wholes(m.get(1, [])), m[2][0]
    if kind not in KINDS:
        raise ValueError(f"numbers of kind {kind} are not understood")
    if 9 in m:
        values = np.frombuffer(m[9][0], KINDS[kind])
    elif kind == 1:
        values = np.frombuffer(b"".join(bytes(v) for v in m.get(4, [])), np.float32)
    elif kind == 11:
        values = np.frombuffer(b"".join(bytes(v) for v in m.get(10, [])), np.float64)
    elif kind == 10:
        values = np.array(_wholes(m.get(5, [])), np.uint16).view(np.float16)
    else:
        values = np.array(_wholes(m.get(7 if kind == 7 else 5, [])), KINDS[kind])
    return _text(m.get(8)), values.reshape(shape)


def _setting(data):
    """(name, value) of one setting of a step"""
    m = _message(data)
    kind = m.get(20, [0])[0] or next((k for field, k in ((2, 1), (3, 2), (4, 3), (5, 4), (7, 6), (8, 7), (9, 8)) if field in m), 0)
    if kind == 1:
        value = struct.unpack("<f", m[2][0])[0]
    elif kind == 2:
        value = _signed(m.get(3, [0])[0])
    elif kind == 3:
        value = _text(m.get(4))
    elif kind == 4:
        value = _tensor(m[5][0])[1]
    elif kind == 6:
        value = np.frombuffer(b"".join(bytes(v) for v in m.get(7, [])), np.float32).tolist()
    elif kind == 7:
        value = _wholes(m.get(8, []))
    elif kind == 8:
        value = [bytes(v).decode("utf-8", "replace") for v in m.get(9, [])]
    else:
        value = None  # a graph inside the graph: the step that has one is unknown anyway
    return _text(m.get(1)), value


class Step:
    def __init__(self, data):
        m = _message(data)
        self.inputs, self.outputs = ([bytes(v).decode() for v in m.get(field, [])] for field in (1, 2))
        self.name, self.kind = _text(m.get(3)), _text(m.get(4))
        self.how = dict(_setting(v) for v in m.get(5, []))


# ---- the steps

def _list(t):
    return [int(v) for v in t.reshape(-1).tolist()]


def _borders(how, sizes, windows, strides, apart):
    """[(before, after)] zeros for every side"""
    auto = how.get("auto_pad", "NOTSET") or "NOTSET"
    count = len(windows)
    if auto in ("NOTSET", "VALID"):
        pads = how.get("pads") or [0] * 2 * count
        return [(pads[i], pads[i + count]) if auto == "NOTSET" else (0, 0) for i in range(count)]
    out = []
    for size, window, stride, a in zip(sizes, windows, strides, apart):
        total = max((math.ceil(size / stride) - 1) * stride + (window - 1) * a + 1 - size, 0)
        out.append((total // 2, total - total // 2) if auto == "SAME_UPPER" else (total - total // 2, total // 2))
    return out


def _flat(borders):  # the order torch wants: last side first
    return [v for pair in reversed(borders) for v in pair]


def _spots(have, want, scale, how):
    """Where the cells of the answer lie in the given picture, along one side (rounded as coarsely as the usual runner does)"""
    way, i, scale = how.get("coordinate_transformation_mode", "half_pixel"), torch.arange(want, dtype=torch.float32), torch.tensor(scale, dtype=torch.float32)
    if way == "asymmetric":
        return i / scale
    if way == "align_corners":
        return i * ((have - 1) / (want - 1)) if want > 1 else i * 0
    if way == "half_pixel" or (way == "pytorch_half_pixel" and want > 1):
        return (i + 0.5) / scale - 0.5
    if way == "pytorch_half_pixel":
        return i * 0
    raise NotImplementedError(f"Resize with {way}")


def _resize(x, scales, how):
    """scales: one per side of x; sizes that stay are left alone"""
    mode = how.get("mode", "nearest")
    for side, (scale, want) in enumerate(scales):
        have = x.shape[side]
        if want == have and scale == 1:
            continue
        spot = _spots(have, want, scale, how)
        if mode == "nearest":
            near = how.get("nearest_mode", "round_prefer_floor")
            cell = {"floor": torch.floor, "ceil": torch.ceil, "round_prefer_floor": lambda v: torch.ceil(v - 0.5), "round_prefer_ceil": lambda v: torch.floor(v + 0.5)}[near](spot)
            x = x.index_select(side, cell.long().clamp(0, have - 1))
        elif mode == "linear":
            spot = spot.clamp(0, have - 1)
            low = spot.floor().long()
            part = (spot - low).float().view([-1 if d == side else 1 for d in range(x.ndim)])
            x = x.index_select(side, low) * (1 - part) + x.index_select(side, (low + 1).clamp(max=have - 1)) * part
        else:
            raise NotImplementedError(f"Resize {mode}")
    return x


def _divide(a, b):
    return a / b if a.is_floating_point() or b.is_floating_point() else torch.div(a, b, rounding_mode="trunc")


def _all(fn):
    def many(first, *others):
        for other in others:
            first = fn(first, other)
        return first
    return many


PLAIN = {
    "Add": torch.add, "Sub": torch.sub, "Mul": torch.mul, "Div": _divide, "Pow": lambda a, b: torch.pow(a, b).to(a.dtype), "Sigmoid": torch.sigmoid, "Relu": F.relu,
    "Tanh": torch.tanh, "Exp": torch.exp, "Log": torch.log, "Sqrt": torch.sqrt, "Abs": torch.abs, "Neg": torch.neg, "Floor": torch.floor, "Ceil": torch.ceil, "Erf": torch.erf,
    "Sin": torch.sin, "Cos": torch.cos, "Softplus": F.softplus, "HardSwish": F.hardswish, "Identity": lambda v: v, "MatMul": torch.matmul, "Reciprocal": torch.reciprocal,
    "Equal": torch.eq, "Less": torch.lt, "Greater": torch.gt, "GreaterOrEqual": torch.ge, "LessOrEqual": torch.le, "Not": torch.logical_not, "And": torch.logical_and,
    "Or": torch.logical_or, "Where": torch.where, "Max": _all(torch.maximum), "Min": _all(torch.minimum), "Sum": _all(torch.add), "PRelu": lambda x, a: F.relu(x) - a * F.relu(-x),
    "GlobalAveragePool": lambda x: x.mean(tuple(range(2, x.ndim)), keepdim=True), "GlobalMaxPool": lambda x: x.amax(tuple(range(2, x.ndim)), keepdim=True),
}


class Onnx(nn.Module):
    """The AI. `net(x, ...)` gives the list of its answers; .inputs and .outputs are their names."""

    def __init__(self, data):
        super().__init__()
        top = _message(memoryview(data))
        if 7 not in top:
            raise ValueError("this is not an .onnx file")
        self.version = max((v[2][0] for v in map(_message, top.get(8, [])) if not _text(v.get(1)) and 2 in v), default=1)
        graph = _message(top[7][0])
        self.steps = [Step(v) for v in graph.get(1, [])]
        self.numbers, self._places, self.still = nn.ParameterDict(), {}, {}
        self.watch, self.watched = (), {}  # names of tensors to be kept in `watched` (None: all of them); see inside.py
        for stored in graph.get(5, []):
            name, values = _tensor(stored)
            self._keep(name, values)
        for step in self.steps:
            if step.kind == "Constant":
                (which, value), = step.how.items()
                self._keep(step.outputs[0], np.array(value, {"value_float": np.float32, "value_floats": np.float32, "value_int": np.int64, "value_ints": np.int64}.get(which)))
        self.steps = [step for step in self.steps if step.kind != "Constant"]
        fixed = set(self._places) | set(self.still)
        about = {}
        for field in (11, 12):
            for v in map(_message, graph.get(field, [])):
                about[_text(v.get(1))] = self._shape(v)
        self.inputs = [n for n in (_text(_message(v).get(1)) for v in graph.get(11, [])) if n not in fixed]
        self.outputs = [_text(_message(v).get(1)) for v in graph.get(12, [])]
        self.shapes = {n: about[n] for n in self.inputs}  # a side that may be anything is None

    @staticmethod
    def _shape(info):
        try:
            sides = _message(_message(_message(info[2][0])[1][0])[2][0]).get(1, [])
            return [(_message(side).get(1) or [None])[0] for side in sides]
        except (KeyError, IndexError):
            return None

    def _keep(self, name, values):
        value = torch.from_numpy(np.array(values))
        if value.is_floating_point():
            self._places[name] = str(len(self._places))  # (names in files hold dots, which torch does not take)
            self.numbers[self._places[name]] = nn.Parameter(value.float(), requires_grad=False)
        else:
            self.still[name] = value

    @classmethod
    def read(cls, path):
        with open(path, "rb") as f:
            return cls(f.read())

    def unknown(self):
        """The steps nobody here knows how to do."""
        return sorted({s.kind for s in self.steps if s.kind not in PLAIN and not hasattr(self, "do_" + s.kind)})

    def run(self, inputs, wanted=None, keep=False):
        """{name: tensor} of `wanted` (the file's answers when not given; with keep=True everything)."""
        have = {name: self.numbers[place] for name, place in self._places.items()} | self.still | dict(zip(self.inputs, inputs))
        wanted = set(self.outputs if wanted is None else wanted)
        steps, last, missing = [], {}, set(wanted)
        for step in reversed(self.steps):  # only what the wanted answers need
            if keep or missing & set(step.outputs):
                steps.append(step)
                missing |= set(step.inputs)
        steps.reverse()
        for n, step in enumerate(steps):
            last.update({name: n for name in step.inputs})
        for n, step in enumerate(steps):
            args = [have[name] if name else None for name in step.inputs]
            done = PLAIN[step.kind](*args) if step.kind in PLAIN else getattr(self, "do_" + step.kind)(step, args)
            for name, value in zip(step.outputs, done if isinstance(done, (list, tuple)) else [done]):
                have[name] = value
                if self.watch is None or name in self.watch:
                    self.watched[name] = value
            if not keep:
                for name in set(step.inputs):
                    if last.get(name) == n and name not in wanted and name:
                        have.pop(name, None)
        return have if keep else {name: have[name] for name in wanted}

    def forward(self, *inputs):
        have = self.run(inputs)
        return [have[name] for name in self.outputs]

    def before_squashing(self, name):
        """The name of the tensor just before the sigmoid that makes `name` (or `name` itself)"""
        maker = next((s for s in self.steps if name in s.outputs), None)
        return maker.inputs[0] if maker is not None and maker.kind == "Sigmoid" else name

    # the steps that need their settings

    def do_Conv(self, step, a):
        how, w = step.how, a[1]
        count = w.ndim - 2
        stride, apart = how.get("strides") or [1] * count, how.get("dilations") or [1] * count
        borders = _borders(how, a[0].shape[2:], w.shape[2:], stride, apart)
        x = F.pad(a[0], _flat(borders)) if any(map(any, borders)) else a[0]
        return (F.conv2d if count == 2 else F.conv1d)(x, w, a[2] if len(a) > 2 else None, stride, 0, apart, how.get("group", 1))

    def do_ConvTranspose(self, step, a):
        how, w = step.how, a[1]
        if "output_shape" in how or (how.get("auto_pad") or "NOTSET") != "NOTSET":
            raise NotImplementedError("ConvTranspose with a given size")
        stride, apart, more = how.get("strides") or [1, 1], how.get("dilations") or [1, 1], how.get("output_padding") or [0, 0]
        up, left, down, right = how.get("pads") or [0] * 4
        out = F.conv_transpose2d(a[0], w, a[2] if len(a) > 2 else None, stride, 0, more, how.get("group", 1), apart)
        return out[..., up : out.shape[2] - down, left : out.shape[3] - right]

    def _pool(self, step, x, largest):
        how, window = step.how, step.how["kernel_shape"]
        count = len(window)
        stride, apart = how.get("strides") or [1] * count, how.get("dilations") or [1] * count
        borders = _borders(how, x.shape[2:], window, stride, apart)
        if how.get("ceil_mode"):  # the last window may reach over the edge
            borders = [(b, e + (-(size + b + e - (w - 1) * p - 1)) % s) for (b, e), size, w, s, p in zip(borders, x.shape[2:], window, stride, apart)]
        if largest:
            return F.max_pool2d(F.pad(x, _flat(borders), value=-torch.inf) if any(map(any, borders)) else x, window, stride, 0, apart)
        if not any(map(any, borders)):
            return F.avg_pool2d(x, window, stride)
        if how.get("ceil_mode") and how.get("count_include_pad"):
            raise NotImplementedError("AveragePool with both ceil_mode and count_include_pad")
        out = F.avg_pool2d(F.pad(x, _flat(borders)), window, stride)
        return out if how.get("count_include_pad") else out / F.avg_pool2d(F.pad(torch.ones_like(x[:, :1]), _flat(borders)), window, stride)

    def do_MaxPool(self, step, a):
        return self._pool(step, a[0], True)

    def do_AveragePool(self, step, a):
        return self._pool(step, a[0], False)

    def do_BatchNormalization(self, step, a):
        x, scale, shift, middle, spread = a
        shape = [1, -1] + [1] * (x.ndim - 2)
        return (x - middle.view(shape)) / (spread.view(shape) + step.how.get("epsilon", 1e-5)).sqrt() * scale.view(shape) + shift.view(shape)

    def do_InstanceNormalization(self, step, a):
        return F.instance_norm(a[0], weight=a[1], bias=a[2], eps=step.how.get("epsilon", 1e-5))

    def do_Resize(self, step, a):
        x = a[0]
        if len(a) > 3 and a[3] is not None and a[3].numel():
            if step.how.get("keep_aspect_ratio_policy", "stretch") != "stretch" or "axes" in step.how:
                raise NotImplementedError("Resize that keeps the shape")
            return _resize(x, [(want / have, want) for want, have in zip(_list(a[3]), x.shape)], step.how)
        scales = (a[1] if len(a) == 2 else a[2]).reshape(-1).tolist()
        how = {**step.how, "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor"} if self.version < 11 else step.how
        return _resize(x, [(scale, int(math.floor(have * scale))) for scale, have in zip(scales, x.shape)], how)

    do_Upsample = do_Resize

    def do_LeakyRelu(self, step, a):
        return F.leaky_relu(a[0], step.how.get("alpha", 0.01))

    def do_Elu(self, step, a):
        return F.elu(a[0], step.how.get("alpha", 1.0))

    def do_HardSigmoid(self, step, a):
        return (a[0] * step.how.get("alpha", 0.2) + step.how.get("beta", 0.5)).clamp(0, 1)

    def do_Clip(self, step, a):
        low = a[1] if len(a) > 1 else step.how.get("min")
        high = a[2] if len(a) > 2 else step.how.get("max")
        return a[0].clamp(None if low is None else float(low), None if high is None else float(high)) if low is not None or high is not None else a[0]

    def do_Softmax(self, step, a):
        x = a[0]
        if self.version >= 13:
            return torch.softmax(x, step.how.get("axis", -1))
        axis = step.how.get("axis", 1) % x.ndim  # the old way: everything from this side on is one row
        return torch.softmax(x.flatten(axis), -1).reshape(x.shape)

    def do_Concat(self, step, a):
        return torch.cat(a, step.how["axis"])

    def do_Split(self, step, a):
        axis = step.how.get("axis", 0)
        sizes = _list(a[1]) if len(a) > 1 and a[1] is not None else step.how.get("split")
        if not sizes:
            each = math.ceil(a[0].shape[axis] / len(step.outputs))
            return list(a[0].split(each, axis))
        return list(a[0].split(sizes, axis))

    def do_Slice(self, step, a):
        x, given = a[0], [None if v is None else _list(v) for v in a[1:]]
        begin, end = given[:2] if given else (step.how["starts"], step.how["ends"])
        axes = (given[2] if len(given) > 2 else step.how.get("axes")) or list(range(len(begin)))
        paces = (given[3] if len(given) > 3 else None) or [1] * len(begin)
        for b, e, axis, pace in zip(begin, end, axes, paces):
            size = x.shape[axis]
            if pace > 0:
                x = x.index_select(axis, torch.arange(*slice(b, e, pace).indices(size))) if pace > 1 else x.narrow(axis, *self._stretch(b, e, size))
            else:
                x = x.index_select(axis, torch.tensor(list(range(*slice(b, None if e < -size else e, pace).indices(size))), dtype=torch.long))
        return x

    @staticmethod
    def _stretch(b, e, size):
        first, stop, _ = slice(b, e).indices(size)
        return first, max(0, stop - first)

    def do_Reshape(self, step, a):
        shape = _list(a[1])
        if not step.how.get("allowzero"):
            shape = [a[0].shape[i] if n == 0 else n for i, n in enumerate(shape)]
        return a[0].reshape(shape)

    def do_Flatten(self, step, a):
        axis = step.how.get("axis", 1)
        axis += a[0].ndim if axis < 0 else 0
        return a[0].reshape(math.prod(a[0].shape[:axis]), -1)

    def do_Transpose(self, step, a):
        return a[0].permute(step.how.get("perm") or list(range(a[0].ndim))[::-1])

    @staticmethod
    def _axes(step, a):
        return _list(a[1]) if len(a) > 1 and a[1] is not None else step.how.get("axes")

    def do_Squeeze(self, step, a):
        axes = self._axes(step, a)
        return a[0].squeeze() if axes is None else a[0].squeeze(tuple(axes))

    def do_Unsqueeze(self, step, a):
        x, axes = a[0], self._axes(step, a)
        for axis in sorted(v % (x.ndim + len(axes)) for v in axes):
            x = x.unsqueeze(axis)
        return x

    def _reduce(self, step, a, fn):
        axes, keep = self._axes(step, a), bool(step.how.get("keepdims", 1))
        if not axes:
            if step.how.get("noop_with_empty_axes"):
                return a[0]
            axes = list(range(a[0].ndim))
        return fn(a[0], tuple(axes), keep)

    def do_ReduceMean(self, step, a):
        return self._reduce(step, a, lambda x, axes, keep: x.mean(axes, keepdim=keep))

    def do_ReduceSum(self, step, a):
        return self._reduce(step, a, lambda x, axes, keep: x.sum(axes, keepdim=keep))

    def do_ReduceMax(self, step, a):
        return self._reduce(step, a, lambda x, axes, keep: x.amax(axes, keepdim=keep))

    def do_ReduceMin(self, step, a):
        return self._reduce(step, a, lambda x, axes, keep: x.amin(axes, keepdim=keep))

    def do_Gather(self, step, a):
        x, which = a[0], a[1].long()
        axis = step.how.get("axis", 0) % x.ndim
        which = torch.where(which < 0, which + x.shape[axis], which)
        return x.index_select(axis, which.reshape(-1)).reshape([*x.shape[:axis], *which.shape, *x.shape[axis + 1 :]])  # (a list: one number picked out of a row has no sides at all)

    def do_Shape(self, step, a):
        return torch.tensor(a[0].shape, dtype=torch.int64)[slice(step.how.get("start", 0), step.how.get("end"))]

    def do_Cast(self, step, a):
        return a[0].to(torch.from_numpy(np.zeros(0, KINDS[step.how["to"]])).dtype)

    def do_ConstantOfShape(self, step, a):
        value = step.how.get("value")
        value = torch.zeros(1) if value is None else torch.from_numpy(np.array(value))
        return value.reshape(-1)[:1].expand(_list(a[0])).clone() if a[0].numel() else value.reshape(())

    def do_Expand(self, step, a):
        return a[0].broadcast_to(torch.broadcast_shapes(a[0].shape, tuple(_list(a[1]))))

    def do_Tile(self, step, a):
        return a[0].repeat(_list(a[1]))

    def do_Range(self, step, a):
        begin, end, pace = (v.item() for v in a)
        return torch.arange(begin, end, pace, dtype=a[0].dtype)

    def do_Pad(self, step, a):
        mode = step.how.get("mode", "constant") or "constant"
        pads = _list(a[1]) if len(a) > 1 and a[1] is not None else step.how["pads"]
        if len(a) > 3 and a[3] is not None:
            raise NotImplementedError("Pad of chosen sides")
        count = len(pads) // 2
        borders = [(pads[i], pads[i + count]) for i in range(count)]
        if mode == "constant":
            value = a[2] if len(a) > 2 and a[2] is not None else step.how.get("value", 0.0)
            return F.pad(a[0], _flat(borders), value=float(value))
        if any(map(any, borders[:-2])):
            raise NotImplementedError("Pad with mirrored channels")
        return F.pad(a[0], _flat(borders[-2:]), mode={"reflect": "reflect", "edge": "replicate"}[mode])

    def do_Gemm(self, step, a):
        how = step.how
        x, y = (a[i].mT if how.get(turn) else a[i] for i, turn in ((0, "transA"), (1, "transB")))
        out = how.get("alpha", 1.0) * (x @ y)
        return out if len(a) < 3 or a[2] is None else out + how.get("beta", 1.0) * a[2]
