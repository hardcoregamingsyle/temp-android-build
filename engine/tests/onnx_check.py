"""Does cloak/real/onnx_net.py do the steps of an .onnx file the way the usual runner does them?

    python onnx_check.py                          every kind of step, in small files made here
    python onnx_check.py <file.onnx> [...]        real files: the steps in them, and their answers

Needs onnxruntime (the usual runner). Every small file holds one step with the settings that
picture AIs use, fed with random numbers; both must give the same shape and the same numbers.
"""
from __future__ import annotations

import collections
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cloak.real.onnx_net import KINDS, Onnx  # noqa: E402

CODES = {np.dtype(kind): number for number, kind in KINDS.items()}


# ---- a small writer of .onnx files

def whole(value):
    value &= (1 << 64) - 1
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def field(number, value):
    if isinstance(value, int):
        return whole(number << 3) + whole(value)
    if isinstance(value, float):
        return whole(number << 3 | 5) + struct.pack("<f", value)
    value = value.encode() if isinstance(value, str) else bytes(value)
    return whole(number << 3 | 2) + whole(len(value)) + value


def tensor(name, values):
    values = np.asarray(values)
    return b"".join(field(1, int(n)) for n in values.shape) + field(2, CODES[values.dtype]) + field(8, name) + field(9, values.tobytes())


def setting(name, value):
    head = field(1, name)
    if isinstance(value, float):
        return head + field(2, value) + field(20, 1)
    if isinstance(value, int):
        return head + field(3, value) + field(20, 2)
    if isinstance(value, str):
        return head + field(4, value) + field(20, 3)
    if isinstance(value, np.ndarray):
        return head + field(5, tensor("", value)) + field(20, 4)
    return head + b"".join(field(8, int(v)) for v in value) + field(20, 7)


def place(name, kind, shape=None):
    sides = b"" if shape is None else field(2, b"".join(field(1, field(1, int(n))) for n in shape))
    return field(1, name) + field(2, field(1, field(1, kind) + sides))


def file_of(steps, feeds, fixed, outputs, version):
    """steps: [(kind, inputs, outputs, settings)]; outputs: {name: kind of number}"""
    graph = b"".join(field(1, b"".join(field(1, n) for n in ins) + b"".join(field(2, n) for n in outs) + field(4, kind)
                           + b"".join(field(5, setting(k, v)) for k, v in how.items())) for kind, ins, outs, how in steps)
    graph += field(2, "small") + b"".join(field(5, tensor(n, v)) for n, v in fixed.items())
    graph += b"".join(field(11, place(n, CODES[v.dtype], v.shape)) for n, v in feeds.items()) + b"".join(field(12, place(n, kind)) for n, kind in outputs.items())
    return field(1, 8) + field(7, graph) + field(8, field(1, "") + field(2, version))


def usual(data, feeds, wanted=None):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.log_severity_level = 2, 3
    net = onnxruntime.InferenceSession(data if isinstance(data, bytes) else str(data), options, providers=["CPUExecutionProvider"])
    return net.run(wanted, feeds)


# ---- one small file per kind of step

def cases():
    rng = np.random.default_rng(0)

    def f(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    def i(*values):
        return np.array(values, np.int64)

    x = f(1, 8, 13, 17)
    one = lambda kind, how=None, version=13, more=None, feed=x, outs=1, number=1: (kind, [(kind, ["x", *(more or {})], [f"y{k}" for k in range(outs)], how or {})], {"x": feed}, more or {}, {f"y{k}": number for k in range(outs)}, version)  # noqa: E731
    yield one("Conv", {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1]}, more={"w": f(6, 8, 3, 3), "b": f(6)})
    yield one("Conv", {"kernel_shape": [3, 5], "strides": [2, 1], "pads": [0, 2, 1, 2], "group": 8, "dilations": [1, 1]}, more={"w": f(8, 1, 3, 5)})
    yield one("Conv", {"auto_pad": "SAME_UPPER", "strides": [2, 2]}, more={"w": f(4, 8, 3, 3)})
    yield one("Conv", {"auto_pad": "SAME_LOWER", "strides": [2, 2]}, more={"w": f(4, 8, 4, 4)})
    yield one("Conv", {"dilations": [2, 2], "pads": [2, 2, 2, 2]}, more={"w": f(4, 8, 3, 3)})
    yield one("ConvTranspose", {"strides": [2, 2], "pads": [1, 1, 1, 1], "output_padding": [1, 1]}, more={"w": f(8, 5, 3, 3), "b": f(5)})
    yield one("MaxPool", {"kernel_shape": [5, 5], "pads": [2, 2, 2, 2], "strides": [1, 1]})
    yield one("MaxPool", {"kernel_shape": [2, 2], "strides": [2, 2]})
    yield one("MaxPool", {"kernel_shape": [3, 3], "strides": [2, 2], "ceil_mode": 1}, version=11)
    yield one("AveragePool", {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1]})
    yield one("AveragePool", {"kernel_shape": [3, 3], "strides": [1, 1], "pads": [1, 1, 1, 1], "count_include_pad": 1})
    yield one("GlobalAveragePool")
    yield one("GlobalMaxPool")
    yield one("InstanceNormalization", {"epsilon": 1e-3}, more={"s": f(8), "b": f(8)})
    yield one("BatchNormalization", {"epsilon": 1e-3}, more={"s": f(8), "b": f(8), "m": f(8), "v": np.abs(f(8)) + 0.1})
    for version, more in ((13, {"r": np.zeros(0, np.float32), "s": np.array([1, 1, 2, 2], np.float32)}), (10, {"s": np.array([1, 1, 2, 2], np.float32)}),
                          (13, {"r": np.zeros(0, np.float32), "n": np.zeros(0, np.float32), "z": i(1, 8, 26, 51)}), (13, {"r": np.zeros(0, np.float32), "s": np.array([1, 1, 0.6, 1.7], np.float32)})):
        for how in ([{"mode": "nearest"}, {"mode": "linear"}] if version == 10 else [
                {"mode": "nearest", "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor"}, {"mode": "nearest", "coordinate_transformation_mode": "half_pixel"},
                {"mode": "linear", "coordinate_transformation_mode": "pytorch_half_pixel"}, {"mode": "linear", "coordinate_transformation_mode": "align_corners"}, {"mode": "linear"}]):
            yield one("Resize", how, version, more)
    for kind in ("Sigmoid", "Relu", "Tanh", "Exp", "Abs", "Neg", "Floor", "Ceil", "Erf", "Softplus", "Identity", "LeakyRelu", "Elu", "HardSigmoid", "Sin", "Cos", "Reciprocal"):
        yield one(kind)
    yield one("HardSwish", version=14)
    yield one("LeakyRelu", {"alpha": 0.1})
    for kind in ("Sqrt", "Log"):
        yield one(kind, feed=np.abs(x) + 0.01)
    for kind in ("Add", "Sub", "Mul", "Div", "Max", "Min", "PRelu"):
        yield one(kind, more={"w": f(8, 1, 1)})
    yield one("Pow", more={"w": np.array(2.0, np.float32)})
    yield one("Div", feed=i(7, -7, 9), more={"w": i(2, 2, -4)}, number=7)
    for kind in ("Equal", "Less", "Greater"):
        yield one(kind, more={"w": f(8, 1, 1)}, number=9)
    yield one("Clip", more={"low": np.array(-0.5, np.float32), "high": np.array(0.7, np.float32)})
    yield one("Clip", {"min": -0.5, "max": 0.7}, version=6)
    yield one("Softmax", {"axis": 1}, feed=f(1, 16, 4, 30))
    yield one("Softmax", {"axis": 1}, version=11, feed=f(2, 6, 5))
    yield one("Softmax", version=13, feed=f(2, 6, 5))
    yield one("Concat", {"axis": 1}, more={"w": f(1, 3, 13, 17)})
    yield one("Split", {"axis": 1}, outs=2)
    yield one("Split", {"axis": 1}, more={"n": i(3, 5)}, outs=2)
    yield one("Split", {"axis": 1, "split": [6, 2]}, version=11, outs=2)
    yield one("Slice", more={"b": i(2, 1), "e": i(9223372036854775807, -1), "a": i(1, 3)})
    yield one("Slice", more={"b": i(0), "e": i(7), "a": i(1), "p": i(3)})
    yield one("Slice", more={"b": i(-1), "e": i(-9223372036854775807), "a": i(2), "p": i(-1)})
    yield one("Slice", {"starts": [1, 2], "ends": [5, 9], "axes": [1, 2]}, version=9)
    yield one("Reshape", more={"s": i(0, 2, -1, 17)})
    yield one("Flatten", {"axis": 2})
    yield one("Transpose", {"perm": [0, 2, 3, 1]})
    yield one("Squeeze", more={"a": i(0)})
    yield one("Squeeze", {"axes": [0]}, version=11)
    yield one("Unsqueeze", more={"a": i(0, -1)})
    yield one("Unsqueeze", {"axes": [2]}, version=11)
    for kind in ("ReduceMean", "ReduceMax", "ReduceMin"):
        yield one(kind, {"axes": [2, 3], "keepdims": 0}, version=12)
    yield one("ReduceSum", {"keepdims": 1}, more={"a": i(1)})
    yield one("ReduceMean", version=12)
    yield one("Gather", {"axis": 1}, more={"n": i(0, -1, 3)})
    yield one("Gather", {"axis": 2}, more={"n": np.array(4, np.int64)})
    yield one("Gather", feed=f(9), more={"n": np.array(-2, np.int64)})
    yield one("Shape", number=7)
    # the photo's own sides read off, one taken out and doubled, and put together again, as many files do before they enlarge
    yield ("its own size", [("Shape", ["x"], ["all"], {}), ("Gather", ["all", "second"], ["one"], {"axis": 0}), ("Mul", ["one", "two"], ["more"], {}), ("Unsqueeze", ["more"], ["row"], {"axes": [0]}),
                            ("Concat", ["row", "rest"], ["sides"], {"axis": 0}), ("Reshape", ["x", "sides"], ["y0"], {})],
           {"x": f(1, 6, 4, 5)}, {"second": np.array(1, np.int64), "two": np.array(2, np.int64), "rest": i(2, -1)}, {"y0": 1}, 11)
    yield one("Cast", {"to": 7}, number=7)
    yield one("ConstantOfShape", {"value": np.array([2.5], np.float32)}, feed=i(2, 3))
    yield one("Expand", more={"s": i(2, 1, 1, 17)}, feed=f(2, 4, 1))
    yield one("Tile", more={"n": i(1, 2, 1, 3)})
    yield one("Range", feed=np.array(1, np.int64), more={"e": np.array(9, np.int64), "p": np.array(3, np.int64)}, number=7)
    yield one("Pad", {"mode": "constant"}, more={"n": i(0, 0, 1, 2, 0, 0, 3, 0), "v": np.array(1.5, np.float32)})
    yield one("Pad", {"mode": "reflect"}, more={"n": i(0, 0, 1, 2, 0, 0, 3, 4)})
    yield one("Pad", {"mode": "edge", "pads": [0, 0, 1, 2, 0, 0, 3, 0]}, version=2)
    yield one("MatMul", more={"w": f(17, 5)})
    yield one("Gemm", {"transB": 1, "alpha": 0.5, "beta": 2.0}, feed=f(4, 6), more={"w": f(5, 6), "c": f(5)})
    yield one("Where", feed=x > 0, more={"a": f(1), "b": f(8, 1, 1)})
    # several steps after another, with a fixed number made inside the file, and an answer used twice
    yield ("together", [("Constant", [], ["two"], {"value": np.array(2.0, np.float32)}), ("Conv", ["x", "w"], ["a"], {"pads": [1, 1, 1, 1], "strides": [2, 2]}), ("Sigmoid", ["a"], ["s"], {}),
                        ("Mul", ["a", "s"], ["m"], {}), ("Split", ["m"], ["p", "q"], {"axis": 1}), ("Div", ["p", "two"], ["h"], {}), ("Concat", ["h", "q", "m"], ["y0"], {"axis": 1})],
           {"x": x}, {"w": f(6, 8, 3, 3)}, {"y0": 1, "s": 1}, 13)


def small():
    wrong, count = [], collections.Counter()
    for kind, steps, feeds, fixed, outputs, version in cases():
        data = file_of(steps, feeds, fixed, outputs, version)
        note = f"{kind} {steps[0][3]} (version {version})"
        count[kind] += 1
        try:
            theirs = usual(data, feeds)
        except Exception as error:  # noqa: BLE001
            wrong.append(f"{note}: the usual runner refuses the small file: {str(error)[:200]}")
            continue
        try:
            ours = Onnx(data)(*[torch.from_numpy(np.array(v)) for v in feeds.values()])
        except Exception as error:  # noqa: BLE001
            wrong.append(f"{note}: {type(error).__name__} {str(error)[:200]}")
            continue
        for a, b in zip(theirs, ours):
            b = b.numpy()
            if a.shape != b.shape:
                wrong.append(f"{note}: shape {b.shape} instead of {a.shape}")
            elif not np.allclose(a, b, rtol=1e-4, atol=2e-5):
                wrong.append(f"{note}: differs by up to {np.abs(a.astype(float) - b.astype(float)).max():.4f}")
    print(f"{sum(count.values())} small files, {len(count)} kinds of steps, {len(wrong)} wrong")
    for line in wrong:
        print("   ", line)
    return not wrong


def real(path):
    net = Onnx.read(path)
    print(f"{Path(path).name}: made for version {net.version} of the format; in {net.shapes}; out {net.outputs}")
    print("    steps:", ", ".join(f"{kind} {n}" for kind, n in collections.Counter(s.kind for s in net.steps).most_common()))
    if net.unknown():
        print("    UNKNOWN:", ", ".join(net.unknown()))
        return False
    good = True
    for turn, most in ((0, 1.0), (1, 255.0)):  # some take 0..1, some 0..255
        shape = [n if n else (1 if k == 0 else 640) for k, n in enumerate(net.shapes[net.inputs[0]])]
        ys, xs = np.mgrid[0 : shape[2], 0 : shape[3]] / 40.0
        x = (0.5 + 0.3 * np.sin(xs + np.arange(3)[:, None, None]) * np.cos(ys) + 0.2 * np.random.default_rng(turn).random((3, *ys.shape)))[None].astype(np.float32) * most
        start = time.time()
        theirs = usual(Path(path), {net.inputs[0]: x}, net.outputs)
        middle, photo = time.time(), torch.from_numpy(x).requires_grad_(True)
        ours = net(photo)
        off = max(float(np.abs(a - b.detach().numpy()).max() / max(1.0, np.abs(a).max())) for a, b in zip(theirs, ours))
        sum(o.double().abs().mean() for o in ours).backward()
        slope = float(photo.grad.abs().mean())
        fine = off < 1e-3 and np.isfinite(slope) and slope > 0
        good &= fine
        print(f"    colours up to {most:.0f}: largest difference {off:.6f} of its largest number; a slope reaches {float((photo.grad != 0).float().mean()) * 100:.0f}% of the photo; "
              f"{middle - start:.2f}s there, {time.time() - middle:.2f}s here{'' if fine else '   WRONG'}")
    return good


def main():
    torch.set_num_threads(2)
    fine = all([real(path) for path in sys.argv[1:]]) if len(sys.argv) > 1 else small()
    if not fine:
        raise SystemExit("not the same")


if __name__ == "__main__":
    main()
