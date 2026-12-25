"""AIs that FIND a face in a photo.

Every face-swap (deepfake) tool starts with one: no face found, nothing to swap. They do not
care whose face it is (that is faces.py). Openly licensed ones, each fed the way its own
program feeds it:

    yoloface               what the tool FaceFusion uses unless told otherwise (GPL-3.0)
    yunet                  OpenCV's (MIT)
    retina_mv2 retina_r34  RetinaFace by github.com/yakhyo/retinaface-pytorch (MIT)
    mtcnn                  github.com/timesler/facenet-pytorch (MIT); three small nets in a row
    s3fd                   github.com/1adrianb/face-alignment (BSD-3-Clause)
    blaze                  Google's for phones (Apache-2.0), run by Google's own program

As judges they run in the usual program for each. To practise on them, `maps` gives the same
scores with their slopes: yoloface and yunet through onnx_net.py, blaze through lite.py.

InsightFace's finders, which many tools use, are for non-commercial research only, so they
are not here: what is measured with this file says nothing certain about them. No face is
swapped anywhere in this project.

`faces(rgb)` gives one row per face: left, top, right, bottom, how sure (0..1), and five
points (eyes, nose, corners of the mouth; not a number where a finder gives none), in pixels
of the picture it was shown. Everything it is at least a little sure of (FAINT) is listed;
`sure` says from where on it counts as found: 0.5, as in FaceFusion (RetinaFace's own makers
draw a box from 0.6 on, so 0.5 is the stricter reading), 0.7 for MTCNN, which gives nothing below.
"""
from __future__ import annotations

import importlib
import math
import sys
import types
import zipfile
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import CODE, WEIGHTS, alone, load_state
from .lite import Lite
from .onnx_net import Onnx

FOLDER = WEIGHTS / "face_finders"
USUAL = 640  # the longest side face-swap tools shrink a photo to before they look for faces
FAINT = 0.05
SURE = 2.0  # practice pushes the raw score below minus this (a 12% "yes"), as in finder_pass.py
SUREST = 24  # how many of the surest places are pushed at a time
BANDS = {"usual": (20, 20), "small": (5, 19), "large": (21, 32)}  # longest side of the shrunk photo, in 32s: 640, 160..608, 672..1024


def shrunk(rgb, longest=USUAL):
    """The picture as FaceFusion shrinks it (two neighbours mixed each way, no averaging; a small one stays as it
    is), and how many of its pixels one pixel of the small one spans, across and down."""
    import cv2

    h, w = rgb.shape[:2]
    if max(h, w) <= longest:
        return rgb, 1.0, 1.0
    scale = longest / max(h, w)
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)))
    return small, w / small.shape[1], h / small.shape[0]


def overlap(row, rows):
    """Shared area over joint area of one box and many."""
    wide = np.minimum(row[2], rows[:, 2]) - np.maximum(row[0], rows[:, 0])
    high = np.minimum(row[3], rows[:, 3]) - np.maximum(row[1], rows[:, 1])
    both = np.maximum(0, wide) * np.maximum(0, high)

    def area(r):
        return np.maximum(0, r[..., 2] - r[..., 0]) * np.maximum(0, r[..., 3] - r[..., 1])

    return both / np.maximum(area(row) + area(rows) - both, 1e-9)


def thinned(rows, most):
    """The surest rows, without those that overlap a surer one by more than `most`."""
    rows, kept = rows[np.argsort(-rows[:, 4])], []
    while len(rows):
        kept.append(rows[0])
        rows = rows[1:][overlap(rows[0], rows[1:]) <= most]
    return np.array(kept).reshape(-1, 15)


class FaceFinder:
    name, sure = "", 0.5
    sizes = (USUAL, 320, 1024)  # the usual size first; the others are what someone tries who does not give up
    largest = 1024  # practice looks are no larger than this

    def maps(self, x, face, rng):
        """For practising. x: a small picture (1, 3, h, w), 0..1, with slopes; face: its outline in the same picture.
        ([(cell size, how much it leans to "a face" at every cell: raw scores, above 0 = yes)], the size the picture has
        in the frame the AI looks at, and where in that frame its corner lies: down, across)"""
        raise NotImplementedError

    def rows(self, small):
        """The faces in a small RGB picture (uint8), in its own pixels."""
        raise NotImplementedError

    def faces(self, rgb, longest=USUAL):
        small, across, down = shrunk(rgb, longest)
        rows = np.array(self.rows(small), np.float64).reshape(-1, 15)
        rows[:, [0, 2, 5, 7, 9, 11, 13]] *= across
        rows[:, [1, 3, 6, 8, 10, 12, 14]] *= down
        return rows

    def close(self):
        pass


def cut_up(lean, h, w, steps=(8, 16, 32)):
    """One long row of scores cut into the maps it is made of, one per cell size"""
    maps, start = [], 0
    for step in steps:
        rows, cols = h // step, w // step
        maps.append((step, lean[start : start + rows * cols].reshape(1, 1, rows, cols)))
        start += rows * cols
    if start != len(lean):
        raise ValueError(f"{len(lean)} scores do not fit a picture of {w} x {h}")
    return maps


def before_sigmoid(net, x, answer):
    """The name, inside an Onnx net, of the raw numbers whose sigmoid is `answer` (its scores 0..1 are flat where
    it is sure: no slope to follow)."""
    with torch.no_grad():
        have = net.run([x], keep=True)
        want = answer(have).reshape(-1)
        for step in net.steps:
            if step.kind == "Sigmoid" and have[step.outputs[0]].numel() == want.numel() and torch.allclose(have[step.outputs[0]].reshape(-1), want, atol=1e-6):
                return step.inputs[0]
    raise ValueError("the raw scores were not found")


class YoloFace(FaceFinder):
    name, file = "yoloface", FOLDER / "yoloface_8n.onnx"
    sizes = (USUAL, 320)  # it reads nothing larger
    largest, open = USUAL, None

    def __init__(self, threads=0):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.net = onnxruntime.InferenceSession(str(self.file), options, providers=["CPUExecutionProvider"])

    def rows(self, small):
        frame = np.zeros((USUAL, USUAL, 3), np.float32)
        frame[: small.shape[0], : small.shape[1]] = small[..., ::-1]
        out = np.squeeze(self.net.run(None, {self.net.get_inputs()[0].name: frame.transpose(2, 0, 1)[None] / 255.0})[0]).T
        out = out[out[:, 4] > FAINT]
        middle, half = out[:, :2], out[:, 2:4] / 2
        points = out[:, 5:].reshape(-1, 5, 3)[..., :2].reshape(-1, 10)
        return thinned(np.concatenate([middle - half, middle + half, out[:, 4:5], points], 1), 0.4)

    def maps(self, x, face, rng):
        h, w = x.shape[-2:]
        frame = F.pad(x.flip(1), (0, USUAL - w, 0, USUAL - h))
        if self.open is None:
            self.open = Onnx.read(self.file)
            self.lean = before_sigmoid(self.open, frame.detach(), lambda have: have[self.open.outputs[0]][0, 4])
        return cut_up(self.open.run([frame], [self.lean])[self.lean].reshape(-1), USUAL, USUAL), (h, w), (0, 0)


class YuNet(FaceFinder):
    name, file, open = "yunet", FOLDER / "face_detection_yunet_2023mar.onnx", None

    def __init__(self, threads=0):
        import cv2

        self.net = cv2.FaceDetectorYN.create(str(self.file), "", (320, 320), FAINT)

    def rows(self, small):
        self.net.setInputSize(small.shape[1::-1])
        found = self.net.detect(small[..., ::-1].copy())[1]
        if found is None:
            return np.zeros((0, 15))
        found = np.asarray(found, np.float64)
        return np.concatenate([found[:, :2], found[:, :2] + found[:, 2:4], found[:, 14:15], found[:, 4:14]], 1)

    def maps(self, x, face, rng):
        h, w = x.shape[-2:]
        frame = F.pad(x.flip(1) * 255.0, (0, -w % 32, 0, -h % 32))  # OpenCV fills up to whole cells with black
        if self.open is None:
            self.open = Onnx.read(self.file)
            self.lean = [[before_sigmoid(self.open, frame.detach(), lambda have, n=f"{what}_{step}": have[n]) for step in (8, 16, 32)] for what in ("cls", "obj")]
        have = self.open.run([frame], sum(self.lean, []))
        kind, there = (torch.cat([have[n].reshape(-1) for n in names]) for names in self.lean)
        both = (F.logsigmoid(kind) + F.logsigmoid(there)) / 2  # it calls the root of the two chances its score
        lean = both - torch.log(-torch.expm1(both.clamp(max=-1e-6)))
        return cut_up(lean, *frame.shape[-2:]), (h, w), (0, 0)


class TorchFinder(nn.Module, FaceFinder):
    """One that runs in PyTorch: `raw` keeps the slopes."""

    def __init__(self, net):
        super().__init__()
        self.net = net.float().eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def tensor(small):
        return torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)[None].float() / 255.0


CAFFE = (104.0, 117.0, 123.0)  # blue, green, red: taken off by both RetinaFace and S3FD


def _package(name, folder):
    """One project's folder under a name of its own (see faces.py)."""
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    return lambda part: importlib.import_module(f"{name}.{part}")


@contextmanager
def weights_as_data():
    """Makers' code that opens its weights files itself: files from before 2020, which torch.load no longer
    takes, go through our own reader, which like torch.load accepts plain numbers only."""
    genuine = torch.load
    torch.load = lambda path, *_, **__: genuine(path, map_location="cpu", weights_only=True) if zipfile.is_zipfile(path) else load_state(path)
    try:
        yield
    finally:
        torch.load = genuine


class Retina(TorchFinder):
    kind = "mobilenetv2"

    def __init__(self, threads=0):
        with alone("retinaface-pytorch", ("models", "layers", "utils", "config")):
            from config import get_config
            from models import RetinaFace

            self_config = {**get_config(self.kind), "pretrain": False}
            net = RetinaFace(self_config)
        net.load_state_dict(load_state(self.file))
        super().__init__(net)
        self.steps, self.boxes = self_config["steps"], self_config["min_sizes"]
        self._raw = None
        net.class_head.register_forward_hook(lambda module, given, out: setattr(self, "_raw", out))

    def anchors(self, h, w):
        """middle x, middle y, side of every place it looks at, in pixels, in the order of its answers"""
        out = []
        for step, sides in zip(self.steps, self.boxes):
            y, x, side = np.meshgrid(np.arange(math.ceil(h / step)), np.arange(math.ceil(w / step)), sides, indexing="ij")
            out.append(np.stack([(x + 0.5) * step, (y + 0.5) * step, side], -1).reshape(-1, 3))
        return np.concatenate(out)

    def raw(self, x):
        """(how much more it leans to "a face" than to "none" at every anchor, boxes, points): raw scores"""
        where, _, points = self.net(x.flip(1) * 255.0 - x.new_tensor(CAFFE).view(1, 3, 1, 1))
        return self._raw[0, :, 1] - self._raw[0, :, 0], where[0], points[0]

    def maps(self, x, face, rng):
        (h, w), lean, start, out = x.shape[-2:], self.raw(x)[0], 0, []
        for step, sides in zip(self.steps, self.boxes):
            rows, cols = math.ceil(h / step), math.ceil(w / step)
            out.append((step, lean[start : start + rows * cols * len(sides)].reshape(rows, cols, len(sides)).amax(-1)[None, None]))
            start += rows * cols * len(sides)
        return out, (h, w), (0, 0)

    @torch.no_grad()
    def rows(self, small):
        lean, where, points = (t.double().numpy() for t in self.raw(self.tensor(small)))
        a = self.anchors(*small.shape[:2])
        sure = 1 / (1 + np.exp(-lean))
        keep = sure > FAINT
        a, sure, where, points = a[keep], sure[keep], where[keep], points[keep]
        side = a[:, 2:3]
        middle, half = a[:, :2] + where[:, :2] * 0.1 * side, side * np.exp(where[:, 2:] * 0.2) / 2
        spots = (a[:, None, :2] + points.reshape(-1, 5, 2) * 0.1 * side[:, None]).reshape(-1, 10)
        return thinned(np.concatenate([middle - half, middle + half, sure[:, None], spots], 1), 0.4)


class RetinaMobile(Retina):
    name, file = "retina_mv2", FOLDER / "retinaface_mv2.pth"


class RetinaRes34(Retina):
    name, file, kind = "retina_r34", FOLDER / "retinaface_r34.pth", "resnet34"


class S3fd(TorchFinder):
    name, file = "s3fd", FOLDER / "s3fd-619a316812.pth"

    def __init__(self, threads=0):
        net = _package("sfd_code", CODE / "face-alignment" / "face_alignment" / "detection" / "sfd")("net_s3fd").s3fd()
        net.load_state_dict(load_state(self.file))
        super().__init__(net)

    def raw(self, x):
        """[(step, lean to "a face", boxes)] for its six layers"""
        out = self.net(x.flip(1) * 255.0 - x.new_tensor(CAFFE).view(1, 3, 1, 1))
        return [(2 ** (i + 2), out[2 * i][:, 1] - out[2 * i][:, 0], out[2 * i + 1][0]) for i in range(len(out) // 2)]

    def maps(self, x, face, rng):  # (its finest layer looks for faces of 16 pixels)
        return [(step, lean[:, None]) for step, lean, _ in self.raw(x)[1:]], x.shape[-2:], (0, 0)

    @torch.no_grad()
    def rows(self, small):
        found = []
        for step, lean, where in self.raw(self.tensor(small)):
            sure, where = torch.sigmoid(lean[0]).double().numpy(), where.double().numpy()
            y, x = np.nonzero(sure > FAINT)
            side, where = 4.0 * step, where[:, y, x].T
            middle = np.stack([x + 0.5, y + 0.5], 1) * step + where[:, :2] * 0.1 * side
            half = side * np.exp(where[:, 2:] * 0.2) / 2
            found.append(np.concatenate([middle - half, middle + half, sure[y, x][:, None], np.full((len(y), 10), np.nan)], 1))
        return thinned(np.concatenate(found), 0.3)


class Mtcnn(FaceFinder):
    name, sure = "mtcnn", 0.7  # (it gives nothing it is less sure of)

    file = CODE / "facenet-pytorch" / "data" / "onet.pt"

    def __init__(self, threads=0):
        code = _package("facenet_code", CODE / "facenet-pytorch" / "models")("mtcnn")
        with weights_as_data():
            self.net = code.MTCNN(keep_all=True, device=torch.device("cpu"))
        self._raw = None
        for net in (self.net.pnet, self.net.rnet, self.net.onet):
            for p in net.parameters():
                p.requires_grad_(False)
            for part in net.modules():
                if isinstance(part, nn.Softmax):
                    part.register_forward_hook(lambda module, given, out: setattr(self, "_raw", given[0][:, 1] - given[0][:, 0]))

    def rows(self, small):
        from PIL import Image

        try:
            boxes, sure, points = self.net.detect(Image.fromarray(small), landmarks=True)
        except (RuntimeError, ValueError) as error:  # its code trips over a picture in which its first net sees nothing
            if "non-empty" in str(error) or "expected a non-empty" in str(error) or "need at least one array" in str(error):
                return np.zeros((0, 15))
            raise
        if boxes is None or boxes[0] is None:
            return np.zeros((0, 15))
        return np.concatenate([np.asarray(boxes, np.float64), np.asarray(sure, np.float64)[:, None], np.asarray(points, np.float64).reshape(-1, 10)], 1)

    def maps(self, x, face, rng, stage=None):
        """One of its three nets a look: each of them has to say yes before it calls something a face. The first
        looks everywhere, in many sizes; the other two are shown the square the net before them pointed at."""
        h, w = x.shape[-2:]
        rows, cols, nothing = math.ceil(h / 8), math.ceil(w / 8), -20.0
        ys, xs = torch.nonzero(face[0, 0] > 0.5, as_tuple=True)
        if not len(ys):
            return [(8, x.new_full((1, 1, rows, cols), nothing))], (h, w), (0, 0)
        top, bottom, left, right = float(ys.min()), float(ys.max()) + 1, float(xs.min()), float(xs.max()) + 1
        side, photo, painted = max(bottom - top, right - left), x * 255.0, []
        stage = int(rng.integers(0, 3)) if stage is None else stage
        if stage == 0:
            scale = 12.0 / 20
            while min(h, w) * scale >= 12:
                if 0.5 * side <= 12 / scale <= 1.7 * side:
                    self.net.pnet((F.interpolate(photo, size=(int(h * scale + 1), int(w * scale + 1)), mode="area") - 127.5) * 0.0078125)
                    lean = self._raw[0]
                    # answer (i, j) is about the little window whose middle is (2 j + 6.5, 2 i + 6.5) / scale
                    down, across = (((torch.arange(n) + 0.5) * 8 * scale - 6.5) / 2 for n in (rows, cols))
                    inside = ((down > -0.5) & (down < lean.shape[0] - 0.5))[:, None] & ((across > -0.5) & (across < lean.shape[1] - 0.5))[None]
                    spots = lean[down.round().long().clamp(0, lean.shape[0] - 1)][:, across.round().long().clamp(0, lean.shape[1] - 1)]
                    painted.append(torch.where(inside, spots, nothing))
                scale *= 0.709
        else:
            own, crops, places = (24, 48)[stage - 1], [], []
            for _ in range(4):
                size = side * (0.8 + 0.45 * rng.random())
                y = (top + bottom) / 2 + (rng.random() - 0.5) * 0.3 * side - size / 2
                x0 = (left + right) / 2 + (rng.random() - 0.5) * 0.3 * side - size / 2
                a, b, c, d = max(0, int(y)), min(h, int(y + size)), max(0, int(x0)), min(w, int(x0 + size))
                crops.append(F.interpolate(photo[..., a:b, c:d], size=(own, own), mode="area"))
                places.append((a, b, c, d))
            (self.net.rnet if stage == 1 else self.net.onet)((torch.cat(crops) - 127.5) * 0.0078125)
            for lean, (a, b, c, d) in zip(self._raw, places):
                spot = torch.zeros(rows, cols, dtype=torch.bool)
                spot[a // 8 : math.ceil(b / 8), c // 8 : math.ceil(d / 8)] = True
                painted.append(torch.where(spot, lean, nothing))
        return [(8, torch.stack(painted)[None] if painted else x.new_full((1, 1, rows, cols), nothing))], (h, w), (0, 0)


class Blaze(FaceFinder):
    name, file, open = "blaze", FOLDER / "blaze_face_short_range.tflite", None
    sizes = (USUAL,)  # Google's program shrinks everything to 128 x 128 itself

    def __init__(self, threads=0):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

        self.picture = lambda rgb: Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        self.net = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(base_options=BaseOptions(model_asset_path=str(self.file)), min_detection_confidence=FAINT))

    def rows(self, small):
        h, w = small.shape[:2]
        found = []
        for face in self.net.detect(self.picture(small)).detections:
            box, spots = face.bounding_box, [(p.x * w, p.y * h) for p in face.keypoints or []]
            points = np.full(10, np.nan)
            points[:6] = np.array(spots[:3], np.float64).ravel() if len(spots) >= 3 else np.nan  # eyes and nose; it has one point for the mouth
            found.append([box.origin_x, box.origin_y, box.origin_x + box.width, box.origin_y + box.height, face.categories[0].score, *points])
        return np.array(found, np.float64).reshape(-1, 15)

    def maps(self, x, face, rng):
        if self.open is None:
            self.open = Lite.read(self.file)
        own = self.open.file.shapes[self.open.file.inputs[0]][1]
        h, w = x.shape[-2:]
        scale = own / max(h, w)
        high, wide = max(1, round(h * scale)), max(1, round(w * scale))
        top, left = (own - high) // 2, (own - wide) // 2
        small = F.interpolate(x, size=(high, wide), mode="bilinear", align_corners=False)  # two neighbours each way, no averaging
        frame = F.pad(small, (left, own - wide - left, top, own - high - top))  # the rest is black
        answers = self.open((frame * 2.0 - 1.0).permute(0, 2, 3, 1))
        lean = next(a for a in answers if a.shape[-1] == 1).reshape(-1)
        near, far = lean[: (own // 8) ** 2 * 2].reshape(own // 8, own // 8, 2), lean[(own // 8) ** 2 * 2 :].reshape(own // 16, own // 16, 6)
        return [(8, near.amax(-1)[None, None]), (16, far.amax(-1)[None, None])], (high, wide), (top, left)

    def close(self):
        self.net.close()


KINDS = {kind.name: kind for kind in (YoloFace, YuNet, RetinaMobile, RetinaRes34, S3fd, Mtcnn, Blaze)}


def here():
    """The names whose files are on this machine."""
    return [name for name, kind in KINDS.items() if kind.file.is_file()]


class FaceEye(nn.Module):
    """A face finder in the shape the faint noise layer practises on (finder_pass.practise): a stack of maps of raw
    scores (one for every size it looks for), above 0 = "a face, here". Give the outline of the FACE as the person's outline."""

    prompted = tapped = False
    any_size = False
    own_ways = True  # it shrinks a photo in many ways by itself
    side = USUAL

    def __init__(self, finder, seed=0, band=None):
        super().__init__()
        self.finder, self.name, self.rng, self.band = finder, finder.name, np.random.default_rng(seed), band
        self.outline = None  # the face's outline in the look, given before every score

    def shrink(self, photo):
        """Shrunk the ways tools do it: mostly to the usual size, in half of the looks without averaging. With a
        band this view only ever sees sizes of that band, so each band gets the practice it needs."""
        if self.band is None:
            longest = USUAL if self.rng.random() < 0.5 else min(self.finder.largest, int(self.rng.integers(5, 33)) * 32)
        else:
            low, high = BANDS[self.band]
            longest = min(self.finder.largest, int(self.rng.integers(low, high + 1)) * 32)
        h, w = photo.shape[-2:]
        scale = longest / max(h, w)
        size = max(32, int(h * scale)), max(32, int(w * scale))
        return F.interpolate(photo, size=size, mode="bilinear", align_corners=False, antialias=bool(self.rng.random() < 0.5)).clamp(0, 1)

    def score(self, photo):
        return self.score_at(self.shrink(photo))

    def score_at(self, small):
        face = F.interpolate(self.outline, size=small.shape[-2:], mode="area")
        maps, (h, w), (top, left) = self.finder.maps(small, face, self.rng)
        finest, first = maps[0]
        high, wide = min(first.shape[-2], math.ceil((top + h) / finest)), min(first.shape[-1], math.ceil((left + w) / finest))
        # place (0, 0) of every map lies in the same corner; the coarse maps may reach further than the picture
        same = [m.repeat_interleave(step // finest, 2).repeat_interleave(step // finest, 3)[..., :high, :wide] for step, m in maps]
        same = [F.pad(m, (0, wide - m.shape[-1], 0, high - m.shape[-2]), value=-20.0) for m in same]
        # the face in the same cells (they may end before the picture does, or reach over its edge)
        face = F.pad(F.interpolate(self.outline, size=(h, w), mode="area"), (left, max(0, wide * finest - left - w), top, max(0, high * finest - top - h)))
        self.face = F.avg_pool2d(face[..., : high * finest, : wide * finest], finest)
        return torch.cat(same, 1)

    def on_face(self, score):
        """The raw scores of all places on the face, surest first. (A coarse place covers several of the finest cells,
        with the very same number: it is listed once.)"""
        on = score[0][:, self.face[0, 0] > 0.5].reshape(-1).sort(descending=True).values
        return on[torch.cat([torch.ones(1, dtype=torch.bool), on[1:] < on[:-1]])] if len(on) > 1 else on

    def against(self, score):
        """(what the noise has to bring down to 0, is the face still found?). One place that says yes is enough for a
        finder, so its surest places on the face count, however few they are, and the surest ones most."""
        surest = self.on_face(score)[:SUREST]
        if not len(surest):
            return score.sum() * 0.0, 0.0
        return F.relu(surest + SURE).square().mean(), float(surest[0] > 0)


def eyes(names, seed=0, bands=False):
    """One view per finder, or with bands=True one per finder and band of sizes it can be shown (a finder that
    always shrinks to its own small size has only the usual band)."""
    out = []
    for name in names:
        finder = KINDS[name]()
        for band in BANDS if bands else (None,):
            if bands and band != "usual" and (len(finder.sizes) == 1 or BANDS[band][0] * 32 > finder.largest):
                continue
            out.append(FaceEye(finder, seed + len(out), band))
    return out
