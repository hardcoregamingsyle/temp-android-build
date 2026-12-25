"""AIs that FIND a face in a photo.

Every face-swap (deepfake) tool starts with one: no face found, nothing to swap. They do not
care whose face it is (that is faces.py). Openly licensed ones, each fed the way its own
program feeds it:

    yoloface               what the tool FaceFusion uses unless told otherwise (GPL-3.0); only judges
    yunet                  OpenCV's (MIT); only judges
    retina_mv2 retina_r34  RetinaFace by github.com/yakhyo/retinaface-pytorch (MIT)
    mtcnn                  github.com/timesler/facenet-pytorch (MIT); three small nets in a row
    s3fd                   github.com/1adrianb/face-alignment (BSD-3-Clause)
    blaze                  Google's for phones (Apache-2.0), run by Google's own program; only judges

InsightFace's finders, which many tools use, are for non-commercial research only, so they
are not here: what is measured with this file says nothing certain about them. No face is
swapped anywhere in this project.

`faces(rgb)` gives one row per face: left, top, right, bottom, how sure (0..1), and five
points (eyes, nose, corners of the mouth; not a number where a finder gives none), in pixels
of the picture it was shown. Everything it is at least a little sure of (FAINT) is listed;
`sure` says from where on its usual program calls it a face.
"""
from __future__ import annotations

import importlib
import math
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import CODE, WEIGHTS, alone, load_state

FOLDER = WEIGHTS / "face_finders"
USUAL = 640  # the longest side face-swap tools shrink a photo to before they look for faces
FAINT = 0.05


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


class YoloFace(FaceFinder):
    name, file = "yoloface", FOLDER / "yoloface_8n.onnx"
    sizes = (USUAL, 320)  # it reads nothing larger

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


class YuNet(FaceFinder):
    name, file = "yunet", FOLDER / "face_detection_yunet_2023mar.onnx"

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


class TorchFinder(nn.Module, FaceFinder):
    """One that can be practised on: `raw` keeps the slopes."""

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
        self.net = _package("facenet_code", CODE / "facenet-pytorch" / "models")("mtcnn").MTCNN(keep_all=True, device=torch.device("cpu"))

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


class Blaze(FaceFinder):
    name, file = "blaze", FOLDER / "blaze_face_short_range.tflite"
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

    def close(self):
        self.net.close()


KINDS = {kind.name: kind for kind in (YoloFace, YuNet, RetinaMobile, RetinaRes34, S3fd, Mtcnn, Blaze)}


def here():
    """The names whose files are on this machine."""
    return [name for name, kind in KINDS.items() if kind.file.is_file()]


class FaceEye(TorchFinder):
    """A face finder in the shape the faint noise layer practises on (finder_pass.practise): one map of raw
    scores, above 0 = "a face, here". Of all the places and sizes a finder looks at, the surest one counts for each spot.
    Give the outline of the FACE as the person's outline."""

    prompted = tapped = False
    any_size = False
    own_ways = True  # it shrinks a photo in many ways by itself
    side = USUAL

    def __init__(self, finder, seed=0):
        nn.Module.__init__(self)
        self.finder, self.name, self.rng = finder, finder.name, np.random.default_rng(seed)

    def shrink(self, photo):
        """Shrunk the ways tools do it: mostly to the usual size, in half of the looks without averaging."""
        longest = USUAL if self.rng.random() < 0.5 else int(self.rng.integers(5, 33)) * 32
        h, w = photo.shape[-2:]
        scale = longest / max(h, w)
        size = max(32, int(h * scale)), max(32, int(w * scale))
        return F.interpolate(photo, size=size, mode="bilinear", align_corners=False, antialias=bool(self.rng.random() < 0.5)).clamp(0, 1)

    def score(self, photo):
        return self.score_at(self.shrink(photo))

    def score_at(self, small):
        h, w = small.shape[-2:]
        maps = []  # (step in pixels, one score per place)
        if isinstance(self.finder, Retina):
            lean, start = self.finder.raw(small)[0], 0
            for step, sides in zip(self.finder.steps, self.finder.boxes):
                rows, cols = math.ceil(h / step), math.ceil(w / step)
                maps.append((step, lean[start : start + rows * cols * len(sides)].reshape(rows, cols, len(sides)).amax(-1)[None, None]))
                start += rows * cols * len(sides)
        else:
            maps = [(step, lean[:, None]) for step, lean, _ in self.finder.raw(small)[1:]]  # (its finest layer looks for faces of 16 pixels)
        finest, first = maps[0]
        high, wide = min(first.shape[-2], math.ceil(h / finest)), min(first.shape[-1], math.ceil(w / finest))
        # place (0, 0) of every map lies in the same corner; the coarse maps may reach further than the picture
        same = [m.repeat_interleave(step // finest, 2).repeat_interleave(step // finest, 3)[..., :high, :wide] for step, m in maps]
        same = [F.pad(m, (0, wide - m.shape[-1], 0, high - m.shape[-2]), value=-20.0) for m in same]
        return torch.cat(same, 1).amax(1, keepdim=True)


def eyes(names, seed=0):
    return [FaceEye(KINDS[name](), seed + i) for i, name in enumerate(names)]
