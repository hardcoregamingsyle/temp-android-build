"""The AIs that read WHOSE face a photo shows.

A face-swap (deepfake) tool does not know a face the way people do. A recogniser first turns
it into a short list of numbers, the "face code"; the tool then paints a face with that code
onto somebody else. If the code read from your photo is wrong, the face it paints is not
yours. Face search works with the same codes.

Openly licensed recognisers to practise the noise on, and to judge it with:

    sphere20 sphere36 mobile2 mobile3s mobile3l   github.com/yakhyo/face-recognition (MIT); the same kind as
                                                  ArcFace, the usual one in face-swap tools (same cut-out,
                                                  same sort of training); all five come from one maker
    facenet_vgg facenet_casia                     github.com/timesler/facenet-pytorch (MIT)
    sface                                         OpenCV's own (Apache-2.0); judge only, read by OpenCV itself

InsightFace's recognisers, which most face-swap tools really use, and AdaFace's are for
non-commercial research only, so they are not here: what is measured with this file says
nothing certain about them. No face is swapped anywhere in this project; only codes are compared.
"""
from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import CODE, WEIGHTS, load_state, use_code

FOLDER = WEIGHTS / "faces"
SPOTTER = FOLDER / "face_detection_yunet_2023mar.onnx"
# where recognisers want the eyes, the nose and the corners of the mouth on a 112 x 112 cut-out
# (left to right as seen in the picture)
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])


def fit(points):
    """The turn, scale and shift (2 x 3) that bring five face points as near as possible to TEMPLATE."""
    points = np.asarray(points, np.float64).reshape(5, 2)
    a, b = points - points.mean(0), TEMPLATE - TEMPLATE.mean(0)
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    turn = (np.conj(za) * zb).sum() / (np.abs(za) ** 2).sum()
    turned = np.array([[turn.real, -turn.imag], [turn.imag, turn.real]])
    return np.concatenate([turned, (TEMPLATE.mean(0) - turned @ points.mean(0))[:, None]], 1)


def spots(points, side, wide=1.0):
    """Where in the picture each pixel of the cut-out is read (two side x side arrays: x and y),
    and how many picture pixels one cut-out pixel spans."""
    there = fit(points)
    back = np.linalg.inv(there[:, :2])
    t = ((np.arange(side) + 0.5) / side * 112.0 - 56.0) * wide + 56.0
    tx, ty = np.meshgrid(t - there[0, 2], t - there[1, 2])
    return back[0, 0] * tx + back[0, 1] * ty, back[1, 0] * tx + back[1, 1] * ty, wide * 112.0 / side * float(np.sqrt(abs(np.linalg.det(back))))


def cut_face(x, points, side=112, wide=1.0, smooth=True):
    """The face as recognisers want it: level, eyes at fixed spots, side x side (x: 1 x 3 x H x W in 0..1).

    `smooth=False` reads single pixels when a big face is shrunk, as many tools do; with True
    neighbours are averaged first, as careful ones do.
    """
    px, py, per = spots(points, side, wide)
    h, w = x.shape[-2:]
    if smooth and per > 1.2:
        x = F.interpolate(x, size=(max(8, round(h / per)), max(8, round(w / per))), mode="bilinear", align_corners=False, antialias=True)
    grid = torch.from_numpy(np.stack([px / w * 2 - 1, py / h * 2 - 1], -1).astype(np.float32))[None].to(x.device)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def cut_box(x, row, side):
    """The face as FaceNet's makers cut it: the detector's box, not levelled, squeezed to a square (smoothed)."""
    h, w = x.shape[-2:]
    left, top = int(min(max(row[0], 0), w - 8)), int(min(max(row[1], 0), h - 8))
    right, bottom = int(max(left + 8, min(w, row[0] + row[2]))), int(max(top + 8, min(h, row[1] + row[3])))
    return F.interpolate(x[..., top:bottom, left:right], size=(side, side), mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)


class FaceSpotter:
    """Finds faces and their five points (YuNet, MIT licence, 0.2 MB), through OpenCV."""

    def __init__(self, sure=0.6):
        import cv2

        if not SPOTTER.exists():
            raise FileNotFoundError(f"{SPOTTER} is not there")
        self.cv2, self.net = cv2, cv2.FaceDetectorYN.create(str(SPOTTER), "", (320, 320), sure)

    def __call__(self, rgb, near=None):
        """One row (x, y, w, h, five points, how sure) in picture pixels, or None: the biggest face,
        or the one closest to the spot `near`."""
        h, w = rgb.shape[:2]
        for longest in (640, 320, 1024):
            scale = longest / max(h, w)
            size = (max(16, round(w * scale)), max(16, round(h * scale)))
            small = self.cv2.resize(rgb, size, interpolation=self.cv2.INTER_AREA if scale < 1 else self.cv2.INTER_LINEAR)
            self.net.setInputSize(size)
            rows = self.net.detect(small[..., ::-1].copy())[1]
            if rows is None or not len(rows):
                continue
            rows = np.array(rows, np.float32)
            rows[:, 0:14:2] *= w / size[0]
            rows[:, 1:14:2] *= h / size[1]
            if near is None:
                return max(rows, key=lambda r: r[2] * r[3])
            best = min(rows, key=lambda r: np.hypot(r[0] + r[2] / 2 - near[0], r[1] + r[3] / 2 - near[1]))
            if np.hypot(best[0] + best[2] / 2 - near[0], best[1] + best[3] / 2 - near[1]) < 0.7 * max(best[2], best[3]):
                return best
        return None


def points_of(row):
    return np.asarray(row[4:14], np.float64).reshape(5, 2)


def moved(row, dx, dy):
    """The same face in a picture whose corner lies elsewhere."""
    row = np.array(row, np.float64)
    row[[0, 4, 6, 8, 10, 12]] += dx
    row[[1, 5, 7, 9, 11, 13]] += dy
    return row


def mirrored(row, width):
    row = np.array(row, np.float64)
    points = points_of(row).copy()
    points[:, 0] = width - points[:, 0]
    row[0] = width - row[0] - row[2]
    row[4:14] = points[[1, 0, 2, 4, 3]].ravel()
    return row


class Reader(nn.Module):
    """One recogniser. `same`: from which likeness of two codes (1 = identical, about 0 = strangers) its
    makers call them the same person."""

    side, same = 112, 0.35
    ways = ("single", "careful")  # how the face is shrunk: single pixels picked out, or neighbours averaged first

    def __init__(self, name, net):
        super().__init__()
        self.name, self.net = name, net.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def read(self, face):
        return self.net(face * 2.0 - 1.0)

    def code(self, x, row, way="careful", wide=1.0):
        face = cut_box(x, row, self.side) if way == "box" else cut_face(x, points_of(row), self.side, wide, way == "careful")
        return F.normalize(self.read(face), dim=1)


class FaceNet(Reader):
    side, same = 160, 0.40  # its makers compare distances: 1.1 apart, which is a likeness of 0.395
    ways = ("single", "careful", "box")  # "box" is nearest to how its makers cut faces (their own finder is another one)

    def read(self, face):
        return self.net((face * 255.0 - 127.5) / 128.0)


def _package(name, folder):
    """Make one project's folder importable under a name of its own: both projects call theirs "models",
    and one of them loads tools at its door that are not needed (or installed) here."""
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    return lambda part: importlib.import_module(f"{name}.{part}")


def _arcface_like(name):
    use_code("face-recognition")  # its parts share a folder called "utils"
    part = _package("arcface_like", CODE / "face-recognition" / "models")
    if name.startswith("sphere"):
        build = getattr(part("sphereface"), name)
    elif name == "mobile2":
        build = part("mobilenetv2").MobileNetV2
    else:
        build = getattr(part("mobilenetv3"), {"mobile3s": "mobilenet_v3_small", "mobile3l": "mobilenet_v3_large"}[name])
    net = build(embedding_dim=512)
    net.load_state_dict(load_state(FOLDER / FILES[name]))
    return Reader(name, net)


def _facenet(name):
    net = _package("facenet_code", CODE / "facenet-pytorch" / "models")("inception_resnet_v1").InceptionResnetV1()
    state = {k: v for k, v in load_state(FOLDER / FILES[name]).items() if not k.startswith("logits.")}
    net.load_state_dict(state)
    return FaceNet(name, net)


FILES = {
    "sphere20": "sphere20_mcp.pth", "sphere36": "sphere36_mcp.pth", "mobile2": "mobilenetv2_mcp.pth",
    "mobile3s": "mobilenetv3_small_mcp.pth", "mobile3l": "mobilenetv3_large_mcp.pth",
    "facenet_vgg": "20180402-114759-vggface2.pt", "facenet_casia": "20180408-102900-casia-webface.pt",
    "sface": "face_recognition_sface_2021dec.onnx",
}


def family(name):
    """Recognisers of one maker: what works on one says little about the others being fooled "unseen"."""
    return "facenet" if name.startswith("facenet") else "sface" if name == "sface" else "arcface-like"


def readers(names):
    """The named recognisers, ready to practise on (every one but sface)."""
    for name in names:
        if name not in FILES or name == "sface":
            raise ValueError(f"no recogniser {name} to practise on; known: {', '.join(n for n in FILES if n != 'sface')}")
    return [_facenet(n) if n.startswith("facenet") else _arcface_like(n) for n in names]


class SFace:
    """OpenCV's own recogniser, cut-out and all, exactly as OpenCV runs it. Never practised on."""

    name, same = "sface", 0.363  # the likeness OpenCV's documentation gives

    def __init__(self):
        import cv2

        self.net = cv2.FaceRecognizerSF.create(str(FOLDER / FILES["sface"]), "")

    def code_of(self, rgb, row):
        face = self.net.alignCrop(rgb[..., ::-1].copy(), np.asarray(row, np.float32)[None])
        code = self.net.feature(face).astype(np.float64).ravel()
        return code / np.linalg.norm(code)
