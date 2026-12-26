"""More AIs to judge the noise with. The app itself needs none of them.

Cut-out AIs (you point, they cut). Both are bigger relatives of the ones practised on:
    SamVitB        Meta's original Segment Anything in its ViT-B size (Apache-2.0, 375 MB);
                   MobileSAM and EfficientSAM are small models taught by this family
    Sam2BasePlus   SAM 2.1 in its base-plus size (Apache-2.0, 324 MB)
The far panel: nothing is ever practised on these, so they stay a fair test when the two above
are practised on:
    SamVitL        the original Segment Anything in its ViT-L size (Apache-2.0, 1.25 GB)
    Sam2Large      SAM 2.1 in its large size (Apache-2.0, 898 MB)
    RepVitSam      a cut-out AI built from convolutions only, github.com/THU-MIG/RepViT (Apache-2.0)

"What is the main thing here" AIs, the kind behind a remove-background or sticker
button. They come as ready-to-run files (ONNX) from the popular rembg tool's own
download page and are run the way that tool runs them:
    u2net, u2net_human, silueta, isnet, birefnet
Two small finders of people from other makers, never practised on (Apache-2.0):
    modnet       cuts portraits out (ZHKKKe/MODNet, the ready-to-run copy by Xenova)
    pphumanseg   Baidu's, from OpenCV's model collection
And those of crowd.py, run with their makers' own code: eomt, tracer, inspyrenet, ben2, rfdetr

Google's own models for phones (MediaPipe, Apache-2.0), a family of its own; they need
Google's runtime (pip package mediapipe):
    g_selfie, g_parts, g_deeplab    where the person is
    PhoneTap                        you tap, it cuts

A model counts only once its weights file is in models/weights; without it nothing
changes for the rest of the project.

Finders are opened one at a time (judge) and closed again: the big ones need gigabytes for one
answer, and all of them open together left a computer with 15 GB of memory 0.2 GB.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from ..memory import give_back
from . import crowd, strangers
from .base import WEIGHTS, RealSam, load_state, photo_extent, use_code
from .mobile_sam import MobileSam
from .sam2_tiny import Sam2Tiny
from .u2netp import Finder


class SamVitB(MobileSam):
    """Reads photos and answers clicks exactly as MobileSAM does; only the image reader differs."""

    name = "sam_vit_b"
    file = WEIGHTS / "sam" / "sam_vit_b_01ec64.pth"
    size = "vit_b"

    @classmethod
    def available(cls):
        return cls.file.is_file()

    def __init__(self, finder=None):
        RealSam.__init__(self, finder)
        use_code("MobileSAM")
        from mobile_sam import sam_model_registry

        self.net = sam_model_registry[self.size](checkpoint=None)
        self.net.load_state_dict(load_state(self.file), strict=True)
        self.freeze()

    def early_layer(self):
        return self.net.image_encoder.blocks[1]

    def side_branches(self):
        return [part for block in self.net.image_encoder.blocks for part in (block.attn, block.mlp)]


class Sam2BasePlus(Sam2Tiny):
    name = "sam2_base"
    config = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    file = WEIGHTS / "sam2" / "sam2.1_hiera_base_plus.pt"

    @classmethod
    def available(cls):
        return cls.file.is_file()


class SamVitL(SamVitB):
    name = "sam_vit_l"
    file = WEIGHTS / "far" / "sam_vit_l_0b3195.pth"
    size = "vit_l"


class Sam2Large(Sam2BasePlus):
    name = "sam2_large"
    config = "configs/sam2.1/sam2.1_hiera_l.yaml"
    file = WEIGHTS / "far" / "sam2.1_hiera_large.pt"
    lean = True  # practising on it takes 2.4 GB of memory instead of 8.1


class RepVitSam(MobileSam):
    """Reads photos and answers clicks exactly as MobileSAM does; its image reader has no attention at all."""

    name = "repvit_sam"
    file = WEIGHTS / "far" / "repvit_sam.pt"

    @classmethod
    def available(cls):
        return cls.file.is_file()

    def __init__(self, finder=None):
        RealSam.__init__(self, finder)
        use_code("RepViT/sam")
        from repvit_sam.build_sam import build_sam_repvit

        self.net = build_sam_repvit(checkpoint=None)
        self.net.load_state_dict(load_state(self.file), strict=True)
        self.freeze()

    def early_layer(self):
        return None

    def side_branches(self):
        return []


FAR = (SamVitL, Sam2Large, RepVitSam)


class Sam2Small(Sam2BasePlus):
    name = "sam2_small"
    config = "configs/sam2.1/sam2.1_hiera_s.yaml"
    file = WEIGHTS / "meta" / "sam2.1_hiera_small.pt"


# SAM 2.1 in every size its makers published. Meta says its Edits app cuts people out with SAM 2.1
# (ai.meta.com, 1 May 2025) but not in which size.
META = (Sam2Tiny, Sam2Small, Sam2BasePlus, Sam2Large)


IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))
EVEN = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
# name: (file, side of its input square, how it wants the colours, does its answer still need squashing to 0..1),
# and for models that do not come from the rembg page how they differ from the way that tool runs its own:
#   folder  where the file is        plain  colours are divided by 255, not by the brightest one; shrunk the simple way
#   keep    not squashed: the shorter side becomes `side`, both sides a multiple of this
#   two     two layers, "not a person" and "a person"
FINDERS = {
    "u2net": ("u2net.onnx", 320, IMAGENET, False),
    "u2net_human": ("u2net_human_seg.onnx", 320, IMAGENET, False),
    "silueta": ("silueta.onnx", 320, IMAGENET, False),
    "isnet": ("isnet-general-use.onnx", 1024, HALF, False),
    "birefnet": ("BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx", 1024, IMAGENET, True),
    "modnet": ("modnet.onnx", 512, EVEN, False, dict(folder="people", plain=True, keep=32)),
    "pphumanseg": ("human_segmentation_pphumanseg_2023mar.onnx", 192, EVEN, False, dict(folder="people", plain=True, two=True)),
}


def _finder(name):
    """(its file, side, colours, squash, how it differs)"""
    file, side, colours, squash, *more = FINDERS[name]
    more = more[0] if more else {}
    return WEIGHTS / more.get("folder", "finders_onnx") / file, side, colours, squash, more


def finders_here():
    """Those of FINDERS and of crowd.py whose files are here."""
    return [name for name in FINDERS if _finder(name)[0].is_file()] + crowd.here()


def known_finders():
    return [*FINDERS, *crowd.JUDGES]


def judge(name, x, real, threads=2):
    """A finder ready to be asked: .answer(canvas) says how sure it is, per pixel. Open one, ask everything, .close() it.
    Google's are set up on the untouched photo `x` and the person's outline `real`; the others need neither."""
    if name == Finder.name:
        return OwnFinder()
    if name in PHONE_FINDERS:
        return PhoneFinder(name, x, real)
    return OnnxFinder(name, threads) if name in FINDERS else StrangeFinder(name) if name in strangers.JUDGES else CrowdFinder(name)


def _photo(x):
    """The photo on the canvas `x`, as an app would hold it."""
    h, w = photo_extent(x)
    return Image.fromarray(np.rint(x[0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))


def _spread(out, x):
    """An answer of any size, stretched over the photo on the canvas `x`; the padding reads 0."""
    h, w = photo_extent(x)
    full = np.zeros(x.shape[-2:], np.float32)
    full[:h, :w] = np.asarray(Image.fromarray(np.asarray(out, np.float32)).resize((w, h), Image.BILINEAR))
    return full


class OwnFinder:
    """The project's own small finder, asked like the others."""

    def __init__(self):
        self.name, self.net = Finder.name, Finder()

    def answer(self, x):
        return practised_answer(self.net, x)

    def close(self):
        self.net = None
        give_back()


class OnnxFinder:
    def __init__(self, name, threads=2):
        import onnxruntime

        self.name = name
        file, self.side, (mean, std), self.squash, self.more = _finder(name)
        self.mean, self.std = np.float32(mean), np.float32(std)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        options.enable_cpu_mem_arena = options.enable_mem_pattern = False  # (else it keeps the most it ever needed; the answers are the same)
        self.session = onnxruntime.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
        self.entry = self.session.get_inputs()[0].name

    def answer(self, x):
        """How sure it is, per pixel of the canvas `x` (0..1, not stretched); the padding reads 0."""
        photo = _photo(x)
        size, plain = (self.side, self.side), self.more.get("plain", False)
        if "keep" in self.more:
            unit, scale = self.more["keep"], self.side / min(photo.size)
            size = tuple(max(1, int(v * scale + 1e-6) // unit) * unit for v in photo.size)
        small = np.asarray(photo.resize(size, Image.BILINEAR if plain else Image.LANCZOS), np.float32)
        small = (small / (255.0 if plain else max(float(small.max()), 1e-6)) - self.mean) / self.std
        out = self.session.run(None, {self.entry: small.transpose(2, 0, 1)[None].astype(np.float32)})[0]
        out = np.asarray(out, np.float32).reshape(-1, *np.shape(out)[-2:])
        out = out[1] - out[0] if self.more.get("two") else out[0]
        if self.squash or self.more.get("two"):
            out = 1.0 / (1.0 + np.exp(-out))
        return _spread(out, x)

    def close(self):
        self.session = None
        give_back()


class CrowdFinder:
    """One of crowd.py's, asked the way its makers do it."""

    def __init__(self, name):
        self.name, self.eye = name, crowd.JUDGES[name]()

    def answer(self, x):
        return _spread(self.eye.sure(_photo(x)), x)

    def close(self):
        self.eye = None
        give_back()


class StrangeFinder:
    """One of strangers.py's: nothing the noise is practised on is related to it."""

    def __init__(self, name):
        self.name, self.eye = name, strangers.JUDGES[name]()

    def answer(self, x):
        return _spread(self.eye.sure(_photo(x)), x)

    def close(self):
        self.eye = None
        give_back()


PHONE = WEIGHTS / "google"
PHONE_FINDERS = {"g_selfie": "selfie_segmenter.tflite", "g_parts": "selfie_multiclass_256x256.tflite", "g_deeplab": "deeplab_v3.tflite"}
PHONE_TAP = PHONE / "interactive_segmentation.task"


def phone_judges_here():
    """(names of Google's finders that can run here, can its tap model run here)"""
    from importlib.util import find_spec

    if find_spec("mediapipe") is None:
        return [], False
    return [name for name, file in PHONE_FINDERS.items() if (PHONE / file).is_file()], PHONE_TAP.is_file()


def _for_google(x):
    from mediapipe.tasks.python.vision.core.image import Image as GoogleImage
    from mediapipe.tasks.python.vision.core.image import ImageFormat

    h, w = photo_extent(x)
    photo = np.rint(x[0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return GoogleImage(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(photo))


def _on_canvas(answer, x):
    """Google's answer picture as numbers 0..1 on the canvas `x`; the padding reads 0."""
    h, w = photo_extent(x)
    answer = np.array(answer, np.float32).squeeze()
    if answer.max() > 1.0:
        answer = answer / 255.0
    if answer.shape != (h, w):
        answer = np.asarray(Image.fromarray(answer).resize((w, h), Image.BILINEAR))
    full = np.zeros(x.shape[-2:], np.float32)
    full[:h, :w] = answer
    return full


def _match(mask, real):
    return float((mask & real).sum() / max(1, (mask | real).sum()))


class PhoneFinder:
    """One of Google's "where is the person" models. Each gives several layers (background, hair,
    skin, dog, chair, ...); which one stands for the person is read off the untouched photo."""

    def __init__(self, name, x, real):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self.name = name
        options = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(PHONE / PHONE_FINDERS[name])),
                                               output_confidence_masks=True, output_category_mask=False)
        self.net = vision.ImageSegmenter.create_from_options(options)
        seen = np.zeros(real.shape, bool)
        h, w = photo_extent(x)
        seen[:h, :w] = True
        scores = {(i, turned): _match(((1.0 - layer if turned else layer) > 0.5) & seen, real)
                  for i, layer in enumerate(self._layers(x)) for turned in (False, True)}
        self.layer, self.turned = max(scores, key=scores.get)
        self.found = scores[self.layer, self.turned]

    def _layers(self, x):
        return [_on_canvas(m.numpy_view(), x) for m in self.net.segment(_for_google(x)).confidence_masks]

    def answer(self, x):
        layer = self._layers(x)[self.layer]
        return 1.0 - layer if self.turned else layer

    def close(self):
        self.net.close()
        give_back()


class PhoneTap:
    """Google's tap-to-cut model for phones."""

    def __init__(self, x, real, tap):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self.kit = vision
        self.net = vision.InteractiveSegmenter.create_from_options(
            vision.InteractiveSegmenterOptions(base_options=BaseOptions(model_asset_path=str(PHONE_TAP))))
        self.turned = False
        plain = self.cut(x, [tap])[0]
        h, w = photo_extent(x)
        seen = np.zeros(real.shape, bool)
        seen[:h, :w] = True
        self.turned = _match(~plain & seen, real) > _match(plain & seen, real)

    def cut(self, x, taps):
        """One outline per tap; a tap is (x, y) as fractions of the canvas."""
        h, w = photo_extent(x)
        full_h, full_w = x.shape[-2:]
        self.net.set_image(_for_google(x))
        out = []
        for tx, ty in taps:
            point = self.kit.InteractiveSegmenterStrokePoint(x=float(tx * full_w / w), y=float(ty * full_h / h))
            stroke = self.kit.InteractiveSegmenterStroke(brush_mode=self.kit.InteractiveSegmenterBrushMode.POSITIVE, points=[point], is_completed=True)
            mask = _on_canvas(self.net.segment([stroke]).numpy_view(), x) > 0.5
            out.append(~mask if self.turned else mask)
        return out

    def close(self):
        getattr(self.net, "close", lambda: None)()
        give_back()


@torch.no_grad()
def practised_answer(finder, x):
    """The same number from the project's own (practised) finder."""
    return torch.sigmoid(finder.logits(x))[0, 0].cpu().numpy()
