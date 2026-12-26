"""Judges that share nothing with the AIs the noise is practised on: other makers, other designs, other beginnings.

Every other finder here has a relative among the practised ones (finders_exam.MAKERS), so what it says is only half
an answer to "and an AI you never met?". These three have none, and are never practised on:

    detr      finds everything in a photo and draws its outline (Apache-2.0, facebook/detr-resnet-50-panoptic; a transformer on a ResNet)
    convnext  says of every pixel what it belongs to (MIT, openmmlab/upernet-convnext-tiny)
    clipseg   looks for what it is told in words, here "a person" (Apache-2.0, CIDAS/clipseg-rd64-refined; starts from CLIP)

ci/get_strangers.py fetches them; they run with the transformers package, on GitHub's machines only.
"""
from __future__ import annotations

import numpy as np
import torch

from .base import WEIGHTS

HERE = WEIGHTS / "strangers"


def _whole(kind, folder, **more):
    """A model with every one of its numbers read from the file, none made up."""
    net, told = kind.from_pretrained(folder, local_files_only=True, output_loading_info=True, **more)
    if told["missing_keys"] or told["mismatched_keys"]:
        raise RuntimeError(f"{folder.name}: not all of it was in the file: {sorted(map(str, told['missing_keys']))[:4]} {list(told['mismatched_keys'])[:4]}")
    return net.eval()


def _number_of_person(net):
    return next(int(n) for n, label in net.config.id2label.items() if label.split(",")[0].split(";")[0].strip().lower() == "person")


class Detr:
    name = "detr"

    def __init__(self):
        from transformers import AutoConfig, DetrForSegmentation, DetrImageProcessor

        config = AutoConfig.from_pretrained(HERE / self.name, local_files_only=True)
        config.use_pretrained_backbone = False  # (its start weights are in the file already)
        self.prepare = DetrImageProcessor.from_pretrained(HERE / self.name, local_files_only=True)
        self.net = _whole(DetrForSegmentation, HERE / self.name, config=config)
        self.person = _number_of_person(self.net)

    @torch.no_grad()
    def sure(self, photo):
        out = self.net(**self.prepare(images=photo, return_tensors="pt"))
        chance, what = out.logits[0].softmax(-1)[:, :-1].max(-1)
        people = out.pred_masks[0][(what == self.person) & (chance > 0.5)]
        return (people.sigmoid() > 0.5).any(0).float().numpy() if len(people) else np.zeros(out.pred_masks.shape[-2:], np.float32)


class ConvNext:
    name = "convnext"

    def __init__(self):
        from transformers import SegformerImageProcessor, UperNetForSemanticSegmentation

        self.prepare = SegformerImageProcessor.from_pretrained(HERE / self.name, local_files_only=True)
        self.net = _whole(UperNetForSemanticSegmentation, HERE / self.name)
        self.person = _number_of_person(self.net)

    @torch.no_grad()
    def sure(self, photo):
        return (self.net(**self.prepare(images=photo, return_tensors="pt")).logits[0].argmax(0) == self.person).float().numpy()


class ClipSeg:
    name = "clipseg"

    def __init__(self):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        self.prepare = CLIPSegProcessor.from_pretrained(HERE / self.name, local_files_only=True)
        self.net = _whole(CLIPSegForImageSegmentation, HERE / self.name)

    @torch.no_grad()
    def sure(self, photo):
        return self.net(**self.prepare(text=["a person"], images=[photo], return_tensors="pt")).logits.squeeze().sigmoid().numpy()


JUDGES = {kind.name: kind for kind in (Detr, ConvNext, ClipSeg)}

