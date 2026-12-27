"""The phone's own way to work out the noise (app/native/spot.c), used from Python: for the exams, so that they measure
exactly what the phone does.

    Engine("c=<library>;in=<folder of looks>;ais=u2netp+mobilesam;looks=96;rate=0.4;...").paint(photo, more, seed)

c: the compiled spot.c; in: the .onnx files made by spot_export.py; the other words are those of spot.h.
Needs numpy only.
"""
from __future__ import annotations

import ctypes as C
import os
import time
from pathlib import Path

import numpy as np

SAYS = {1: "no photo it can use", 2: "not enough memory", 3: "broken", 4: "stopped"}


class Recipe(C.Structure):
    _fields_ = [("looks", C.c_int), ("together", C.c_int), ("rate", C.c_float), ("slow", C.c_float), ("keep", C.c_float), ("plain", C.c_float), ("blur", C.c_float), ("wide", C.c_float), ("guide", C.c_int), ("fit", C.c_int), ("moves", C.c_int), ("rare", C.c_int)]


TOLD = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_int, C.c_int)
FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")


def library(file):
    lib = C.CDLL(str(Path(file).resolve()))
    lib.spot_open.restype, lib.spot_open.argtypes = C.c_void_p, [C.c_int]
    lib.spot_add.restype, lib.spot_add.argtypes = C.c_int, [C.c_void_p, C.c_char_p, C.c_size_t]
    lib.spot_why.restype, lib.spot_why.argtypes = C.c_char_p, [C.c_void_p]
    lib.spot_close.argtypes = [C.c_void_p]
    lib.spot_read.restype, lib.spot_read.argtypes = C.c_int, [C.c_char_p, C.POINTER(Recipe)]
    lib.spot_paint.restype = C.c_int
    lib.spot_paint.argtypes = [C.c_void_p, np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"), C.c_int, C.c_int, C.c_size_t, C.c_float, C.c_uint64, C.POINTER(Recipe), TOLD, C.c_void_p]
    if hasattr(lib, "spot_try_view"):
        lib.spot_try_view.restype = C.c_int
        lib.spot_try_view.argtypes = [FLOATS, C.c_int, C.c_int, C.c_int, C.c_int, C.c_float, C.c_float, C.c_uint64, FLOATS, FLOATS, FLOATS, C.POINTER(C.c_int), FLOATS, FLOATS]
    return lib


class Engine:
    def __init__(self, words, threads=None):
        how = dict(word.split("=", 1) for word in words.split(";"))
        self.lib, folder, self.met = library(how.pop("c")), Path(how.pop("in")), how.pop("ais").split("+")
        self.loud = float(how.pop("loud", 1.0))  # (the app's strong setting turns the noise up: this many times "more")
        self.recipe, self.took = Recipe(), []
        if not self.lib.spot_read(";".join(f"{k}={v}" for k, v in how.items()).encode(), self.recipe):
            raise ValueError(f"a word nobody knows in {words}")
        self.spot = self.lib.spot_open(threads or os.cpu_count() or 1)
        if not self.spot:
            raise RuntimeError("the runner did not start")
        for name in self.met:
            data = (folder / f"look_{name}.onnx").read_bytes()
            if not self.lib.spot_add(self.spot, data, len(data)):
                raise RuntimeError(f"{name}: {self.lib.spot_why(self.spot).decode()}")

    def paint(self, rgb, more=1.0, seed=0, told=None):
        h, w = rgb.shape[:2]
        rgba = np.ascontiguousarray(np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], 2))
        began = time.time()
        answer = self.lib.spot_paint(self.spot, rgba, w, h, w * 4, more * self.loud, seed, self.recipe, TOLD(told or (lambda who, done, all: 0)), None)
        self.took.append(time.time() - began)
        if answer:
            raise RuntimeError(f"{SAYS.get(answer, answer)}: {self.lib.spot_why(self.spot).decode()}")
        return rgba[..., :3].copy()

    def close(self):
        self.lib.spot_close(self.spot)
        self.spot = None
