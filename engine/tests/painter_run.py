"""Protects one public sample photo the fast way, laid out like every other run, so the same judges can look at it.

    python painter_run.py <photo number> <painter file> <out folder> [more=1.0] [camera=4000]

As on the phone (painter_exam.on_the_phone): the photo at a camera's size, the noise drawn, saved as a JPEG;
the judges get it in their own size.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import painter_exam as E  # noqa: E402
import painter_train as P  # noqa: E402
import run_real as R  # noqa: E402
from cloak import painter  # noqa: E402

photo, weights, out = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
extra = dict(a.split("=", 1) for a in sys.argv[4:])
net, notes = painter.load(weights)
rgb = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
began, more = time.time(), float(extra.get("more", 1.0))
_, done, size = E.on_the_phone(net, rgb, more, int(extra.get("camera", 4000)), 1000 + photo)  # (the layout is chance on the phone; here the same every time)
took = time.time() - began
out.mkdir(parents=True, exist_ok=True)
Image.fromarray(done).save(out / f"photo{photo}_protected.png")
practised = P.met(notes)
cutters = [n for n in practised if n in R.MODELS or n in R.EXTRA]
report = {"photo": photo, "practised": cutters, "finder practised": True, "finders practised": [n for n in practised if n not in cutters],
          "level": "fast", "more": more, "psnr": round(size, 2), "seconds": round(took, 2), "painter": notes}
(out / "results.json").write_text(json.dumps(report))
print(json.dumps(report))
