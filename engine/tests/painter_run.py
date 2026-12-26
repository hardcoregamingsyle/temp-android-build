"""Protects one public sample photo the fast way, laid out like every other run, so the same judges can look at it.

    python painter_run.py <photo number> <painter file> <out folder> [more=1.0] [practised=a,b] [finders=a,b]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import painter_train as P  # noqa: E402
import run_real as R  # noqa: E402
from cloak import painter  # noqa: E402

photo, weights, out = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
extra = dict(a.split("=", 1) for a in sys.argv[4:])
net, notes = painter.load(weights)
rgb = R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])
began = time.time()
done = painter.paint(net, rgb, float(extra.get("more", 1.0)))
took = time.time() - began
out.mkdir(parents=True, exist_ok=True)
Image.fromarray(done).save(out / f"photo{photo}_protected.png")
size = float(10 * np.log10(255.0**2 / np.square(done.astype(np.float64) - rgb).mean()))
report = {"photo": photo, "practised": extra.get("practised", P.CUTTERS).split(","), "finder practised": True, "finders practised": extra.get("finders", P.FINDERS).split(","),
          "level": "fast", "more": float(extra.get("more", 1.0)), "psnr": round(size, 2), "seconds": round(took, 2), "painter": notes}
(out / "results.json").write_text(json.dumps(report))
print(json.dumps(report))
